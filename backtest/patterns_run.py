"""Replay the chart-pattern scanner over daily history and follow every breakout.

    python -m backtest.patterns_run --out bt_patterns            # live data (GitHub Actions)
    python -m backtest.patterns_run --sample bars.csv.gz --out x  # a saved sample

Every second session the replay looks for patterns with only the bars known at that
close (scanner/patterns.py, the same code as the page). A pattern found up to 25
sessions earlier is still live until a close goes through its extreme. A breakout is
the first daily close 3% beyond the boundary; it is then followed to its price target,
its negation level, or a year, exactly as the Tech Charts Breakouts page scores them.

Each breakout is also traded two ways, entering at the confirmation close:
  * stop at the negation level, exit at the target (the textbook trade)
  * stop at the last full day's low/high, exit at the target
Results in R and in %, after 0.3% round-trip costs.

Limits: today's listings only (delisted stocks are missing, which flatters the long
side), daily bars, fills at the close and at the levels, no slippage beyond the costs.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from scanner import config as C
from scanner import patterns as P

COST = 0.003
STEP = 2              # detect every second session
START = 300           # first session judged (needs history behind it)


def _log(msg: str) -> None:
    print(f"[patterns-bt] {msg}", flush=True)


def load(out: Path, sample: str | None, years: int):
    if sample:
        d = pd.read_csv(sample, parse_dates=["date"])
        bars = {f: d.pivot(index="date", columns="ticker", values=f)
                for f in ("Open", "High", "Low", "Close", "Volume")}
        return bars
    cache = out / "daily.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    from scanner import fetch, universe
    meta, src = universe.load(C.DATA / "universe.json", 0, 0)
    _log(f"stock list from {src}: {len(meta)}")
    tickers = ["SPY"] + [t for t in meta["symbol"] if t != "SPY"]
    bars, health = fetch.fetch_bars(tickers, days=365 * years, min_bars=250)
    _log(f"download: {health}")
    bars = fetch.align(bars, "SPY")
    bars = {f: df.astype("float32") for f, df in bars.items()}
    cache.write_bytes(pickle.dumps(bars))
    return bars


# shared with worker processes through fork
G: dict = {}


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def one(t: str) -> list[dict]:
    bars, cfg, spy, spy200 = G["bars"], G["cfg"], G["spy"], G["spy200"]
    o, h, l, c, v = (bars[f][t].to_numpy(dtype=float) for f in ("Open", "High", "Low", "Close", "Volume"))
    T = len(c)
    if np.isfinite(c).sum() < START + 50:
        return []
    a = P.prepare(o, h, l, c, v)
    dvol = pd.Series(c * v).rolling(50, min_periods=30).mean().to_numpy()
    e200 = _ema(c, 200)
    ok = (c >= cfg["min_price"]) & (dvol >= cfg["min_dollar_volume"])
    cache: dict = {}

    def det(f: int, side: str):
        key = (f, side)
        if key not in cache:
            cache[key] = P.detect(a, f, side, cfg) if ok[f] else None
        return cache[key]

    out = []
    used: dict = {"bull": [], "bear": []}     # (day, boundary) of breakouts already taken
    for d in range(START, T):
        if not np.isfinite(c[d]) or not ok[d - 1]:
            continue
        for side in ("bull", "bear"):
            sign = 1 if side == "bull" else -1
            # cheap pre-check: is today's close beyond the 3% line of any recent pattern?
            p = None
            for f in range(d - 1 - ((d - 1) % STEP), d - 1 - cfg["carry_days"], -STEP):
                q = det(f, side)
                if q is None:
                    continue
                cs = c[f + 1:d]
                if side == "bull":
                    bad = (cs >= q["confirm_at"]).any() or (cs < q["extreme"]).any()
                else:
                    bad = (cs <= q["confirm_at"]).any() or (cs > q["extreme"]).any()
                p = None if bad else q
                break
            if p is None or not P.confirmed(a, d, p):
                continue
            if any(d - dd < 60 and abs(R / p["boundary"] - 1) < 0.03 for dd, R in used[side]):
                continue
            used[side].append((d, p["boundary"]))
            bo = P.breakout_day(a, d, p)
            fw = P.follow(a, p, bo, cfg)
            entry = bo["close"]
            row = {
                "ticker": t, "side": side, "kind": p["kind"], "name": p["name"],
                "reversal": p["reversal"], "found": G["dates"][p["found"]], "date": G["dates"][d],
                "boundary": p["boundary"], "target": p["target"], "negation": p["negation"],
                "lfd": bo["lfd_level"], "entry": entry, "days_pattern": p["days"],
                "height": p["height"], "tests": p["tests"], "vol_mult": bo["vol_mult"],
                "above200": bool(sign * (c[d] - e200[d]) > 0) if np.isfinite(e200[d]) else None,
                "spy_up": bool(spy[d] > spy200[d]) if np.isfinite(spy200[d]) else None,
                "rs126": float((c[d] / c[d - 126]) / (spy[d] / spy[d - 126]) - 1)
                         if d >= 126 and np.isfinite(c[d - 126]) else np.nan,
                "dvol": float(dvol[d]),
                "ext": float(sign * (entry / p["boundary"] - 1)),   # how far past the boundary at entry
                **{k: fw[k] for k in ("status", "type", "days", "best", "worst", "retest", "below_lfd")},
                "ret": fw["ret"] - COST,
            }
            # textbook trade: stop at negation, exit at target
            for tag, stop in (("neg", p["negation"]), ("lfd", bo["lfd_level"])):
                risk = sign * (entry - stop) / entry
                if not risk > 0:
                    row[f"r_{tag}"] = np.nan
                    continue
                tr = trade(a, d, side, entry, stop, p["target"], cfg)
                row[f"r_{tag}"] = (tr - COST) / risk
                row[f"risk_{tag}"] = risk
            out.append(row)
    return out


def trade(a: dict, d: int, side: str, entry: float, stop: float, target: float, cfg: dict) -> float:
    """% return: stop on a daily close beyond it (exit at that close, as Tech Charts
    negates on closes), target on touch, or the close after max_track_days."""
    h, l, c = a["h"], a["l"], a["c"]
    sign = 1 if side == "bull" else -1
    T = len(c)
    for i in range(d + 1, min(T, d + 1 + cfg["max_track_days"])):
        if not np.isfinite(c[i]):
            continue
        if sign * ((h[i] if side == "bull" else l[i]) - target) >= 0:
            return sign * (target / entry - 1)
        if sign * (c[i] - stop) < 0:
            return sign * (c[i] / entry - 1)
    last = min(T - 1, d + cfg["max_track_days"])
    while last > d and not np.isfinite(c[last]):
        last -= 1
    return sign * (c[last] / entry - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bt_patterns")
    ap.add_argument("--sample")
    ap.add_argument("--years", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bars = load(out, args.sample, args.years)
    cfg = {**P.DEFAULTS, **(C.load().get("patterns") or {})}
    c = bars["Close"]
    spy = c["SPY"].to_numpy(dtype=float)
    G.update(bars=bars, cfg=cfg, spy=spy, spy200=_ema(spy, 200),
             dates=[x.strftime("%Y-%m-%d") for x in c.index])
    tick = [t for t in c.columns if t not in ("SPY", "QQQ")]
    if args.limit:
        tick = tick[:args.limit]
    _log(f"{len(tick)} stocks, {len(c)} sessions {G['dates'][0]} to {G['dates'][-1]}")
    rows: list[dict] = []
    procs = max(1, (os.cpu_count() or 2))
    with Pool(procs) as pool:
        for n, r in enumerate(pool.imap_unordered(one, tick, chunksize=8), 1):
            rows.extend(r)
            if n % 250 == 0:
                _log(f"{n}/{len(tick)} stocks, {len(rows)} breakouts, {time.time() - t0:.0f}s")
    df = pd.DataFrame(rows).sort_values(["date", "ticker"])
    df.to_csv(out / "breakouts.csv", index=False, float_format="%.4f")
    (out / "run.json").write_text(json.dumps({
        "tickers": len(tick), "first": G["dates"][START], "last": G["dates"][-1],
        "breakouts": len(df), "seconds": round(time.time() - t0)}))
    _log(f"done: {len(df)} breakouts in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
