"""Do RSI divergences carry an edge? Standalone, and as a filter on pattern breakouts.

    python -m backtest.rsi_run --out bt_rsi [--breakouts bt_rsi/breakouts.csv]

1. Every divergence (scanner/rsi.py) in every stock, at its confirmation close, with
   forward returns over 5 to 60 sessions, the same against the S&P 500, and two trades:
     * confirm: enter at the confirmation close
     * trigger: enter on the first close beyond the swing between the two points
       (the peak between two lows, the trough between two highs) within 15 sessions
   Stop: a close beyond the divergence's second point. Exit: the close 20 sessions after
   entry. R after 0.3% costs. Bearish divergences are scored as shorts.
2. A baseline: the same stocks every 21st session, to tell an edge from market drift.
3. Every pattern breakout from the chart-pattern backtest, tagged with its RSI context:
   a divergence inside the pattern, a counter-divergence into the boundary, RSI at the
   breakout. Their R comes from that backtest, unchanged.

Same limits as the pattern backtest: today's listings only, daily bars, fills at closes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.patterns_run import load
from scanner import rsi as X

COST = 0.003
HOLD = 20
TRIGGER_WAIT = 15
H = (5, 10, 20, 40, 60)
G: dict = {}


def _log(msg: str) -> None:
    print(f"[rsi-bt] {msg}", flush=True)


def _ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def trade(c, side, entry_i, stop, hold=HOLD):
    """% return of a trade entered at the close of entry_i; stop on a close beyond stop."""
    sign = 1 if side == "bull" else -1
    T = len(c)
    e = c[entry_i]
    for i in range(entry_i + 1, min(T, entry_i + hold + 1)):
        if not np.isfinite(c[i]):
            continue
        if sign * (c[i] - stop) < 0:
            return sign * (c[i] / e - 1), i - entry_i
    last = min(T - 1, entry_i + hold)
    if last <= entry_i:
        return np.nan, 0
    return sign * (c[last] / e - 1), last - entry_i


def one(t: str):
    bars, spy = G["bars"], G["spy"]
    h, l, c, v = (bars[f][t].to_numpy(dtype=float) for f in ("High", "Low", "Close", "Volume"))
    T = len(c)
    if np.isfinite(c).sum() < 300:
        return [], [], []
    r = X.rsi(c)
    e200 = _ema(c, 200)
    dvol = pd.Series(c * v).rolling(50, min_periods=30).mean().to_numpy()
    ok = (c >= 5) & (dvol >= 5e6)
    divs = X.divergences(h, l, c, ema200=e200, r=r)
    rows = []
    for d in divs:
        i = d["confirm"]
        if i >= T - 1 or not ok[i] or not np.isfinite(c[i]):
            continue
        side = d["side"]
        sign = 1 if side == "bull" else -1
        row = {"ticker": t, "date": G["dates"][i], "side": side, "kind": d["kind"],
               "r1": round(d["r1"], 1), "r2": round(d["r2"], 1), "gap": d["i2"] - d["i1"],
               "lag": i - d["i2"],
               "above200": bool(c[i] > e200[i]) if np.isfinite(e200[i]) else None,
               "spy_up": bool(spy[i] > G["spy200"][i]) if np.isfinite(G["spy200"][i]) else None,
               "rs126": float((c[i] / c[i - 126]) / (spy[i] / spy[i - 126]) - 1) if i >= 126 and c[i - 126] > 0 else np.nan,
               "dvol": float(dvol[i]), "rsi_now": round(float(r[i]), 1),
               "move_since": float(c[i] / d["p2"] - 1)}
        for n in H:
            j = i + n
            if j < T and np.isfinite(c[j]):
                row[f"f{n}"] = float(c[j] / c[i] - 1)
                row[f"x{n}"] = float(c[j] / c[i] - spy[j] / spy[i])
        stop = d["p2"]
        risk = sign * (c[i] - stop) / c[i]
        if 0.005 <= risk <= 0.25:
            ret, held = trade(c, side, i, stop)
            row["r_confirm"] = (ret - COST) / risk if np.isfinite(ret) else np.nan
            row["ret_confirm"] = ret - COST if np.isfinite(ret) else np.nan
        # trigger: close beyond the swing between the two points
        seg = slice(d["i1"], d["i2"] + 1)
        lvl = np.nanmax(h[seg]) if side == "bull" else np.nanmin(l[seg])
        row["trigger_dist"] = float(sign * (lvl / c[i] - 1))
        for j in range(i, min(T - 1, i + TRIGGER_WAIT + 1)):
            if sign * (c[j] - stop) < 0:
                break
            if sign * (c[j] - lvl) > 0:
                risk_t = sign * (c[j] - stop) / c[j]
                if 0.005 <= risk_t <= 0.3:
                    ret, held = trade(c, side, j, stop)
                    row["r_trigger"] = (ret - COST) / risk_t if np.isfinite(ret) else np.nan
                    row["ret_trigger"] = ret - COST if np.isfinite(ret) else np.nan
                break
        rows.append(row)
    # baseline: every 21st liquid session
    base = []
    for i in range(260, T - 61, 21):
        if not ok[i] or not np.isfinite(c[i]):
            continue
        b = {"date": G["dates"][i], "above200": bool(c[i] > e200[i]) if np.isfinite(e200[i]) else None,
             "spy_up": bool(spy[i] > G["spy200"][i]), "rsi": float(r[i])}
        for n in (20, 60):
            if np.isfinite(c[i + n]):
                b[f"f{n}"] = float(c[i + n] / c[i] - 1)
                b[f"x{n}"] = float(c[i + n] / c[i] - spy[i + n] / spy[i])
        base.append(b)
    # pattern breakouts in this stock: RSI context
    tagged = []
    for bo in G["breakouts"].get(t, []):
        d = G["idx"].get(bo["date"])
        f = G["idx"].get(bo["found"])
        if d is None or f is None:
            continue
        start = max(0, f - int(bo["days_pattern"]))
        side = bo["side"]
        opp = "bear" if side == "bull" else "bull"
        tag = {k: bo[k] for k in ("ticker", "side", "name", "date", "days_pattern", "above200", "spy_up",
                                  "rs126", "dvol", "status", "r_neg", "r_lfd", "ret")}
        tag["div_in_reg"] = bool(X.within(divs, start, d, side=side, kind="regular"))
        tag["div_in_hid"] = bool(X.within(divs, start, d, side=side, kind="hidden"))
        late = max(start, d - 60)
        tag["div_against"] = bool(X.within(divs, late, d, side=opp, kind="regular"))
        tag["rsi_at"] = float(r[d]) if np.isfinite(r[d]) else np.nan
        tag["rsi_max20"] = float(np.nanmax(r[max(0, d - 20):d])) if d > 0 else np.nan
        tagged.append(tag)
    return rows, base, tagged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bt_rsi")
    ap.add_argument("--sample")
    ap.add_argument("--breakouts")
    ap.add_argument("--years", type=int, default=15)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bars = load(out, args.sample, args.years)
    c = bars["Close"]
    spy = c["SPY"].to_numpy(dtype=float)
    dates = [x.strftime("%Y-%m-%d") for x in c.index]
    bos = {}
    if args.breakouts and Path(args.breakouts).exists():
        b = pd.read_csv(args.breakouts, dtype={"date": str, "found": str}, low_memory=False)
        b = b[b["status"] != "open"]
        for t, g in b.groupby("ticker"):
            bos[t] = g.to_dict("records")
        _log(f"{len(b)} closed pattern breakouts to tag")
    G.update(bars=bars, spy=spy, spy200=_ema(spy, 200), dates=dates, breakouts=bos,
             idx={d: i for i, d in enumerate(dates)})
    tick = [t for t in c.columns if t not in ("SPY", "QQQ")]
    _log(f"{len(tick)} stocks, {dates[0]} to {dates[-1]}")
    rows, base, tagged = [], [], []
    with Pool(max(1, os.cpu_count() or 2)) as pool:
        for n, (a, b_, t_) in enumerate(pool.imap_unordered(one, tick, chunksize=8), 1):
            rows += a
            base += b_
            tagged += t_
            if n % 500 == 0:
                _log(f"{n}/{len(tick)}: {len(rows)} divergences, {time.time() - t0:.0f}s")
    pd.DataFrame(rows).sort_values(["date", "ticker"]).to_csv(out / "divergences.csv", index=False, float_format="%.5f")
    pd.DataFrame(base).to_csv(out / "baseline.csv", index=False, float_format="%.5f")
    if tagged:
        pd.DataFrame(tagged).to_csv(out / "breakouts_rsi.csv", index=False, float_format="%.5f")
    (out / "run.json").write_text(json.dumps({"tickers": len(tick), "first": dates[260], "last": dates[-1],
                                              "divergences": len(rows), "breakouts": len(tagged),
                                              "seconds": round(time.time() - t0)}))
    _log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
