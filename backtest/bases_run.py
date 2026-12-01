"""Replay the long-base scanner over weekly history and trade every signal.

    python -m backtest.bases_run --out bt_bases          # live data (GitHub Actions)
    python -m backtest.bases_run --demo --out bt_bases   # invented data, smoke test

Each week the replay sees only bars up to that week's close and classifies every
stock with the same code the weekly page uses (scanner/bases.py). Four entries:

  A  early      first weekly close back above the 30-week average inside a reversal
                base whose low has held. Bought at the next week's open.
  B  pivot      a "ready" stock: buy stop just above the trigger during the next week
                (at the trigger, or the open if it gaps above).
  B2 chase      a weekly close above the trigger on volume: bought at the next open.
  C  pullback   2-12 weeks after a breakout, back at the 10-week average while still
                above the old trigger. Bought at the next open.

Exits for all: the stop, a weekly close under the 30-week average, or the time stop
(not up 10% after 13 weeks). Results in R and in % (with 0.3% round-trip costs).
It also records each signal's 13/26/52-week return against the median stock that week.

Limits: today's listings only (delisted companies are missing, which flatters a
strategy that buys beaten-down stocks), weekly bars, no slippage beyond the costs.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scanner import bases as B
from scanner import config as C

COST = 0.003
EXAMPLES = ["RKLB", "SOFI", "PLTR", "LQDA", "HOOD", "APP", "AFRM", "CELH", "NVDA", "SMCI",
            "IONQ", "OKLO", "TSLA", "AMD", "NFLX", "META", "UBER", "CVNA", "DKNG", "ANF"]


def _log(msg: str) -> None:
    print(f"[bases-bt] {msg}", flush=True)


def load_bars(out: Path, demo: bool):
    if demo:
        from scanner import bases_demo
        return bases_demo.make()
    from scanner import fetch, universe
    cache = out / "weekly.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    meta, src = universe.load(C.DATA / "universe.json", 0, 0)   # no cut on today's price
    _log(f"stock list from {src}: {len(meta)}")
    tickers = ["SPY"] + [t for t in meta["symbol"] if t != "SPY"]
    bars, health = fetch.fetch_weekly(tickers, days=365 * 21)
    _log(f"download: {health}")
    weeks = bars["Close"]["SPY"].dropna().index
    bars = {f: df.reindex(weeks) for f, df in bars.items()}
    # drop the current, unfinished week
    bars = fetch.finished_weeks(bars)
    cache.write_bytes(pickle.dumps((bars, meta)))
    return bars, meta


def replay(bars, meta, cfg, start_week: int = 160):
    p = B.panels(bars)
    c = p["Close"]
    T = len(c)
    dates = c.index
    tick = [t for t in c.columns if t != "SPY"]
    spy = c["SPY"].to_numpy(dtype=float)
    spy40 = pd.Series(spy).rolling(40).mean().to_numpy()

    # Median stock's forward returns, per week and horizon (liquid stocks only)
    liquid = (c[tick] >= cfg["min_price"]) & (p["dvol"][tick] >= cfg["min_dollar_volume"])
    fwd, med = {}, {}
    for hz in (13, 26, 52):
        f = c[tick].shift(-hz) / c[tick] - 1
        fwd[hz] = f
        med[hz] = f.where(liquid).median(axis=1).to_numpy()

    # Cheap whole-panel prefilter: priced, liquid, and at or above the 30-week average
    # now or last week (an early entry is a cross of it)
    s30 = p["s30"][tick]
    pre = (liquid & ((c[tick] > s30) | (c[tick].shift(1) > s30.shift(1)) | (c[tick] > s30 * 0.97))).to_numpy()
    fwd_arr = {hz: fwd[hz].to_numpy() for hz in fwd}

    trades, signals = [], []
    busy = {k: np.full(len(tick), -1) for k in ("A", "B", "B2", "C")}
    last_bo: dict[int, dict] = {}
    t0 = time.time()
    arr_cache: dict[int, dict] = {}

    def arr(j):
        if j not in arr_cache:
            arr_cache[j] = B.arrays(p, tick[j])
        return arr_cache[j]

    prev_state = np.full(len(tick), "", dtype=object)
    for e in range(start_week, T - 1):
        state_now = np.full(len(tick), "", dtype=object)
        reg = "up" if spy[e] > spy40[e] else "down"
        cand = set(np.flatnonzero(pre[e]).tolist()) | {j for j, b in last_bo.items() if e - b["e"] <= cfg["pullback_weeks"]}
        for j in cand:
            a = arr(j)
            try:
                r = B.classify(a, e, cfg)
            except Exception:
                continue
            st = r["state"] if r else ""
            # pullback after a recent breakout
            bo = last_bo.get(j)
            if bo and 2 <= e - bo["e"] <= cfg["pullback_weeks"] and st != "breakout":
                bo2 = {**bo, "weeks_ago": e - bo["e"]}
                if B.pullback(a, e, cfg, bo2):
                    r = {**bo, **B.features(a, e, bo), "state": "pullback", "e": e,
                         "weeks_ago": e - bo["e"]}
                    st = "pullback"
            if not st or st == "accumulating":
                continue
            state_now[j] = st
            if st == "breakout":
                last_bo[j] = r
            sc = B.score(r)["score"]
            first = prev_state[j] != st
            row = {"ticker": tick[j], "date": dates[e].strftime("%Y-%m-%d"), "year": dates[e].year,
                   "state": st, "kind": r["kind"], "regime": reg, "score": sc,
                   "first": bool(first), "pivot": round(r["pivot"], 4), "close": round(a["c"][e], 4)}
            for k in ("updown", "big_up", "rs_hi", "ma40_slope", "tight", "dist", "vol_mult",
                      "base_weeks", "depth", "tests", "higher_low", "height", "ceiling_age", "wrange"):
                v = r.get(k)
                row[k] = (round(float(v), 4) if isinstance(v, (float, np.floating)) else
                          int(v) if isinstance(v, (bool, np.bool_)) else v)
            if first:
                for hz in (13, 26, 52):
                    f = fwd_arr[hz][e, j]
                    row[f"fwd{hz}"] = None if not np.isfinite(f) else round(float(f), 4)
                    row[f"ex{hz}"] = (None if not np.isfinite(f) or not np.isfinite(med[hz][e])
                                      else round(float(f - med[hz][e]), 4))
                signals.append(row)

            # --- trades -------------------------------------------------------------
            t = e + 1
            kinds = {"ready": ["B"], "breakout": ["B2"], "early": ["A"], "pullback": ["C"]}[st]
            for k in kinds:
                if busy[k][j] >= t:
                    continue
                o, h = a["o"][t], a["h"][t]
                if not np.isfinite(o):
                    continue
                if k == "B":
                    trig = r["pivot"] * 1.002
                    if not h >= trig:
                        continue
                    entry, intra = max(o, trig), o < trig
                else:
                    entry, intra = o, False
                stop, capped = B.stop_for(a, e, r, entry, cfg)
                if not entry > stop:
                    continue
                w = B.walk(a, t, entry, stop, cfg, intra)
                busy[k][j] = w["exit_idx"]
                trades.append({**row, "entry_kind": k, "entry_date": dates[t].strftime("%Y-%m-%d"),
                               "entry": round(entry, 4), "stop": round(stop, 4), "stop_capped": capped,
                               "risk_pct": round((entry - stop) / entry * 100, 2),
                               "exit_date": dates[w["exit_idx"]].strftime("%Y-%m-%d"),
                               "exit": round(w["exit"], 4), "why": w["why"], "weeks": w["weeks"],
                               "r": round(w["r"], 4), "ret": round(w["ret"] - COST, 4),
                               "best": round(w["best"], 4), "ambiguous": w["ambiguous"]})
        prev_state = state_now
        if e % 52 == 0:
            _log(f"{dates[e].date()}: {len(signals)} signals, {len(trades)} trades, "
                 f"{time.time() - t0:.0f}s")
    return pd.DataFrame(trades), pd.DataFrame(signals)


def examples(bars, cfg, names) -> str:
    """Week-by-week states for well-known names, to check the detector by eye."""
    p = B.panels(bars)
    lines = []
    letter = {"ready": "r", "breakout": "B", "early": "e", "accumulating": "a"}
    for t in names:
        if t not in p["Close"]:
            lines.append(f"{t}: no data")
            continue
        a = B.arrays(p, t)
        dates = p["Close"].index
        out, events = [], []
        for e in range(60, len(dates)):
            r = B.classify(a, e, cfg)
            ch = letter.get(r["state"], "?") if r else "."
            out.append(ch)
            if r and r["state"] in ("breakout", "early") or (r and r["state"] == "ready" and out[-2:-1] != ["r"]):
                events.append(f"  {dates[e].date()} {r['state']:<9} {r['kind']:<8} close {a['c'][e]:.2f} "
                              f"trigger {r['pivot']:.2f} base {r['base_weeks']}w low {r['low']:.2f} "
                              f"fall {r['depth']:.0%} up/down vol {r['updown']:.2f} rs {r['rs_hi']:.2f} "
                              f"score {B.score(r)['score']}")
        lines.append(f"{t} (from {dates[60].date()}, one character a week)")
        s = "".join(out)
        lines += [s[i:i + 104] for i in range(0, len(s), 104)]
        lines += events[-40:]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bt_bases")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**B.DEFAULTS, **(C.load().get("bases") or {})}
    bars, meta = load_bars(out, args.demo)
    _log(f"{bars['Close'].shape[1]} tickers, {len(bars['Close'])} weeks, "
         f"{bars['Close'].index[0].date()} to {bars['Close'].index[-1].date()}")
    (out / "examples.txt").write_text(examples(bars, cfg, EXAMPLES if not args.demo else
                                               ["RVR1", "RVR2", "BRK3", "CUP4", "DWN5"]))
    trades, signals = replay(bars, meta, cfg, start_week=160 if not args.demo else 100)
    trades.to_csv(out / "trades.csv", index=False)
    signals.to_csv(out / "signals.csv", index=False)
    info = {"weeks": int(len(bars["Close"])), "tickers": int(bars["Close"].shape[1]),
            "first": str(bars["Close"].index[160 if not args.demo else 100].date()),
            "last": str(bars["Close"].index[-1].date()), "config": cfg}
    (out / "run.json").write_text(json.dumps(info, indent=1, default=str))
    _log(f"done: {len(trades)} trades, {len(signals)} signals")


if __name__ == "__main__":
    main()
