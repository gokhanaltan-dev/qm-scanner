"""Weekly scan for long bases, and its page at /bases/.

    python -m scanner.bases_scan            # live data (after the Friday close)
    python -m scanner.bases_scan --demo     # invented data, preview only
    python -m scanner.bases_scan --render   # rebuild the page from data/bases_latest.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import bases as B
from . import config as C

HISTORY_DAYS = 365 * 6
CHART_WEEKS = 156
LISTS = ("breakout", "ready", "pullback", "early", "accumulating")
MAX_SHOWN = {"breakout": 15, "ready": 20, "pullback": 15, "early": 15, "accumulating": 25}


def _log(msg: str) -> None:
    print(f"[bases] {msg}", flush=True)


def settings() -> tuple[dict, dict]:
    cfg = C.load()
    return {**B.DEFAULTS, **(cfg.get("bases") or {})}, cfg


def _chart(p: dict, t: str) -> dict:
    out = {}
    for f, k in (("Open", "open"), ("High", "high"), ("Low", "low"), ("Close", "close"),
                 ("Volume", "volume"), ("s10", "s10"), ("s30", "s30"), ("s40", "s40")):
        out[k] = [None if not np.isfinite(x) else round(float(x), 4)
                  for x in p[f][t].to_numpy(dtype=float)[-CHART_WEEKS:]]
    return out


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def describe(r: dict, weeks_ago: int | None = None) -> dict:
    kind = ("Fell {} from its old high, then a {}-week base".format(_pct(r["depth"]), r["base_weeks"])
            if r["kind"] == "reversal" else
            "{}-week cup, {} deep, after a {} advance".format(r["base_weeks"], _pct(r["depth"]),
                                                              _pct(r.get("prior_advance", 0))))
    tests = {1: "one test of the low", 2: "two tests of the low"}.get(r["tests"], f"{r['tests']} tests of the low")
    why = [
        f"{kind} with {tests}" + (", and a higher low since." if r["higher_low"] else "."),
        (f"Volume on up weeks is {r['updown']:.1f}x volume on down weeks over the last 26 weeks"
         + (f", with {r['big_up']} week{'s' if r['big_up'] != 1 else ''} of double volume closing strong."
            if r["big_up"] else ".")),
        ("Relative strength against the S&P 500 is at a 26-week high." if r["rs_hi"] >= 0.99 else
         f"Relative strength is {_pct(1 - r['rs_hi'])} below its 26-week high."),
        ("Above a rising 30-week average, 10-week above 30-week." if r["above30"] and r["stack"] else
         "Above the 30-week average." if r["above30"] else "Below the 30-week average.")
        + f" The 40-week average is {'up' if r['ma40_slope'] >= 0 else 'down'} "
          f"{abs(r['ma40_slope']) * 100:.0f}% over 13 weeks.",
        (f"Weekly ranges lately are {_pct(r['tight'])} of the base's average: tightening."
         if r["tight"] < 0.85 else f"Weekly ranges lately are {_pct(r['tight'])} of the base's average."),
    ]
    st = r["state"]
    if st == "breakout":
        call = (f"First weekly close above the {r['pivot']:.2f} trigger, on "
                f"{r['vol_mult']:.1f}x normal volume.")
    elif st == "ready":
        call = f"{_pct(r['dist'])} below the trigger. Set an alert at {r['pivot']:.2f}."
    elif st == "pullback":
        call = (f"Broke out {weeks_ago} weeks ago and is back at its 10-week average, "
                f"still above the old trigger of {r['pivot']:.2f}.")
    elif st == "early":
        call = ("First weekly close back above the 30-week average with the low holding. "
                f"Still {_pct(r['dist'])} under the ceiling, so the stop sits in the base.")
    else:
        call = f"{_pct(r['dist'])} below the trigger."
    return {"why": why, "call": call}


def analyse(bars: dict[str, pd.DataFrame], meta: pd.DataFrame, cfg: dict, full: dict) -> dict:
    p = B.panels(bars)
    c = p["Close"]
    e = len(c) - 1
    asof = c.index[e]
    spy = c["SPY"].to_numpy(dtype=float)
    spy40 = float(np.nanmean(spy[e - 39:e + 1]))
    spy40_then = float(np.nanmean(spy[e - 52:e - 12]))
    regime = {"up": bool(spy[e] > spy40), "spy": float(spy[e]), "spy40": spy40,
              "vs40": float(spy[e] / spy40 - 1), "slope": float(spy40 / spy40_then - 1)}
    info = meta.set_index("symbol").to_dict("index") if len(meta) else {}
    no_trade = set(full["no_trade"])
    acct = full["account"]
    factor = 1.0
    lists = {k: [] for k in LISTS}
    blocked = []
    s30 = p["s30"].iloc[e]
    liquid = (c.iloc[e] >= cfg["min_price"]) & (p["dvol"].iloc[e] >= cfg["min_dollar_volume"])
    scanned = 0
    for t in c.columns[liquid.to_numpy()]:
        if t == "SPY":
            continue
        scanned += 1
        a = B.arrays(p, t)
        try:
            r = B.classify(a, e, cfg)
            weeks_ago = None
            if (r is None or r["state"] == "accumulating") and c[t].iloc[e] > s30[t]:
                bo = B.recent_breakout(a, e, cfg)
                if bo and B.pullback(a, e, cfg, bo):
                    weeks_ago = bo["weeks_ago"]
                    r = {**bo, **B.features(a, e, bo), "state": "pullback", "e": e}
        except Exception as err:
            _log(f"{t}: check failed ({err})")
            continue
        if r is None:
            continue
        if t in no_trade:
            blocked.append(t)
            continue
        sc = B.score(r)
        st = r["state"]
        if st == "ready":
            entry = r["pivot"] * 1.002
        else:
            entry = float(a["c"][e])
        stop, capped = B.stop_for(a, e, r, entry, cfg)
        i = info.get(t, {})
        row = {"ticker": t, "name": i.get("name", ""), "sector": i.get("sector", ""),
               "industry": i.get("industry", ""), "state": st, "kind": r["kind"],
               **sc, "grade": B.grade(sc["score"]),
               "close": float(a["c"][e]), "pivot": float(r["pivot"]), "low": float(r["low"]),
               "dist": float(r["dist"]), "base_weeks": int(r["base_weeks"]), "depth": float(r["depth"]),
               "updown": float(r["updown"]) if np.isfinite(r["updown"]) else None,
               "rs_hi": float(r["rs_hi"]), "dollar_vol": float(r["dvol"]),
               "plan": {**B.size(entry, stop, acct, factor), "stop_capped": bool(capped)},
               **describe(r, weeks_ago), "_chart": _chart(p, t)}
        if st == "accumulating":
            row.pop("_chart")
        lists[st].append(row)
    for k in LISTS:
        lists[k].sort(key=lambda r: r["score"], reverse=True)
        lists[k] = lists[k][:MAX_SHOWN[k]]
    return {"asof": asof.strftime("%Y-%m-%d"),
            "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "regime": regime, **lists, "blocked": sorted(blocked),
            "counts": {"scanned": scanned}, "account": acct, "settings": cfg}


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    if isinstance(x, float) and x != x:
        return None
    return x


def save(payload: dict) -> None:
    C.DATA.mkdir(exist_ok=True)
    (C.DATA / "bases_latest.json").write_text(json.dumps(_plain(payload), separators=(",", ":")))
    if payload.get("demo"):
        return
    rows = [{"date": payload["asof"], "ticker": r["ticker"], "state": r["state"], "kind": r["kind"],
             "score": r["score"], "close": round(r["close"], 2), "trigger": round(r["pivot"], 2),
             "stop": r["plan"]["stop"], "regime": "up" if payload["regime"]["up"] else "down"}
            for k in LISTS for r in payload[k]]
    # "date" is the week's Monday label; "found" is the last finished US session when the
    # stock was first published, which is the earliest close anyone could have acted on.
    found = last_session_closed()
    for r in rows:
        r["found"] = found
    log = C.DATA / "bases_history.csv"
    new = pd.DataFrame(rows)
    if log.exists():
        old = pd.read_csv(log)
        same = old[old["date"] == payload["asof"]]
        if "found" in same:                       # a rerun of the same week keeps the first date
            first = same.dropna(subset=["found"]).groupby("ticker")["found"].min()
            new["found"] = new["ticker"].map(first).fillna(new["found"])
        new = pd.concat([old[old["date"] != payload["asof"]], new], ignore_index=True)
    new.to_csv(log, index=False)


def last_session_closed(now=None) -> str:
    """The most recent US session that had closed by now (weekends and the hours before
    16:10 New York roll back). Holidays are not known here; the track record maps a
    date with no session to the session before it."""
    from datetime import timedelta
    from zoneinfo import ZoneInfo
    ny = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    d = ny.date()
    if ny.hour * 60 + ny.minute < 16 * 60 + 10:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


def attach_backtest(payload: dict) -> None:
    path = C.ROOT / "backtest" / "bases_summary.json"
    payload["backtest"] = json.loads(path.read_text()) if path.exists() else None


def write_page(payload: dict) -> None:
    from . import bases_render
    out = C.SITE / "bases"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(bases_render.page(payload), encoding="utf-8")


def run(demo: bool = False) -> dict:
    cfg, full = settings()
    if demo:
        from . import bases_demo
        bars, meta = bases_demo.make()
        health = {"stock_list": "invented demo data"}
    else:
        from . import fetch, universe
        meta, source = universe.load(C.DATA / "universe.json", cfg["min_price"], cfg["min_dollar_volume"])
        tickers = ["SPY"] + [t for t in meta["symbol"] if t != "SPY"]
        bars, health = fetch.fetch_weekly(tickers, HISTORY_DAYS)
        if not bars or "SPY" not in bars["Close"]:
            raise RuntimeError("Weekly download failed: no data for SPY. Nothing was published.")
        if health["received"] < 0.6 * health["requested"]:
            raise RuntimeError(f"Weekly download too thin ({health['received']} of "
                               f"{health['requested']}). Nothing was published.")
        bars = fetch.finished_weeks(bars)
        health = {"stock_list": source, **health}
    payload = analyse(bars, meta, cfg, full)
    payload["demo"] = demo
    payload["health"] = health
    attach_backtest(payload)
    if not demo:
        save(payload)
    write_page(payload)
    _log(f"{payload['asof']}: " + ", ".join(f"{len(payload[k])} {k}" for k in LISTS))
    return payload


def rerender() -> None:
    path = C.DATA / "bases_latest.json"
    if not path.exists():
        _log("no saved base scan yet: page not built")
        return
    payload = json.loads(path.read_text())
    attach_backtest(payload)
    write_page(payload)
    _log(f"page rebuilt from the {payload['asof']} scan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    rerender() if args.render else run(args.demo)
