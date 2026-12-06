"""Daily chart-pattern scan (Tech Charts style) and its page at /patterns/.

    python -m scanner.patterns_scan            # live data (after the US close)
    python -m scanner.patterns_scan --render   # rebuild the page from data/patterns_latest.json

What it does each evening:
  1. Finds stocks inside a classical pattern whose close is within 8% of the boundary
     (the watchlist), on both sides: breakouts (long) and breakdowns (short).
  2. Finds breakouts confirmed in the last five sessions (a daily close 3% through the
     boundary of a pattern that was live the session before).
  3. Adds every confirmation to data/patterns_breakouts.csv and follows each one to its
     price target, its negation level or a year: the Breakouts page.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import patterns as P
from . import rsi as X

HISTORY_DAYS = 365 * 3 + 60
LOG = "patterns_breakouts.csv"
CONFIRM_WINDOW = 5          # sessions: "confirmed this week"
CHART_PAD = 40              # sessions shown before the pattern starts
MAX_CARDS = {"bull": 20, "bear": 6}
MAX_TABLE = {"bull": 35, "bear": 20}


def _log(msg: str) -> None:
    print(f"[patterns] {msg}", flush=True)


def settings() -> tuple[dict, dict]:
    full = C.load()
    return {**P.DEFAULTS, **(full.get("patterns") or {})}, full


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def chart(a: dict, dates, start: int, end: int, ema: np.ndarray, r=None, divs=None) -> dict:
    s = max(0, start - CHART_PAD)
    sl = slice(s, end + 1)
    out = {"dates": [d for d in dates[sl]],
           "open": [_r(x) for x in a["o"][sl]], "high": [_r(x) for x in a["h"][sl]],
           "low": [_r(x) for x in a["l"][sl]], "close": [_r(x) for x in a["c"][sl]],
           "volume": [_r(x, 0) for x in a["v"][sl]], "ema200": [_r(x) for x in ema[sl]],
           "start": start - s}
    if r is not None:
        out["rsi"] = [_r(x, 1) for x in r[sl]]
        out["divs"] = [{"side": d["side"], "kind": d["kind"], "i1": d["i1"] - s, "i2": d["i2"] - s,
                        "p1": round(d["p1"], 4), "p2": round(d["p2"], 4), "r1": round(d["r1"], 1),
                        "r2": round(d["r2"], 1)}
                       for d in (divs or []) if d["i1"] >= s and d["confirm"] <= end]
    return out


def context(x, ema, spy, up_market, d, side, dvol, p, cfg) -> dict:
    """Trend, leadership and liquidity on day d, and the grade they add up to.

    Grade A: every check passes (backtest +0.19R, ~710 a year).
    Grade B: every check but the market one, i.e. the S&P 500 is under its 200-day EMA
    while the stock is above its own (backtest +0.13R, ~70 a year, both halves positive).
    """
    sign = 1 if side == "bull" else -1
    rs = float((x[d] / x[d - 126]) / (spy[d] / spy[d - 126]) - 1) if d >= 126 and x[d - 126] > 0 else float("nan")
    stock_ok = bool(sign * (x[d] - ema[d]) > 0)
    market_ok = bool(up_market if side == "bull" else not up_market)
    with_trend = stock_ok and market_ok
    checks = {"long": p["days"] >= cfg["grade_min_days"], "stock": stock_ok, "market": market_ok,
              "leader": bool(np.isfinite(rs) and rs > 0),
              "liquid": bool(dvol >= cfg["grade_min_dollar_volume"])}
    grade = ""
    if side == "bull":
        if all(checks.values()):
            grade = "A"
        elif all(v for k, v in checks.items() if k != "market"):
            grade = "B"
    return {"with_trend": with_trend, "above200": bool(x[d] > ema[d]), "rs126": rs,
            "checks": checks, "grade": grade}


def rsi_context(divs: list, r: np.ndarray, p: dict, d: int, side: str, dates) -> dict:
    """RSI on day d, a divergence on the pattern's side inside the pattern, and a
    divergence against it in the last 60 sessions (into the boundary)."""
    opp = "bear" if side == "bull" else "bull"
    start = p["start"]
    with_ = X.within(divs, start, d, side=side)
    against = X.within(divs, max(start, d - 60), d, side=opp, kind="regular")
    notes = []
    for dv in (with_[-1:] if with_ else []):
        notes.append(f"{X.name(dv)} inside the pattern, {_short(dates[dv['i1']])} to {_short(dates[dv['i2']])} "
                     f"(RSI {dv['r1']:.0f} to {dv['r2']:.0f}); no extra edge in the backtest.")
    for dv in against[-1:]:
        if side == "bull":
            notes.append(f"RSI cooled into the boundary: lower RSI high while price pressed resistance, "
                         f"{_short(dates[dv['i1']])} to {_short(dates[dv['i2']])} (RSI {dv['r1']:.0f} to {dv['r2']:.0f}). "
                         f"In the backtest such breakouts did better (grade A +0.28R against +0.16R).")
        else:
            notes.append(f"{X.name(dv)} into support, {_short(dates[dv['i1']])} to {_short(dates[dv['i2']])} "
                         f"(RSI {dv['r1']:.0f} to {dv['r2']:.0f}).")
    rv = float(r[d]) if np.isfinite(r[d]) else None
    return {"rsi_now": _r(rv, 1), "div_with": [dv["kind"] for dv in with_], "div_against": bool(against),
            "rsi_notes": notes}


def _short(iso: str) -> str:
    dt = datetime.strptime(iso, "%Y-%m-%d")
    return f"{dt.day} {dt:%b}"


def weekly(ch: dict) -> dict:
    """A daily chart folded into weekly bars (for the compact charts in the lists)."""
    from .patterns_render import _weekly
    if len(ch["close"]) <= 200:          # up to ~9 months: daily bars read better
        return {k: ch[k] for k in ("open", "high", "low", "close", "volume", "ema200", "start", "rsi", "divs") if k in ch}
    w = _weekly(ch)
    out = {**{k: [_r(x) for x in w[k]] for k in ("open", "high", "low", "close", "volume", "ema200")},
           "start": w["start"], "weekly": True}
    if "rsi" in w:
        out["rsi"], out["divs"] = w["rsi"], w["divs"]
    return out


def breadth(bars: dict, stocks: list[str]) -> dict:
    """Share of the scanned stocks above their 50- and 200-day EMA, and net new 52-week
    highs, now and as a weekly history for the markets page."""
    c = bars["Close"][stocks]
    h, l = bars["High"][stocks], bars["Low"][stocks]
    e200 = c.ewm(span=200, adjust=False, min_periods=200).mean()
    e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    live = c.notna() & e200.notna()
    a200 = ((c > e200) & live).sum(axis=1) / live.sum(axis=1).replace(0, np.nan)
    a50 = ((c > e50) & live).sum(axis=1) / live.sum(axis=1).replace(0, np.nan)
    hi = (h >= h.rolling(252, min_periods=200).max()).sum(axis=1)
    lo = (l <= l.rolling(252, min_periods=200).min()).sum(axis=1)
    net = (hi - lo).rolling(10, min_periods=1).mean()
    hist = pd.DataFrame({"a200": a200, "a50": a50, "net": net}).dropna().iloc[-520:]
    wk = hist.resample("W-FRI").last().dropna()
    return {"above200": float(a200.iloc[-1]), "above50": float(a50.iloc[-1]),
            "highs": int(hi.iloc[-1]), "lows": int(lo.iloc[-1]), "stocks": int(live.iloc[-1].sum()),
            "history": {"dates": [d.strftime("%Y-%m-%d") for d in wk.index],
                        "a200": [round(float(x), 4) for x in wk["a200"]],
                        "a50": [round(float(x), 4) for x in wk["a50"]],
                        "net": [round(float(x), 1) for x in wk["net"]]}}


def priority(p: dict, ctx: dict) -> float:  # noqa: C901
    """Ordering (not odds): grade A first, then longer patterns, then closer to the
    boundary. In the backtest, length, trend and leadership were what mattered."""
    length = min(p["days"] / 260, 1.5) / 1.5
    near = max(0.0, 1 - max(p["dist"], 0) / 0.08)
    g = {"A": 50, "B": 40}.get(ctx["grade"], 0)
    # RSI cooling into the boundary came before better breakouts in the backtest
    cool = 5 if p["side"] == "bull" and ctx.get("div_against") else 0
    return round(g + 30 * length + 10 * near + 10 * sum(ctx["checks"].values()) / 5 + cool, 1)


def describe(p: dict, ctx: dict, confirmed_on: str | None = None) -> str:
    months = max(1, round(p["days"] / 21))
    side = p["side"]
    lvl = "resistance" if side == "bull" else "support"
    move = "breakout" if side == "bull" else "breakdown"
    word = "above" if side == "bull" else "below"
    head = (f"Price chart formed a {months} month-long {p['name'].lower()} with the horizontal "
            f"boundary acting as {lvl} at {p['boundary']:.2f}. ")
    if confirmed_on:
        tail = (f"The daily close {word} {p['confirm_at']:.2f} on {confirmed_on} confirmed the "
                f"{move} with the price target of {p['target']:.2f}. Negation level {p['negation']:.2f}.")
    else:
        tail = (f"A daily close {word} {p['confirm_at']:.2f} will confirm the {move} with the "
                f"price target of {p['target']:.2f}. Negation level {p['negation']:.2f}.")
    txt = head + tail
    return txt.replace("h&s", "H&S")


def analyse(bars: dict, meta: pd.DataFrame, cfg: dict, full: dict) -> dict:
    c = bars["Close"]
    dates = [d.strftime("%Y-%m-%d") for d in c.index]
    e = len(c) - 1
    spy = c["SPY"].to_numpy(dtype=float)
    regime = {}
    for t in ("SPY", "QQQ", "IWM"):
        if t in c:
            x = c[t].to_numpy(dtype=float)
            m = _ema(x, 200)
            regime[t] = {"close": float(x[e]), "ema200": float(m[e]), "vs": float(x[e] / m[e] - 1)}
    up = regime["SPY"]["vs"] > 0
    info = meta.set_index("symbol").to_dict("index") if len(meta) else {}
    no_trade = set(full["no_trade"])
    watch = {"bull": [], "bear": []}
    fresh = {"bull": [], "bear": []}
    scanned = 0
    scanned_list: list[str] = []
    dv = (c * bars["Volume"]).rolling(50, min_periods=30).mean()
    for t in c.columns:
        if t in ("SPY", "QQQ", "IWM") or t in no_trade:
            continue
        x = c[t].to_numpy(dtype=float)
        if not np.isfinite(x[e]) or x[e] < cfg["min_price"] or not dv[t].iloc[e] >= cfg["min_dollar_volume"]:
            continue
        scanned += 1
        scanned_list.append(t)
        a = P.prepare(*(bars[f][t].to_numpy(dtype=float) for f in ("Open", "High", "Low", "Close", "Volume")))
        ema = _ema(x, 200)
        r = X.rsi(x)
        divs = X.divergences(a["h"], a["l"], x, ema200=ema, r=r)
        i = info.get(t, {})
        base = {"ticker": t, "company": i.get("name", ""), "sector": i.get("sector", ""),
                "industry": i.get("industry", ""), "close": float(x[e]),
                "dollar_vol": float(dv[t].iloc[e])}
        for side in ("bull", "bear"):
            sign = 1 if side == "bull" else -1
            try:
                # confirmed in the last few sessions?
                hit = None
                for d in range(e - CONFIRM_WINDOW + 1, e + 1):
                    p = P.active(a, d, side, cfg)
                    if p is not None and P.confirmed(a, d, p):
                        hit = (d, p)
                        break
                if hit:
                    d, p = hit
                    bo = P.breakout_day(a, d, p)
                    fw = P.follow(a, p, bo, cfg)
                    ctx = context(x, ema, spy, up, d, side, float(dv[t].iloc[d]), p, cfg)
                    ctx.update(rsi_context(divs, r, p, d, side, dates))
                    fresh[side].append({**base, **_pat(p), "confirm_date": dates[d],
                                        "found_date": dates[p["found"]], "lfd": bo["lfd_level"],
                                        "lfd_date": dates[bo["lfd"]], "entry": bo["close"],
                                        "vol_mult": _r(bo["vol_mult"], 2), "follow": fw, **ctx,
                                        "priority": priority(p, ctx),
                                        "text": describe(p, ctx, _day(dates[d])),
                                        "_chart": chart(a, dates, p["start"], e, ema, r, divs)})
                    continue
                ps = P.detect_all(a, e, side, cfg)
                p = P.best(ps, cfg)
                if p is None or p["dist"] > cfg["watch_within"]:
                    continue
                ctx = context(x, ema, spy, up, e, side, float(dv[t].iloc[e]), p, cfg)
                ctx.update(rsi_context(divs, r, p, e, side, dates))
                watch[side].append({**base, **_pat(p), "found_date": dates[e], **ctx,
                                    "priority": priority(p, ctx), "text": describe(p, ctx),
                                    "_chart": chart(a, dates, p["start"], e, ema, r, divs)})
            except Exception as err:          # one bad series never stops the scan
                _log(f"{t} {side}: {err}")
    for side in ("bull", "bear"):
        watch[side].sort(key=lambda r: -r["priority"])
        fresh[side].sort(key=lambda r: (-r["priority"], r["confirm_date"]))
        # full daily charts for the cards (grade A/B on the long side, the top few on the
        # short side); every other listed setup keeps a compact weekly chart
        for key, lst in (("watch", watch[side]), ("fresh", fresh[side])):
            n = 0
            cards, rows = [], []
            for r in lst:
                show = (r["grade"] in ("A", "B")) if side == "bull" else True
                if show and n < MAX_CARDS[side]:
                    n += 1
                    r["card"] = True
                    cards.append(r)
                else:
                    r["card"] = False
                    rows.append(r)
            rows = rows[:MAX_TABLE[side]]
            for r in rows:
                r["_chart"] = weekly(r["_chart"])
            if key == "watch":
                watch[side] = cards + rows
            else:
                fresh[side] = cards + rows
    return {"asof": dates[e], "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "regime": regime, "market_up": up, "watch": watch, "fresh": fresh,
            "counts": {"scanned": scanned}, "settings": cfg, "account": full["account"],
            "breadth": breadth(bars, scanned_list) if scanned_list else None}


def _day(iso: str) -> str:
    d = datetime.strptime(iso, "%Y-%m-%d")
    return f"{d.day} {d:%B}"


def _pat(p: dict) -> dict:
    keep = ("side", "kind", "name", "boundary", "confirm_at", "target", "extreme", "negation",
            "days", "height", "tests", "reversal", "dist")
    return {k: p[k] for k in keep}


# ---------------------------------------------------------------------------
# The breakout log: every confirmation, followed to target / negation
# ---------------------------------------------------------------------------
LOG_COLS = ["ticker", "side", "name", "kind", "found_date", "confirm_date", "lfd_date",
            "boundary", "confirm_at", "target", "negation", "lfd", "entry", "days_pattern",
            "with_trend", "grade", "status", "type", "resolved_date", "best", "worst", "ret"]


def update_log(payload: dict, bars: dict, cfg: dict) -> dict:
    path = C.DATA / LOG
    log = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=LOG_COLS)
    have = set(zip(log["ticker"], log["side"], log["confirm_date"])) if len(log) else set()
    new = []
    for side in ("bull", "bear"):
        for r in payload["fresh"][side]:
            key = (r["ticker"], side, r["confirm_date"])
            if key in have:
                continue
            new.append({"ticker": r["ticker"], "side": side, "name": r["name"], "kind": r["kind"],
                        "found_date": r["found_date"], "confirm_date": r["confirm_date"],
                        "lfd_date": r["lfd_date"], "boundary": round(r["boundary"], 4),
                        "confirm_at": round(r["confirm_at"], 4), "target": round(r["target"], 4),
                        "negation": round(r["negation"], 4), "lfd": round(r["lfd"], 4),
                        "entry": round(r["entry"], 4), "days_pattern": r["days"],
                        "with_trend": r["with_trend"], "grade": r["grade"], "status": "open"})
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    # re-score every breakout still open (and refresh the rest cheaply)
    c = bars["Close"]
    idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(c.index)}
    rows = []
    for _, r in log.iterrows():
        r = r.to_dict()
        t, side = r["ticker"], r["side"]
        if r.get("status") in ("target", "negated", "expired") or t not in c or r["confirm_date"] not in idx:
            rows.append(r)
            continue
        a = P.prepare(*(bars[f][t].to_numpy(dtype=float) for f in ("Open", "High", "Low", "Close", "Volume")))
        d = idx[r["confirm_date"]]
        p = {"side": side, "boundary": float(r["boundary"]), "target": float(r["target"]),
             "negation": float(r["negation"])}
        bo = {"day": d, "lfd_level": float(r["lfd"]), "close": float(r["entry"])}
        fw = P.follow(a, p, bo, cfg)
        r.update(status=fw["status"], type="" if fw["type"] is None else int(fw["type"]),
                 resolved_date="" if fw["resolved"] is None else c.index[fw["resolved"]].strftime("%Y-%m-%d"),
                 best=round(fw["best"], 4), worst=round(fw["worst"], 4), ret=round(fw["ret"], 4),
                 last=round(float(a["c"][len(a["c"]) - 1]), 4))
        rows.append(r)
    log = pd.DataFrame(rows)
    C.DATA.mkdir(exist_ok=True)
    log.to_csv(path, index=False)
    return summarise_log(log)


def summarise_log(log: pd.DataFrame) -> dict:
    out = {"rows": [], "sides": {}}
    if not len(log):
        return out
    log = log.copy()
    grade = log["grade"].fillna("") if "grade" in log else pd.Series("", index=log.index)
    groups = {"A": log[(log["side"] == "bull") & (grade == "A")],
              "B": log[(log["side"] == "bull") & (grade == "B")],
              "bull": log[log["side"] == "bull"], "bear": log[log["side"] == "bear"]}
    for side, g in groups.items():
        done = g[g["status"].isin(["target", "negated"])]
        n_t = int((done["status"] == "target").sum())
        types = pd.to_numeric(g["type"], errors="coerce")
        out["sides"][side] = {
            "total": int(len(g)), "open": int((g["status"] == "open").sum()),
            "target": n_t, "negated": int((done["status"] == "negated").sum()),
            "expired": int((g["status"] == "expired").sum()),
            "success": round(n_t / len(done) * 100, 1) if len(done) else None,
            "type1": int((types == 1).sum()), "type2": int((types == 2).sum()),
            "type3": int((types == 3).sum()),
        }
    recent = log.sort_values("confirm_date", ascending=False).head(80)
    out["rows"] = json.loads(recent.to_json(orient="records"))
    return out


# ---------------------------------------------------------------------------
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


def attach_backtest(payload: dict) -> None:
    path = C.ROOT / "backtest" / "patterns_summary.json"
    payload["backtest"] = json.loads(path.read_text()) if path.exists() else None
    rp = C.ROOT / "backtest" / "rsi_summary.json"
    payload["rsi_backtest"] = json.loads(rp.read_text()) if rp.exists() else None


def run_markets(payload: dict, cfg: dict) -> None:
    """The /markets/ page. A failure here never stops the stock page."""
    from . import markets
    try:
        m = markets.analyse(cfg)
    except Exception as err:
        _log(f"markets: {err}")
        return
    if not m["rows"]:
        _log("markets: no data, page not rebuilt")
        return
    m["asof"] = payload["asof"]
    m["generated"] = payload["generated"]
    m["breadth"] = payload.get("breadth")
    m["summary"] = markets.summary(m["rows"], m["breadth"])
    (C.DATA / "markets_latest.json").write_text(json.dumps(_plain(m), separators=(",", ":")))
    write_markets(m)
    _log(f"markets: {len(m['rows'])} instruments, {m['summary']['verdict']}")


def write_markets(m: dict) -> None:
    from . import markets_render
    out = C.SITE / "markets"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(markets_render.page(m), encoding="utf-8")


def write_page(payload: dict) -> None:
    from . import patterns_render
    out = C.SITE / "patterns"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(patterns_render.page(payload), encoding="utf-8")


def run() -> dict:
    cfg, full = settings()
    from . import fetch, universe
    meta, source = universe.load(C.DATA / "universe.json", cfg["min_price"], cfg["min_dollar_volume"])
    logged = []
    if (C.DATA / LOG).exists():
        lg = pd.read_csv(C.DATA / LOG, dtype=str)
        logged = sorted(set(lg.loc[lg["status"] == "open", "ticker"]))
    tickers = ["SPY", "QQQ", "IWM"] + sorted(set(meta["symbol"]) | set(logged) - {"SPY", "QQQ", "IWM"})
    bars, health = fetch.fetch_bars(tickers, HISTORY_DAYS, min_bars=120)
    if not bars or "SPY" not in bars["Close"]:
        raise RuntimeError("Daily download failed: no data for SPY. Nothing was published.")
    if health["received"] < 0.6 * health["requested"]:
        raise RuntimeError(f"Daily download too thin ({health['received']} of {health['requested']}).")
    bars = fetch.align(bars, "SPY")
    payload = analyse(bars, meta, cfg, full)
    payload["health"] = {"stock_list": source, **health}
    payload["tracker"] = update_log(payload, bars, cfg)
    attach_backtest(payload)
    C.DATA.mkdir(exist_ok=True)
    (C.DATA / "patterns_latest.json").write_text(json.dumps(_plain(payload), separators=(",", ":")))
    write_page(payload)
    run_markets(payload, cfg)
    _log(f"{payload['asof']}: watch {len(payload['watch']['bull'])} long / {len(payload['watch']['bear'])} short, "
         f"confirmed {len(payload['fresh']['bull'])} / {len(payload['fresh']['bear'])}")
    return payload


def rerender() -> None:
    path = C.DATA / "patterns_latest.json"
    if not path.exists():
        _log("no saved pattern scan yet: page not built")
        return
    payload = json.loads(path.read_text())
    attach_backtest(payload)
    write_page(payload)
    mp = C.DATA / "markets_latest.json"
    if mp.exists():
        write_markets(json.loads(mp.read_text()))
    _log(f"page rebuilt from the {payload['asof']} scan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    rerender() if args.render else run()
