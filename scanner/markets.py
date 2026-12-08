"""The big picture: US indexes, sectors, industries, world markets and other assets.

Built in the same evening run as the chart-pattern page (scanner/patterns_scan.py) and
published at /markets/. For every instrument: trend state against its 50- and 200-day
EMA, returns, distance from its 52-week high, relative strength, and any classical
pattern (same detector and rules as the stock page) near or through its boundary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import patterns as P
from . import rsi as X

# (group, ticker, name). ETFs for US groups (they trade, and they have volume);
# Yahoo index symbols for world markets.
GROUPS = {
    "us": "US indexes",
    "sector": "US sectors",
    "industry": "US industries",
    "world": "World markets",
    "cross": "Rates, dollar, commodities, crypto",
}
UNIVERSE = [
    ("us", "SPY", "S&P 500"), ("us", "QQQ", "Nasdaq 100"), ("us", "DIA", "Dow Jones"),
    ("us", "RSP", "S&P 500 equal weight"), ("us", "MDY", "S&P 400 mid caps"),
    ("us", "IWM", "Russell 2000"),
    ("sector", "XLK", "Technology"), ("sector", "XLC", "Communication services"),
    ("sector", "XLY", "Consumer discretionary"), ("sector", "XLF", "Financials"),
    ("sector", "XLI", "Industrials"), ("sector", "XLB", "Materials"),
    ("sector", "XLE", "Energy"), ("sector", "XLV", "Health care"),
    ("sector", "XLP", "Consumer staples"), ("sector", "XLU", "Utilities"),
    ("sector", "XLRE", "Real estate"),
    ("industry", "SMH", "Semiconductors"), ("industry", "IGV", "Software"),
    ("industry", "CIBR", "Cybersecurity"), ("industry", "SKYY", "Cloud computing"),
    ("industry", "FDN", "Internet"), ("industry", "BOTZ", "Robotics & AI"),
    ("industry", "XBI", "Biotech"), ("industry", "IHI", "Medical devices"),
    ("industry", "KBE", "Banks"), ("industry", "KRE", "Regional banks"),
    ("industry", "IAI", "Brokers & exchanges"), ("industry", "KIE", "Insurance"),
    ("industry", "ITB", "Homebuilders"), ("industry", "XRT", "Retail"),
    ("industry", "IYT", "Transports"), ("industry", "JETS", "Airlines"),
    ("industry", "ITA", "Aerospace & defence"), ("industry", "PAVE", "Infrastructure"),
    ("industry", "XOP", "Oil & gas producers"), ("industry", "OIH", "Oil services"),
    ("industry", "XME", "Metals & mining"), ("industry", "COPX", "Copper miners"),
    ("industry", "GDX", "Gold miners"), ("industry", "SIL", "Silver miners"),
    ("industry", "URA", "Uranium"), ("industry", "TAN", "Solar"),
    ("industry", "LIT", "Lithium & batteries"), ("industry", "ARKK", "Disruptive innovation"),
    ("world", "ACWI", "MSCI All-Country World (USD)"), ("world", "EEM", "MSCI Emerging Markets (USD)"),
    ("world", "^FTSE", "UK FTSE 100"), ("world", "^GDAXI", "Germany DAX"),
    ("world", "^FCHI", "France CAC 40"), ("world", "^STOXX50E", "Euro Stoxx 50"),
    ("world", "FTSEMIB.MI", "Italy FTSE MIB"), ("world", "^IBEX", "Spain IBEX 35"),
    ("world", "^SSMI", "Switzerland SMI"), ("world", "^AEX", "Netherlands AEX"),
    ("world", "XU100.IS", "Turkey BIST 100"), ("world", "^N225", "Japan Nikkei 225"),
    ("world", "^HSI", "Hong Kong Hang Seng"), ("world", "FXI", "China large caps (USD)"),
    ("world", "^NSEI", "India Nifty 50"), ("world", "^KS11", "South Korea KOSPI"),
    ("world", "^TWII", "Taiwan TAIEX"), ("world", "^AXJO", "Australia ASX 200"),
    ("world", "^GSPTSE", "Canada TSX"), ("world", "^BVSP", "Brazil Bovespa"),
    ("world", "^MXX", "Mexico IPC"),
    ("cross", "^TNX", "US 10-year yield"), ("cross", "TLT", "US 20+ year Treasuries"),
    ("cross", "DX-Y.NYB", "US dollar index"), ("cross", "GC=F", "Gold"),
    ("cross", "SI=F", "Silver"), ("cross", "HG=F", "Copper"),
    ("cross", "CL=F", "Crude oil (WTI)"), ("cross", "BTC-USD", "Bitcoin"),
]
# Latest regular close of each market in UTC (the later of summer and winter time), so
# that a run during a market's session never treats its unfinished day as a close.
CLOSE_UTC = {
    "^FTSE": 16.6, "^GDAXI": 16.6, "^FCHI": 16.6, "^STOXX50E": 16.6, "FTSEMIB.MI": 16.6,
    "^IBEX": 16.6, "^SSMI": 16.6, "^AEX": 16.6, "XU100.IS": 15.2, "^N225": 6.5,
    "^HSI": 8.2, "^NSEI": 10.0, "^KS11": 6.6, "^TWII": 5.6, "^AXJO": 6.2,
    "GC=F": 22.0, "SI=F": 22.0, "HG=F": 22.0, "CL=F": 22.0, "DX-Y.NYB": 22.0,
    "BTC-USD": 24.0,
}
US_CLOSE_UTC = 21.1          # US-listed ETFs and North/South American indexes


def unfinished(t: str, last: pd.Timestamp, now: pd.Timestamp | None = None) -> bool:
    """True when the last bar is today's and that market has not closed yet."""
    now = now or pd.Timestamp.now(tz="UTC")
    if last.date() < now.date():
        return False
    close = CLOSE_UTC.get(t, US_CLOSE_UTC)
    return now.hour + now.minute / 60 < close


BENCH = {"us": "SPY", "sector": "SPY", "industry": "SPY", "world": "ACWI"}
HISTORY_DAYS = 365 * 3 + 60
CHART_WEEKS = 130
CONFIRM_WINDOW = 5


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _chg(c: np.ndarray, n: int) -> float:
    return float(c[-1] / c[-1 - n] - 1) if len(c) > n and c[-1 - n] > 0 else float("nan")


def state(c: float, e50: float, e200: float, slope: float) -> str:
    if not np.isfinite(e200):
        return "n/a"
    if c > e50 > e200 and slope > 0:
        return "Uptrend"
    if c < e50 < e200 and slope < 0:
        return "Downtrend"
    return "Above 200-day" if c > e200 else "Below 200-day"


def _weekly_chart(df: pd.DataFrame, ema200: np.ndarray, r=None, divs=None) -> tuple[dict, pd.DatetimeIndex]:
    """Weekly bars for the last CHART_WEEKS weeks, with the 200-day EMA and the daily RSI
    sampled at each week's close, and divergences placed on their weeks."""
    d = df.assign(ema200=ema200, rsi=r if r is not None else np.nan)
    w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last",
                                 "Volume": "sum", "ema200": "last", "rsi": "last"}).dropna(subset=["Close"])
    w = w.iloc[-CHART_WEEKS:]
    out = {"open": [_r(x) for x in w["Open"]], "high": [_r(x) for x in w["High"]],
           "low": [_r(x) for x in w["Low"]], "close": [_r(x) for x in w["Close"]],
           "volume": [_r(x, 0) for x in w["Volume"]], "ema200": [_r(x) for x in w["ema200"]],
           "dates": [x.strftime("%Y-%m-%d") for x in w.index]}
    if r is not None:
        out["rsi"] = [_r(x, 1) for x in w["rsi"]]
        wk = w.index.values
        dv = []
        for v in divs or []:
            a_, b_ = (int(np.searchsorted(wk, df.index.values[v[k]])) for k in ("i1", "i2"))
            if 0 <= a_ < len(wk) and b_ < len(wk):
                dv.append({**{k: v[k] for k in ("side", "kind")}, "i1": a_, "i2": b_,
                           "p1": round(v["p1"], 4), "p2": round(v["p2"], 4),
                           "r1": round(v["r1"], 1), "r2": round(v["r2"], 1)})
        out["divs"] = dv
    return out, w.index


def _pattern(a: dict, dates: pd.DatetimeIndex, cfg: dict) -> dict | None:
    """A confirmation in the last few sessions, else the nearest-to-trigger pattern on
    either side within reach."""
    e = len(a["c"]) - 1
    for side in ("bull", "bear"):
        for d in range(e - CONFIRM_WINDOW + 1, e + 1):
            p = P.active(a, d, side, cfg)
            if p is not None and P.confirmed(a, d, p):
                bo = P.breakout_day(a, d, p)
                fw = P.follow(a, p, bo, cfg)
                return {**_pat(p, dates), "confirmed": dates[d].strftime("%Y-%m-%d"),
                        "entry": bo["close"], "lfd": bo["lfd_level"], "status": fw["status"]}
    best = None
    for side in ("bull", "bear"):
        p = P.best(P.detect_all(a, e, side, cfg), cfg)
        if p is not None and p["dist"] <= cfg["watch_within"] and (best is None or p["dist"] < best["dist"]):
            best = p
    return _pat(best, dates) if best else None


def _pat(p: dict, dates) -> dict:
    keep = ("side", "kind", "name", "boundary", "confirm_at", "target", "extreme", "negation",
            "days", "height", "tests", "reversal", "dist")
    return {**{k: p[k] for k in keep}, "start_date": dates[p["start"]].strftime("%Y-%m-%d")}


def analyse(cfg: dict, fetch_fn=None) -> dict:
    """Download and analyse every instrument. fetch_fn(tickers, days) -> (bars, health)."""
    if fetch_fn is None:
        from .fetch import fetch_bars as fetch_fn
    mcfg = {**cfg, "watch_within": 0.10, "min_price": 0, "min_dollar_volume": 0}
    tickers = [t for _, t, _ in UNIVERSE]
    bars, health = fetch_fn(tickers, HISTORY_DAYS)
    rows = []
    perf6 = {}
    series = {}
    for g, t, name in UNIVERSE:
        if not bars or t not in bars["Close"]:
            continue
        df = pd.DataFrame({f: bars[f][t] for f in ("Open", "High", "Low", "Close", "Volume") if f in bars})
        df = df.dropna(subset=["Close"])
        df = df[df["Close"] > 0]
        if len(df) and unfinished(t, df.index[-1]):
            df = df.iloc[:-1]
        if len(df) < 260:
            continue
        for f in ("Open", "High", "Low"):
            df[f] = df[f].fillna(df["Close"])
        df["Volume"] = df["Volume"].fillna(0)
        series[t] = df
        perf6[t] = _chg(df["Close"].to_numpy(), 126)
    for g, t, name in UNIVERSE:
        df = series.get(t)
        if df is None:
            continue
        c = df["Close"].to_numpy(dtype=float)
        e50, e200 = _ema(c, 50), _ema(c, 200)
        slope = e200[-1] / e200[-21] - 1 if np.isfinite(e200[-21]) else float("nan")
        hi52 = float(np.nanmax(df["High"].to_numpy()[-252:]))
        bench = BENCH.get(g)
        rs = float((1 + perf6[t]) / (1 + perf6[bench]) - 1) if bench and bench != t and bench in perf6 else None
        a = P.prepare(*(df[f].to_numpy(dtype=float) for f in ("Open", "High", "Low", "Close", "Volume")))
        r = X.rsi(c)
        divs = X.divergences(a["h"], a["l"], c, ema200=e200, r=r)
        last_day = len(c) - 1
        fresh_divs = X.recent(divs, last_day, 21)
        shown = [v for v in divs if v["confirm"] >= last_day - 130]    # last ~6 months on the tile
        try:
            pat = _pattern(a, df.index, mcfg)
        except Exception as err:          # a broken series never stops the page
            print(f"[markets] {t}: {err}", flush=True)
            pat = None
        ch, _ = _weekly_chart(df, e200, r, shown)
        pch = None
        if pat:
            # a chart zoomed on the pattern, like the stock cards (weekly when long)
            from .patterns_scan import chart as pchart_data, weekly
            start = int(np.searchsorted(df.index.values, np.datetime64(pat["start_date"])))
            dates = [d.strftime("%Y-%m-%d") for d in df.index]
            pch = weekly(pchart_data(a, dates, start, len(c) - 1, e200, r, divs))
        rows.append({
            "group": g, "ticker": t, "name": name, "asof": df.index[-1].strftime("%Y-%m-%d"),
            "close": float(c[-1]), "ema50": _r(e50[-1]), "ema200": _r(e200[-1]),
            "vs200": _r(c[-1] / e200[-1] - 1), "slope200": _r(slope),
            "state": state(c[-1], e50[-1], e200[-1], slope),
            "w1": _r(_chg(c, 5)), "m1": _r(_chg(c, 21)), "m3": _r(_chg(c, 63)),
            "m6": _r(perf6[t]), "m12": _r(_chg(c, 252)), "off_high": _r(c[-1] / hi52 - 1),
            "rs6": _r(rs), "pattern": pat, "_chart": ch, "_pchart": pch,
            "rsi": _r(r[-1], 1),
            "divs": [{"side": v["side"], "kind": v["kind"], "name": X.name(v),
                      "d1": df.index[v["i1"]].strftime("%Y-%m-%d"), "d2": df.index[v["i2"]].strftime("%Y-%m-%d"),
                      "r1": round(v["r1"], 1), "r2": round(v["r2"], 1)} for v in fresh_divs],
        })
    return {"rows": rows, "health": health}


def summary(rows: list[dict], breadth: dict | None) -> dict:
    """Headline numbers for the page."""
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    out = {}
    for g, rs in by.items():
        ok = [r for r in rs if r["vs200"] is not None]
        out[g] = {"n": len(ok), "above200": sum(r["vs200"] > 0 for r in ok),
                  "uptrend": sum(r["state"] == "Uptrend" for r in ok),
                  "downtrend": sum(r["state"] == "Downtrend" for r in ok)}
    spy = next((r for r in rows if r["ticker"] == "SPY"), None)
    b200 = breadth["above200"] if breadth else None
    score = 0
    if spy and spy["vs200"] is not None:
        score += 1 if spy["vs200"] > 0 else -1
    if b200 is not None:
        score += 1 if b200 > 0.55 else -1 if b200 < 0.45 else 0
    if "sector" in out and out["sector"]["n"]:
        f = out["sector"]["above200"] / out["sector"]["n"]
        score += 1 if f > 0.6 else -1 if f < 0.4 else 0
    if "world" in out and out["world"]["n"]:
        f = out["world"]["above200"] / out["world"]["n"]
        score += 1 if f > 0.6 else -1 if f < 0.4 else 0
    verdict = "Risk on" if score >= 3 else "Risk off" if score <= -3 else "Leaning up" if score > 0 \
        else "Leaning down" if score < 0 else "Mixed"
    return {"groups": out, "score": score, "verdict": verdict}
