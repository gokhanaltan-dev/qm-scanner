"""Long bases on weekly bars: the move from Stage 1 into Stage 2.

Two shapes are looked for, both 26 weeks to 3 years long:

  * Reversal  - a stock that fell 50% or more from an old high, then went sideways
                for months, testing the same low. The trigger is the top of that
                sideways range (the "ceiling"). RKLB 2022-24, SOFI 2023-24, PLTR 2022-23.
  * Long cup  - a stock in an uptrend that pulled back 20% to 50% from a high and has
                come most of the way back. The trigger is that old high (the "lip").
                LQDA 2024-25.

Each stock is then put in one of these states:

  * breakout     first weekly close above the trigger, on 1.5x normal volume
  * ready        within 15% of the trigger, above a rising or flat 30/40-week average
  * early        (reversal only) first weekly close back above the 30-week average
                 after the low has held: the low-risk entry inside the base
  * pullback     2 to 12 weeks after a breakout, back at the 10-week average and
                 still above the old trigger
  * accumulating a valid base that is not near its trigger yet

Every function takes plain numpy arrays and an index `e` (the week being judged), so
the same code serves the weekly page and the backtest, which sees only bars up to e.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

FIELDS = ("Open", "High", "Low", "Close", "Volume")

DEFAULTS = {
    "min_price": 3.0,              # dollars
    "min_dollar_volume": 5e6,      # 10-week average daily dollar volume
    "min_base_weeks": 26,
    "max_base_weeks": 156,
    "min_drawdown": 0.5,           # reversal: fall from the old high to the base low
    "touch_tol": 0.12,             # lows within 12% of the base low count as tests of it
    "max_base_height": 3.5,        # reversal: ceiling at most 3.5x the base low
    "min_ceiling_age": 8,          # the trigger level must be at least 8 weeks old
    "low_age": 8,                  # the base low must be at least 8 weeks old
    "cup_min_depth": 0.2,
    "min_prior_advance": 0.3,      # cup: rise into the lip
    "ready_within": 0.15,          # ready when price is within 15% of the trigger
    "ma40_min_slope": -0.05,       # 40-week average over 13 weeks: no longer falling hard
    "breakout_volume": 1.5,        # breakout week volume vs the 10-week average
    "pullback_weeks": 12,
    "max_stop_pct": 25.0,          # stops wider than this are pulled in to it
    "time_stop_weeks": 13,         # out if not up 10% after this many weeks
    "time_stop_gain": 0.10,
}


def _f(x) -> float:
    return float(x) if x is not None and np.isfinite(x) else float("nan")


def _safe_ratio(a: float, b: float) -> float:
    return a / b if b and np.isfinite(b) and b > 0 else float("nan")


# ---------------------------------------------------------------------------
# Panels: weekly moving averages and relative strength, once for every stock
# ---------------------------------------------------------------------------
def panels(bars: dict[str, pd.DataFrame], bench: str = "SPY") -> dict[str, pd.DataFrame]:
    c, v = bars["Close"], bars["Volume"]
    out = dict(bars)
    out["s10"] = c.rolling(10).mean()
    out["s30"] = c.rolling(30).mean()
    out["s40"] = c.rolling(40).mean()
    out["av10"] = v.rolling(10, min_periods=6).mean().shift(1)       # before this week
    out["dvol"] = (c * v / 5).rolling(10, min_periods=6).mean()      # per trading day
    out["rs"] = c.div(c[bench], axis=0)
    return out


def arrays(p: dict[str, pd.DataFrame], t: str) -> dict[str, np.ndarray]:
    keys = ("Open", "High", "Low", "Close", "Volume", "s10", "s30", "s40", "av10", "dvol", "rs")
    names = ("o", "h", "l", "c", "v", "s10", "s30", "s40", "av10", "dvol", "rs")
    return {n: p[k][t].to_numpy(dtype=float) for k, n in zip(keys, names)}


# ---------------------------------------------------------------------------
# Base geometry
# ---------------------------------------------------------------------------
def _reversal(a: dict, e: int, cfg: dict) -> dict | None:
    h, l = a["h"], a["l"]
    lo0 = max(0, e - cfg["max_base_weeks"])
    seg = l[lo0:e]
    if np.isfinite(seg).sum() < cfg["min_base_weeks"]:
        return None
    iL = lo0 + int(np.nanargmin(seg))
    L = float(l[iL])
    if not L > 0 or e - iL < cfg["low_age"]:
        return None
    touches = lo0 + np.flatnonzero(seg <= L * (1 + cfg["touch_tol"]))
    first, last = int(touches[0]), int(touches[-1])
    weeks = e - first
    if weeks < cfg["min_base_weeks"]:
        return None
    pre = h[max(0, first - 260):first + 1]
    if np.isfinite(pre).sum() < 10:
        return None
    iH = max(0, first - 260) + int(np.nanargmax(pre))
    H = float(h[iH])
    dd = 1 - L / H
    if dd < cfg["min_drawdown"]:
        return None
    iC = first + int(np.nanargmax(h[first:e]))
    C = float(h[iC])
    if C / L > cfg["max_base_height"]:
        return None
    # separate tests of the low: touches more than 8 weeks apart
    tests = 1 + int(np.sum(np.diff(touches) > 8))
    return {"kind": "reversal", "pivot": C, "pivot_idx": iC, "base_start": first,
            "base_weeks": weeks, "low": L, "low_idx": iL, "last_test": last, "tests": tests,
            "old_high": H, "old_high_idx": iH, "depth": dd, "height": C / L}


def _cup(a: dict, e: int, cfg: dict) -> dict | None:
    h, l = a["h"], a["l"]
    lo0 = max(0, e - cfg["max_base_weeks"])
    seg = h[lo0:e]
    if np.isfinite(seg).sum() < cfg["min_base_weeks"]:
        return None
    iH = lo0 + int(np.nanargmax(seg))
    H = float(h[iH])
    weeks = e - iH
    if weeks < cfg["min_base_weeks"]:
        return None
    iL = iH + int(np.nanargmin(l[iH:e]))
    L = float(l[iL])
    depth = 1 - L / H
    if not (cfg["cup_min_depth"] <= depth < cfg["min_drawdown"]) or e - iL < cfg["low_age"]:
        return None
    before = l[max(0, iH - 52):iH + 1]
    if np.isfinite(before).sum() < 13:
        return None
    adv = H / float(np.nanmin(before)) - 1
    if adv < cfg["min_prior_advance"]:
        return None
    touches = iH + np.flatnonzero(l[iH:e] <= L * (1 + cfg["touch_tol"]))
    tests = 1 + int(np.sum(np.diff(touches) > 8))
    return {"kind": "cup", "pivot": H, "pivot_idx": iH, "base_start": iH, "base_weeks": weeks,
            "low": L, "low_idx": iL, "last_test": int(touches[-1]), "tests": tests,
            "old_high": H, "old_high_idx": iH, "depth": depth, "height": H / L,
            "prior_advance": adv}


def geometry(a: dict, e: int, cfg: dict) -> dict | None:
    return _reversal(a, e, cfg) or _cup(a, e, cfg)


# ---------------------------------------------------------------------------
# What the base looks like this week
# ---------------------------------------------------------------------------
def features(a: dict, e: int, g: dict) -> dict:
    o, h, l, c, v = a["o"], a["h"], a["l"], a["c"], a["v"]
    lo = max(1, e - 25)
    d = c[lo:e + 1] - c[lo - 1:e]
    vv = v[lo:e + 1]
    upv = float(np.nansum(vv[d > 0]))
    dnv = float(np.nansum(vv[d < 0]))
    avg26 = float(np.nanmean(vv))
    rngw = h[lo:e + 1] - l[lo:e + 1]
    pos = np.where(rngw > 0, (c[lo:e + 1] - l[lo:e + 1]) / np.where(rngw > 0, rngw, 1), 0.5)
    big_up = int(np.sum((vv >= 2 * avg26) & (d > 0) & (pos >= 0.5)))
    rs = a["rs"]
    rs_hi = _safe_ratio(rs[e], np.nanmax(rs[max(0, e - 26):e + 1]))
    s10, s30, s40 = a["s10"][e], a["s30"][e], a["s40"][e]
    s40_then = a["s40"][e - 13] if e >= 13 else float("nan")
    rng = h / l - 1
    recent = float(np.nanmean(rng[max(0, e - 5):e + 1]))
    base_rng = float(np.nanmean(rng[g["base_start"]:e + 1]))
    return {
        "close": _f(c[e]), "updown": _safe_ratio(upv, dnv), "big_up": big_up,
        "rs_hi": _f(rs_hi),
        "s10": _f(s10), "s30": _f(s30), "s40": _f(s40),
        "ma40_slope": _f(_safe_ratio(s40, s40_then) - 1),
        "above30": bool(c[e] > s30), "stack": bool(s10 > s30),
        "tight": _f(_safe_ratio(recent, base_rng)),
        "dist": _f(g["pivot"] / c[e] - 1),
        "vol_mult": _f(_safe_ratio(v[e], a["av10"][e])),
        "dvol": _f(a["dvol"][e]),
        "ceiling_age": e - g["pivot_idx"],
        "higher_low": bool(np.nanmin(l[max(0, e - 12):e + 1]) > g["low"] * 1.08),
        "wrange": _f(np.nanmean(rng[max(0, e - 9):e + 1])),
    }


def classify(a: dict, e: int, cfg: dict) -> dict | None:
    """Base geometry, features and state for week e. None when there is no base or the
    stock is too cheap or too thin."""
    c = a["c"]
    if e < 60 or not np.isfinite(c[e]) or not np.isfinite(c[e - 1]):
        return None
    if c[e] < cfg["min_price"] or not (a["dvol"][e] >= cfg["min_dollar_volume"]):
        return None
    g = geometry(a, e, cfg)
    if g is None:
        return None
    f = features(a, e, g)
    P = g["pivot"]
    ma_ok = f["above30"] and f["stack"]
    turning = f["ma40_slope"] >= cfg["ma40_min_slope"]
    aged = f["ceiling_age"] >= cfg["min_ceiling_age"]
    state = None
    if c[e] > P >= c[e - 1] and aged and f["above30"] and turning \
            and f["vol_mult"] >= cfg["breakout_volume"]:
        state = "breakout"
    elif c[e] <= P and c[e] >= P * (1 - cfg["ready_within"]) and ma_ok and turning and aged:
        state = "ready"
    elif (g["kind"] == "reversal" and c[e] > f["s30"] and c[e - 1] <= a["s30"][e - 1]
          and np.nanmin(a["l"][max(0, e - 8):e + 1]) >= g["low"] * 0.97
          and f["ma40_slope"] >= -0.06 and c[e] < P * 0.95):
        state = "early"
    elif c[e] <= P and c[e] >= g["low"] * 1.1 and aged and (f["above30"] or f["updown"] >= 1.2):
        state = "accumulating"
    if state is None:
        return None
    return {**g, **f, "state": state, "e": e}


def recent_breakout(a: dict, e: int, cfg: dict) -> dict | None:
    """The breakout this stock made 2 to `pullback_weeks` weeks ago, if any."""
    for k in range(2, cfg["pullback_weeks"] + 1):
        if e - k < 60:
            break
        r = classify(a, e - k, cfg)
        if r and r["state"] == "breakout":
            return {**r, "weeks_ago": k}
    return None


def pullback(a: dict, e: int, cfg: dict, bo: dict) -> bool:
    """Back at the rising 10-week average and still holding the old trigger."""
    c, l, s10, s30 = a["c"], a["l"], a["s10"], a["s30"]
    since = float(np.nanmax(c[e - bo["weeks_ago"]:e + 1]))
    return bool(c[e] >= bo["pivot"] * 0.97 and l[e] <= s10[e] * 1.03 and c[e] >= s10[e] * 0.97
                and c[e] > s30[e] and c[e] < since and s10[e] > s30[e])


# ---------------------------------------------------------------------------
# Rating: a checklist of how closely the chart matches the pattern
# ---------------------------------------------------------------------------
PARTS = [
    ("accumulation", "Accumulation", 25),
    ("rs", "Relative strength", 20),
    ("ma", "Moving averages", 15),
    ("tight", "Tightening", 15),
    ("near", "Near trigger", 15),
    ("base", "Base quality", 10),
]


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x))) if np.isfinite(x) else 0.0


def score(r: dict) -> dict:
    p = {
        "accumulation": 18 * _clip01((r["updown"] - 0.9) / 0.6) + 7 * _clip01(r["big_up"] / 3),
        "rs": 20 * _clip01((r["rs_hi"] - 0.8) / 0.2),
        "ma": 5 * r["above30"] + 5 * r["stack"] + 5 * _clip01((r["ma40_slope"] + 0.02) / 0.07),
        "tight": 15 * _clip01((1.2 - r["tight"]) / 0.6),
        "near": 15 * _clip01(1 - max(r["dist"], 0) / 0.3),
        "base": 4 * _clip01((r["base_weeks"] - 26) / 52) + 3 * _clip01((r["tests"] - 1) / 2)
                + 3 * r["higher_low"],
    }
    total = round(sum(p.values()))
    return {"score": total, "parts": {k: round(x, 1) for k, x in p.items()}}


def grade(s: int) -> str:
    return "A+" if s >= 85 else "A" if s >= 75 else "B" if s >= 62 else "C"


# ---------------------------------------------------------------------------
# Entry, stop and size for each kind of entry
# ---------------------------------------------------------------------------
def stop_for(a: dict, e: int, r: dict, entry: float, cfg: dict) -> tuple[float, bool]:
    """Below the lows of the last few weeks (13 for an early entry, the breakout week
    and the pullback week otherwise), never more than max_stop_pct below the entry."""
    l = a["l"]
    if r["state"] == "early":
        ref = float(np.nanmin(l[max(0, e - 12):e + 1]))
    elif r["state"] == "pullback":
        ref = min(float(l[e]), r["pivot"] * 0.95)
    else:
        ref = float(np.nanmin(l[max(0, e - 4):e + 1]))
    stop = ref * 0.99
    cap = entry * (1 - cfg["max_stop_pct"] / 100)
    return (max(stop, cap), stop < cap)


def size(entry: float, stop: float, account: dict, factor: float = 1.0) -> dict:
    dist = entry - stop
    risk_usd = account["size_usd"] * account["risk_per_trade_pct"] / 100 * factor
    shares = math.floor(risk_usd / dist) if dist > 0 else 0
    cap_shares = math.floor(account["size_usd"] * account["max_position_pct"] / 100 / entry)
    capped = shares > cap_shares
    shares = min(shares, cap_shares)
    return {"entry": round(entry, 2), "stop": round(stop, 2),
            "risk_pct": round(dist / entry * 100, 1), "shares": int(shares),
            "position_pct": round(shares * entry / account["size_usd"] * 100, 1),
            "risk_usd": round(shares * dist), "capped": bool(capped)}


# ---------------------------------------------------------------------------
# Trade simulation on weekly bars (backtest)
# ---------------------------------------------------------------------------
def walk(a: dict, t: int, entry: float, stop: float, cfg: dict, intraweek: bool,
         max_hold: int = 156) -> dict:
    """Follow one trade from week t (the entry week).

    Exits: the stop (at the stop, or the open if it gaps under); a weekly close under
    the 30-week average (sold at the next open); the time stop (not up
    time_stop_gain after time_stop_weeks, sold at the next open); max_hold weeks.
    """
    o, l, c, s30 = a["o"], a["l"], a["c"], a["s30"]
    T = len(c)
    ambiguous = False
    why = None
    px = None
    w = t
    if intraweek and l[t] <= stop:
        if c[t] < entry:
            px, why = stop, "stop"
        else:
            ambiguous = True
    while px is None:
        if w > t or not intraweek:
            if not np.isfinite(c[w]):
                break
            if o[w] <= stop:
                px, why = o[w], "stop"
                break
            if l[w] <= stop:
                px, why = stop, "stop"
                break
        nxt = w + 1
        if c[w] < s30[w]:
            why = "30-week"
        elif w - t + 1 == cfg["time_stop_weeks"] and c[w] < entry * (1 + cfg["time_stop_gain"]):
            why = "time"
        elif w - t >= max_hold:
            px, why = c[w], "max hold"
            break
        if why:
            if nxt < T and np.isfinite(o[nxt]):
                px, w = o[nxt], nxt
            else:
                px = c[w]
            break
        if nxt >= T:
            break
        w = nxt
    if px is None:          # still open at the end of the data: marked at the last close
        last = int(np.flatnonzero(np.isfinite(c[:T]))[-1])
        px, w, why = c[last], last, "open"
    best = float(np.nanmax(a["h"][t:w + 1]))
    return {"exit": float(px), "exit_idx": int(w), "weeks": int(w - t), "why": why,
            "r": float((px - entry) / (entry - stop)), "ret": float(px / entry - 1),
            "best": float(best / entry - 1), "ambiguous": ambiguous}
