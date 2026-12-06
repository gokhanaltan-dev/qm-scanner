"""RSI and RSI divergences on daily bars.

RSI is Wilder's 14-day RSI. A divergence compares two swing lows (or highs) of price
with the RSI at the same two bars:

  Regular bullish   price makes a lower low, RSI a higher low; the first RSI low is
                    under 40 (the selling was already exhausting). A reversal signal.
  Regular bearish   price makes a higher high, RSI a lower high; the first RSI high is
                    over 60. A warning that the advance is losing momentum.
  Hidden bullish    price makes a higher low, RSI a lower low, with the stock above its
                    200-day EMA: a pullback in an uptrend that reset momentum.
  Hidden bearish    price makes a lower high, RSI a higher high, below the 200-day.

Swing points are the lowest low / highest high within 5 sessions either side, so a
divergence is only known 5 sessions after its second point: that day is its
"confirmation" and nothing in it depends on later bars. The two points must be 8 to 60
sessions apart, and neither price nor RSI may cut through the straight line joining
them in between (otherwise the two points are not the ones a chartist would connect).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .patterns import pivots

DEFAULTS = {
    "length": 14,
    "pivot_k": 5,
    "min_gap": 8,          # sessions between the two swing points
    "max_gap": 60,
    "rsi_diff": 3.0,       # RSI points the second reading must differ by
    "bull_zone": 40.0,     # regular bullish: first RSI low under this
    "bear_zone": 60.0,     # regular bearish: first RSI high over this
}


def rsi(c, n: int = 14) -> np.ndarray:
    c = pd.Series(np.asarray(c, dtype=float))
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = up / dn
        out = 100 - 100 / (1 + rs)
    out[(dn == 0) & (up > 0)] = 100.0
    return out.to_numpy()


def _clean_line(x: np.ndarray, i1: int, i2: int, above: bool, tol: float) -> bool:
    """True when x between i1 and i2 stays on one side of the line joining them."""
    if i2 - i1 < 2:
        return True
    t = np.arange(i1 + 1, i2)
    line = x[i1] + (x[i2] - x[i1]) * (t - i1) / (i2 - i1)
    seg = x[i1 + 1:i2]
    ok = np.isfinite(seg)
    if above:
        return bool(np.all(seg[ok] >= line[ok] - tol))
    return bool(np.all(seg[ok] <= line[ok] + tol))


def divergences(h, l, c, cfg: dict | None = None, ema200=None, r=None) -> list[dict]:
    """Every divergence in the series, in order of confirmation."""
    cfg = {**DEFAULTS, **(cfg or {})}
    h, l, c = (np.asarray(x, dtype=float) for x in (h, l, c))
    if r is None:
        r = rsi(c, cfg["length"])
    if ema200 is None:
        ema200 = pd.Series(c).ewm(span=200, adjust=False, min_periods=200).mean().to_numpy()
    k = cfg["pivot_k"]
    with np.errstate(invalid="ignore"):
        lows = np.flatnonzero(pivots(-l, k))
        highs = np.flatnonzero(pivots(h, k))
    out = []
    for side, pts, px in (("bull", lows, l), ("bear", highs, h)):
        sign = 1 if side == "bull" else -1
        for n2, i2 in enumerate(pts):
            if not (np.isfinite(r[i2]) and np.isfinite(px[i2])):
                continue
            # the most recent earlier swing that makes a clean divergence with this one
            for i1 in pts[:n2][::-1]:
                gap = i2 - i1
                if gap < cfg["min_gap"]:
                    continue
                if gap > cfg["max_gap"]:
                    break
                if not (np.isfinite(r[i1]) and np.isfinite(px[i1])):
                    continue
                lower_price = sign * (px[i2] - px[i1]) < 0      # lower low / higher high
                higher_rsi = sign * (r[i2] - r[i1]) >= cfg["rsi_diff"]
                kind = None
                if lower_price and higher_rsi:
                    zone_ok = r[i1] < cfg["bull_zone"] if side == "bull" else r[i1] > cfg["bear_zone"]
                    if zone_ok:
                        kind = "regular"
                elif not lower_price and sign * (r[i2] - r[i1]) <= -cfg["rsi_diff"]:
                    trend = ema200[i2]
                    if np.isfinite(trend) and sign * (c[i2] - trend) > 0:
                        kind = "hidden"
                if kind is None:
                    continue
                # nothing in between cuts the lines a chartist would draw
                ptol = float(abs(px[i1]) * 0.005)
                if not _clean_line(px, i1, i2, above=(side == "bull"), tol=ptol):
                    continue
                if not _clean_line(r, i1, i2, above=(side == "bull"), tol=1.0):
                    continue
                conf = i2 + k
                if conf >= len(c):
                    break
                out.append({"side": side, "kind": kind, "i1": int(i1), "i2": int(i2), "confirm": int(conf),
                            "p1": float(px[i1]), "p2": float(px[i2]),
                            "r1": float(r[i1]), "r2": float(r[i2])})
                break
    out.sort(key=lambda d: d["confirm"])
    return out


def name(d: dict) -> str:
    return f"{d['kind'].capitalize()} {'bullish' if d['side'] == 'bull' else 'bearish'} divergence"


def recent(divs: list[dict], e: int, days: int = 10) -> list[dict]:
    """Divergences confirmed in the last `days` sessions up to e."""
    return [d for d in divs if e - days < d["confirm"] <= e]


def within(divs: list[dict], start: int, end: int, side: str | None = None, kind: str | None = None) -> list[dict]:
    """Divergences whose second point falls in [start, end] and were confirmed by end."""
    return [d for d in divs if start <= d["i2"] <= end and d["confirm"] <= end
            and (side is None or d["side"] == side) and (kind is None or d["kind"] == kind)]
