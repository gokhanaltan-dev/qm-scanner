"""Classical chart patterns on daily bars, in the Edwards & Magee / Tech Charts style.

Every pattern here has a horizontal boundary: a price level that has turned the stock
back at least twice and that it has not closed through.

  Bullish (boundary = resistance)        Bearish (boundary = support)
  - H&S bottom                           - H&S top
  - Cup & handle                         - Descending triangle
  - Ascending triangle                   - Rectangle (top or continuation)
  - Rectangle                            - Double top
  - Double bottom

Rules, as Tech Charts states them:

  * Breakout is confirmed by a daily close at least 3% beyond the boundary.
  * Price target = the pattern's height (boundary to the extreme inside the pattern),
    added to the boundary (subtracted for breakdowns).
  * Target area = 80% to 100% of the way to the target.
  * Negation level: here, the last swing low inside the pattern (lowest bar within 5
    sessions either side), i.e. the right shoulder of an H&S, the handle of a cup, the last low of a
    triangle or rectangle.
    A daily close beyond it means the pattern failed.
  * Last full day: the bar before the first close beyond the boundary. Its low is the
    tight stop for those who use one, and it separates Type 2 from Type 3 breakouts:
      Type 1  reached the target area without coming back to the boundary
      Type 2  came back to the boundary but held the last full day's low
      Type 3  closed beyond the last full day's low but held the negation level

Bearish patterns are found by running the bullish code on inverted prices (1/price),
which turns support into resistance while keeping percentage geometry; levels are
mapped back and targets are measured in ordinary prices.

Functions take numpy arrays and an index e (the day being judged) and look only at
bars up to e, so the live scan and the backtest share the same code.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = {
    "min_price": 5.0,            # dollars
    "min_dollar_volume": 5e6,    # 50-day average daily dollar volume
    "pivot_k": 5,                # a swing high is the highest bar within 5 days either side
    "min_days": 40,              # about two months
    "max_days": 520,             # about two years
    "touch_tol": 0.035,          # highs within 3.5% under the boundary count as tests
    "spike_tol": 0.06,           # wicks up to 6% through the boundary are tolerated (closes count)
    "min_height": 0.08,          # pattern height as a share of the boundary
    "max_height": 0.60,
    "confirm": 0.03,             # the 3% daily-close confirmation
    "watch_within": 0.08,        # on the watchlist when the close is within 8% of the boundary
    "carry_days": 25,            # a pattern found up to 25 sessions ago can still confirm
    "target_area": 0.8,
    "max_track_days": 252,       # breakouts unresolved after a year are closed as "expired"
    # Grade A (long side), from the backtest: a pattern of 6 months or more, the stock and
    # the S&P 500 above their 200-day EMA, the stock ahead of the S&P 500 over 6 months,
    # and $20m a day of trading
    "grade_min_days": 126,
    "grade_min_dollar_volume": 2e7,
}

BULL_NAMES = {"hs": "H&S bottom", "cup": "Cup & handle", "asc": "Ascending triangle",
              "rect": "Rectangle", "dbl": "Double bottom"}
BEAR_NAMES = {"hs": "H&S top", "cup": "Inverse cup & handle", "asc": "Descending triangle",
              "rect": "Rectangle", "dbl": "Double top"}


# ---------------------------------------------------------------------------
# Swing highs, computed once per series without looking ahead
# ---------------------------------------------------------------------------
def pivots(h: np.ndarray, k: int) -> np.ndarray:
    """True at i when h[i] is the highest of h[i-k .. i+k]. Only usable at day e for
    i <= e - k (the bars to its right must exist); the last k days are handled apart."""
    n = len(h)
    hh = np.where(np.isfinite(h), h, -np.inf)
    out = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(hh, 2 * k + 1).max(axis=1)
    mid = hh[k:n - k]
    out[k:n - k] = (mid >= win) & np.isfinite(mid)
    return out


def prepare(o, h, l, c, v) -> dict:
    """Arrays for one stock, bullish view and inverted (bearish) view."""
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    with np.errstate(divide="ignore", invalid="ignore"):
        ih, il, ic = 1 / l, 1 / h, 1 / c
    return {"o": o, "h": h, "l": l, "c": c, "v": v,
            "bull": {"h": h, "l": l, "c": c},
            "bear": {"h": ih, "l": il, "c": ic}}


def _piv(a: dict, side: str, k: int) -> np.ndarray:
    key = "piv_" + side
    if key not in a:
        a[key] = pivots(a[side]["h"], k)
    return a[key]


def _lpiv(a: dict, side: str, k: int) -> np.ndarray:
    """Swing lows (k days either side) in this side's frame."""
    key = "lpiv_" + side
    if key not in a:
        with np.errstate(invalid="ignore"):
            a[key] = pivots(-a[side]["l"], k)
    return a[key]


# ---------------------------------------------------------------------------
# Detection in the bullish frame (boundary = resistance above price)
# ---------------------------------------------------------------------------
def _why(cfg, msg, j):
    if cfg.get("debug"):
        print("   skip", j, msg)


def _detect(h, l, c, piv, lpiv, e: int, cfg: dict) -> list[dict]:
    k = cfg["pivot_k"]
    tol, spike = cfg["touch_tol"], cfg["spike_tol"]
    if e < cfg["min_days"] + 2 * k or not np.isfinite(c[e]):
        return []
    w0 = max(0, e - cfg["max_days"])
    done = w0 + np.flatnonzero(piv[w0:e - k + 1])                # confirmed swing highs
    tail = np.arange(max(w0, e - k + 1), e + 1)
    tail = tail[np.isfinite(h[tail])]
    cur = int(tail[np.nanargmax(h[tail])]) if len(tail) else None   # the latest push
    cands = list(done) + ([cur] if cur is not None else [])
    if not cands:
        return []
    # A boundary is a level that nothing since has closed 3% through, and that wicks
    # have not overshot by more than `spike`. Candidates are tried nearest to price first.
    conf = cfg["confirm"]
    seen: list[float] = []
    found: list[dict] = []
    for j in sorted([i for i in cands if h[i] >= c[e] * (1 - tol)], key=lambda i: h[i])[:12]:
        anchor = float(h[j])
        if not anchor > 0 or any(abs(anchor / x - 1) < 0.01 for x in seen):
            _why(cfg, "dup", j)
            continue
        seen.append(anchor)
        near = [i for i in cands_all(done, cur) if w0 <= i <= e
                and anchor * (1 - tol) <= h[i] <= anchor * (1 + tol)]
        reps = [h[i] for i in near if i <= e - k] or [anchor]
        R = float(np.median(reps))
        # the zone below R: since the last close more than 3% above it (or a wick
        # far above it)
        out_c = c[w0:e + 1] >= R * (1 + conf)
        out_h = h[w0:e + 1] > R * (1 + spike)
        brk = w0 + np.flatnonzero(out_c | out_h)
        zone = int(brk[-1]) + 1 if len(brk) else w0
        from_above = len(brk) > 0
        if zone > e - cfg["min_days"]:
            _why(cfg, "zone too short", j)
            continue
        hits = [i for i in cands_all(done, cur) if zone <= i <= e
                and R * (1 - tol) <= h[i] <= R * (1 + spike)]
        if len(hits) < 2:
            _why(cfg, "fewer than 2 hits", j)
            continue
        first = hits[0]
        s = zone if from_above else first
        days = e - s
        if days < cfg["min_days"] or days > cfg["max_days"]:
            _why(cfg, f"days {days}", j)
            continue
        seg = l[s:e + 1]
        if np.isfinite(seg).sum() < cfg["min_days"] * 0.8:
            _why(cfg, 'if np.isfinite(seg).sum() < cfg["min_days"] * 0.8:', j if "j" in dir() else None)
            continue
        iL = s + int(np.nanargmin(seg))
        L = float(l[iL])
        height = (R - L) / R
        if not (cfg["min_height"] <= height <= cfg["max_height"]):
            _why(cfg, 'if not (cfg["min_height"] <= height <= cfg["max_height"]):', j if "j" in dir() else None)
            continue
        # separate tests: the price has to back off between them
        need = R - max(0.04 * R, 0.35 * (R - L))
        groups: list[list[int]] = []
        for i in hits:
            if groups and np.nanmin(l[groups[-1][-1]:i + 1]) > need:
                groups[-1].append(i)
            else:
                groups.append([i])
        tests = [g[int(np.argmax([h[x] for x in g]))] for g in groups]
        live = tests[-1] > e - k          # the last test is the push under way now
        n_done = len(tests) - live
        if len(tests) < 2 or n_done < 1:
            _why(cfg, 'if len(tests) < 2 or n_done < 1:', j if "j" in dir() else None)
            continue
        # the troughs: before the first test (when the pattern started from above),
        # between tests, and after the last completed test
        done_tests = tests[:n_done]
        bounds = ([s] if from_above else []) + done_tests + [e + 1]
        troughs = []
        for n_, (a_, b_) in enumerate(zip(bounds[:-1], bounds[1:])):
            a1 = a_ if (n_ == 0 and from_above) else a_ + 1     # not the test bar itself
            if b_ - a1 < 1:
                continue
            t = a1 + int(np.nanargmin(l[a1:b_]))
            troughs.append((t, float(l[t])))
        if not troughs:
            _why(cfg, 'if not troughs:', j if "j" in dir() else None)
            continue
        last_low_i, last_low = troughs[-1] if troughs[-1][0] > done_tests[-1] else (None, None)
        if last_low is None:
            _why(cfg, 'if last_low is None:', j if "j" in dir() else None)
            continue
        # negation: the last swing low (5 days either side) since the pattern low,
        # i.e. the right shoulder, the handle or the last low of a range
        k2 = k
        sw = iL + np.flatnonzero(lpiv[iL:max(iL, e - k2 + 1)])
        sw = [i for i in sw if l[i] < c[e]]
        if sw:
            last_low_i, last_low = int(sw[-1]), float(l[sw[-1]])
        shape = _shape(h, l, c, s, e, R, L, iL, from_above, done_tests, live, troughs, cfg)
        if shape is None:
            _why(cfg, 'if shape is None:', j if "j" in dir() else None)
            continue
        found.append({"R": R, "L": L, "iL": iL, "s": s, "e": e, "days": days, "height": height,
                      "from_above": from_above, "tests": len(tests), "test_idx": tests,
                      "troughs": troughs, "neg": last_low, "neg_idx": last_low_i, **shape})
    return found


def cands_all(done, cur):
    return list(done) + ([cur] if cur is not None and (not len(done) or cur > done[-1]) else [])


def _shape(h, l, c, s, e, R, L, iL, from_above, done_tests, live, troughs, cfg) -> dict | None:
    H = R - L
    n = len(done_tests)
    lows = [v for _, v in troughs]
    idx = [i for i, _ in troughs]
    span = max(e - s, 1)
    # H&S: the head (lowest low) has a clearly higher shoulder on each side
    if iL in idx:
        p = idx.index(iL)
        if 0 < p < len(idx) - 1:
            ls, rs = min(lows[:p]), min(lows[p + 1:])
            lsi = idx[lows.index(ls)]
            rsi = idx[p + 1 + lows[p + 1:].index(rs)]
            pos = (iL - s) / span
            if (ls >= L + 0.15 * H and rs >= L + 0.15 * H and ls <= L + 0.8 * H
                    and rs <= L + 0.8 * H and 0.2 <= pos <= 0.8 and (rsi - lsi) >= 0.35 * span):
                return {"kind": "hs", "head": L, "ls": ls, "rs": rs}
    # Cup & handle: one lip before the cup low, the first test after it is the right
    # lip, and whatever follows (even small tests of its own) is a shallow, short handle
    before = [i for i in done_tests if i < iL]
    after_t = [i for i in done_tests if i > iL]
    if not from_above and len(before) == 1 and after_t:
        lip_l, lip_r = before[0], after_t[0]
        cup_len = lip_r - lip_l
        pos = (iL - lip_l) / max(cup_len, 1)
        handle_len = e - lip_r
        hv = float(np.nanmin(l[lip_r + 1:e + 1])) if handle_len >= 1 else np.nan
        prior = l[max(0, lip_l - 126):lip_l + 1]
        adv = R / np.nanmin(prior) - 1 if np.isfinite(prior).any() else 0
        if (0.2 <= pos <= 0.8 and cup_len >= cfg["min_days"] * 0.75
                and 5 <= handle_len <= max(0.45 * cup_len, 10) and np.isfinite(hv)
                and R - hv <= 0.6 * H and R - hv >= 0.02 * R and adv >= 0.2):
            return {"kind": "cup", "handle": hv, "prior_advance": float(adv)}
    if n < 1:
        return None
    # Ascending triangle: each low after the pattern low is higher, by a real margin
    after = [v for i, v in troughs if i >= iL]
    if n >= 2 and len(after) >= 3 and all(b - a >= 0.1 * H for a, b in zip(after, after[1:])):
        return {"kind": "asc"}
    near_low = [v for v in lows if v <= L + 0.25 * H]
    if n >= 2 and len(near_low) >= 2 and H / R <= 0.45:
        return {"kind": "rect"}
    if n == 1 and len(near_low) >= 2 and H / R <= 0.45:
        return {"kind": "dbl"}
    return None


# ---------------------------------------------------------------------------
# Public: a pattern for one side, in ordinary prices
# ---------------------------------------------------------------------------
def _to_prices(a: dict, e: int, side: str, p: dict, cfg: dict) -> dict | None:
    neg_raw = p["neg"]
    if side == "bull":
        R, ext, neg = p["R"], p["L"], neg_raw
        target = R + (R - ext)
    else:
        R, ext, neg = 1 / p["R"], 1 / p["L"], 1 / neg_raw
        target = R - (ext - R)
        if target <= 0:
            return None
    sign = 1 if side == "bull" else -1
    names = BULL_NAMES if side == "bull" else BEAR_NAMES
    name = names[p["kind"]]
    if p["kind"] == "rect":
        if side == "bull":
            name += " (bottom)" if p["from_above"] else " (continuation)"
        else:
            name += " (top)" if p["from_above"] else " (continuation)"
    elif p["kind"] == "hs" and not p["from_above"]:
        name = "H&S continuation"
    return {
        "side": side, "kind": p["kind"], "name": name,
        "boundary": float(R), "confirm_at": float(R * (1 + sign * cfg["confirm"])),
        "target": float(target), "extreme": float(ext), "negation": float(neg),
        "start": int(p["s"]), "days": int(p["days"]), "height": float(p["height"]),
        "tests": int(p["tests"]), "test_idx": [int(x) for x in p["test_idx"]],
        "reversal": bool(p["from_above"]), "found": int(e),
        "dist": float(sign * (R / a["c"][e] - 1)),     # how far the close is from the boundary
    }


def detect_all(a: dict, e: int, side: str, cfg: dict) -> list[dict]:
    """Every pattern on this side, nearest boundary first."""
    v = a[side]
    piv = _piv(a, side, cfg["pivot_k"])
    lpiv = _lpiv(a, side, cfg["pivot_k"])
    out = [_to_prices(a, e, side, p, cfg) for p in _detect(v["h"], v["l"], v["c"], piv, lpiv, e, cfg)]
    return [p for p in out if p is not None]


def detect(a: dict, e: int, side: str, cfg: dict) -> dict | None:
    """The pattern whose boundary price would cross first (used for confirmation)."""
    ps = detect_all(a, e, side, cfg)
    return ps[0] if ps else None


def best(ps: list[dict], cfg: dict) -> dict | None:
    """The most significant pattern within reach: the longest one whose boundary is
    within watch_within of the close; failing that, the nearest."""
    near = [p for p in ps if p["dist"] <= cfg["watch_within"]]
    if near:
        return max(near, key=lambda p: (p["days"], -p["dist"]))
    return ps[0] if ps else None


def confirmed(a: dict, d: int, p: dict) -> bool:
    c = a["c"][d]
    return bool(c >= p["confirm_at"]) if p["side"] == "bull" else bool(c <= p["confirm_at"])


def _beyond(x: float, level: float, side: str) -> bool:
    return x > level if side == "bull" else x < level


def active(a: dict, d: int, side: str, cfg: dict, days: list[int] | None = None) -> dict | None:
    """The pattern this stock is in on day d, judged on bars up to d-1 (so that day d can
    be the confirmation). Patterns found up to carry_days ago still count as long as no
    close since then has confirmed them or gone through the extreme of the pattern."""
    look = days if days is not None else range(d - 1, d - 1 - cfg["carry_days"], -1)
    for f in look:
        if f < 0 or f >= d:
            continue
        p = detect(a, f, side, cfg)
        if p is None:
            continue
        cs = a["c"][f + 1:d]
        if p["side"] == "bull":
            if (cs >= p["confirm_at"]).any() or (cs < p["extreme"]).any():
                return None
        else:
            if (cs <= p["confirm_at"]).any() or (cs > p["extreme"]).any():
                return None
        return p
    return None


def breakout_day(a: dict, d: int, p: dict) -> dict:
    """Details of a breakout confirmed on day d: first close beyond the boundary and the
    last full day before it."""
    c, h, l = a["c"], a["h"], a["l"]
    side = p["side"]
    b = d
    while b - 1 > p["found"] and _beyond(c[b - 1], p["boundary"], side):
        b -= 1
    lfd = b - 1
    lfd_level = float(l[lfd]) if side == "bull" else float(h[lfd])
    v = a["v"]
    av = np.nanmean(v[max(0, d - 50):d])
    return {"day": int(d), "first_close": int(b), "lfd": int(lfd), "lfd_level": lfd_level,
            "close": float(c[d]), "vol_mult": float(v[d] / av) if av and av > 0 else float("nan")}


def follow(a: dict, p: dict, bo: dict, cfg: dict, end: int | None = None) -> dict:
    """Track a confirmed breakout to its target, its negation level, or a year.
    Status: open / target / negated / expired, plus the breakout type."""
    h, l, c = a["h"], a["l"], a["c"]
    side = p["side"]
    sign = 1 if side == "bull" else -1
    R, T, N, LFD = p["boundary"], p["target"], p["negation"], bo["lfd_level"]
    area = R + cfg["target_area"] * (T - R)
    last = (len(c) - 1) if end is None else end
    d0 = bo["day"]
    retest = below_lfd = False
    in_area = None
    best = worst = 0.0
    status, when = "open", None
    for i in range(d0 + 1, last + 1):
        if not np.isfinite(c[i]):
            continue
        hi, lo = (h[i], l[i]) if side == "bull" else (l[i], h[i])
        best = max(best, sign * (hi / bo["close"] - 1))
        worst = min(worst, sign * (lo / bo["close"] - 1))
        if in_area is None:
            if sign * (lo - R * (1 + sign * 0.01)) <= 0:
                retest = True
            if sign * (c[i] - LFD) < 0:
                below_lfd = True
        if sign * (c[i] - N) < 0:
            status, when = "negated", i
            break
        if in_area is None and sign * (hi - area) >= 0:
            in_area = i
        if sign * (hi - T) >= 0:
            status, when = "target", i
            break
        if i - d0 >= cfg["max_track_days"]:
            status, when = "expired", i
            break
    btype = None
    if in_area is not None or status == "target":
        btype = 3 if below_lfd else 2 if retest else 1
    exit_px = (T if status == "target" else c[when] if when is not None else c[last])
    return {"status": status, "resolved": None if when is None else int(when),
            "days": int((when if when is not None else last) - d0), "type": btype,
            "in_area": None if in_area is None else int(in_area), "retest": retest,
            "below_lfd": below_lfd, "best": float(best), "worst": float(worst),
            "ret": float(sign * (exit_px / bo["close"] - 1))}
