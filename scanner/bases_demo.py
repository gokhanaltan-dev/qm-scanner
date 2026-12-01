"""Invented weekly bars for the base scanner: a preview page and the tests run offline.
Tickers contain digits on purpose: none of them is a real stock."""
from __future__ import annotations

import numpy as np
import pandas as pd

N = 320  # weeks


def _bars(close: np.ndarray, rng: float, vol: np.ndarray, rs: np.random.Generator):
    n = len(close)
    o = np.empty(n)
    o[0] = close[0]
    o[1:] = close[:-1] * (1 + rs.normal(0, 0.01, n - 1))
    hi = np.maximum(o, close) * (1 + rs.uniform(0.2, 0.6, n) * rng)
    lo = np.minimum(o, close) * (1 - rs.uniform(0.2, 0.6, n) * rng)
    return o, hi, lo, close, vol


def _seg(a: float, b: float, n: int, rs, noise: float) -> np.ndarray:
    x = np.exp(np.linspace(np.log(a), np.log(b), n + 1)[1:])
    return x * np.exp(rs.normal(0, noise, n))


def reversal(rs, *, base=90, low=4.0, ceiling=8.0, end_at=0.93, breakout=False, n=N):
    """Run-up, 80% crash, long base between `low` and `ceiling` with three tests of the
    low and one rally to the ceiling, then a climb to `end_at` x ceiling."""
    pre = n - 40 - base
    up = _seg(6, 20, pre, rs, 0.03)
    crash = _seg(20, low * 1.05, 40, rs, 0.04)
    k = base // 6
    parts = [_seg(low * 1.05, low * 1.6, k, rs, 0.03), _seg(low * 1.6, low * 1.02, k, rs, 0.03),
             _seg(low * 1.02, ceiling * 0.97, k, rs, 0.03), _seg(ceiling * 0.97, low * 1.08, k, rs, 0.03),
             _seg(low * 1.08, low * 1.25, k, rs, 0.03)]
    used = 5 * k
    parts.append(_seg(low * 1.25, ceiling * end_at, base - used, rs, 0.015))
    c = np.concatenate([up, crash] + parts)
    c[pre + 40 + k] = low * 1.0                     # first test sets the base low
    vol = np.concatenate([rs.uniform(0.8, 1.2, pre + 40 + used), rs.uniform(1.2, 1.8, base - used)]) * 4e6
    up_weeks = np.r_[False, np.diff(c) > 0]
    vol = np.where(up_weeks & (np.arange(n) > pre + 40), vol * 1.4, vol)
    if breakout:
        c[-1] = ceiling * 1.08
        vol[-1] = 20e6
    return _bars(c, 0.07, vol, rs)


def downtrend(rs, n=N):
    c = _seg(50, 8, n, rs, 0.03)
    return _bars(c, 0.07, rs.uniform(0.8, 1.2, n) * 4e6, rs)


def cup(rs, n=N, end_at=0.95):
    """Uptrend to a lip, a 35% pullback over a year, back to just under the lip."""
    pre = n - 70
    a = _seg(10, 30, pre, rs, 0.02)
    b = _seg(30, 19.5, 30, rs, 0.02)
    c_ = _seg(19.5, 30 * end_at, 40, rs, 0.015)
    c = np.concatenate([a, b, c_])
    vol = rs.uniform(0.8, 1.3, n) * 3e6
    return _bars(c, 0.05, vol, rs)


def make(seed: int = 7) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rs = np.random.default_rng(seed)
    idx = pd.date_range(end="2026-11-23", periods=N, freq="W-MON")
    series = {
        "SPY": _bars(_seg(300, 600, N, rs, 0.01), 0.02, np.full(N, 3e8), rs),
        "RVR1": reversal(rs),
        "RVR2": reversal(rs, end_at=0.75, base=110),
        "BRK3": reversal(rs, breakout=True, base=80),
        "CUP4": cup(rs),
        "DWN5": downtrend(rs),
    }
    bars = {f: pd.DataFrame({t: s[i] for t, s in series.items()}, index=idx)
            for i, f in enumerate(("Open", "High", "Low", "Close", "Volume"))}
    meta = pd.DataFrame([
        {"symbol": "RVR1", "name": "Rover One Inc.", "sector": "Industrials", "industry": "Aerospace"},
        {"symbol": "RVR2", "name": "Rover Two Corp.", "sector": "Technology", "industry": "Software"},
        {"symbol": "BRK3", "name": "Breaker Three plc", "sector": "Health Care", "industry": "Biotech"},
        {"symbol": "CUP4", "name": "Cupola Four Ltd.", "sector": "Financials", "industry": "Fintech"},
        {"symbol": "DWN5", "name": "Downward Five Co.", "sector": "Energy", "industry": "Oil"},
    ])
    return bars, meta
