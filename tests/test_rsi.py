"""RSI and divergences on invented paths."""
import numpy as np

from scanner import rsi as X


def test_rsi_bounds():
    assert np.nanmax(X.rsi(np.arange(1, 60.0))) == 100
    r = X.rsi(np.arange(60.0, 1, -1))
    assert np.nanmin(r) < 1
    rng = np.random.default_rng(0)
    r = X.rsi(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))))
    assert np.nanmin(r) >= 0 and np.nanmax(r) <= 100


def _bars(c):
    c = np.asarray(c, dtype=float)
    return c * 1.004, c * 0.996, c


def test_regular_bullish():
    # long slide (RSI deep), bounce, then a slow drift to a slightly lower low: RSI higher
    p = list(np.linspace(100, 60, 40)) + list(np.linspace(60, 70, 12)) + \
        list(np.linspace(70, 58, 30)) + list(np.linspace(58, 66, 15))
    h, l, c = _bars(p)
    ds = [d for d in X.divergences(h, l, c, ema200=np.full(len(c), np.nan)) if d["side"] == "bull"]
    assert any(d["kind"] == "regular" and d["p2"] < d["p1"] and d["r2"] > d["r1"] for d in ds)


def test_regular_bearish():
    p = list(np.linspace(60, 100, 40)) + list(np.linspace(100, 90, 12)) + \
        list(np.linspace(90, 102, 30)) + list(np.linspace(102, 94, 15))
    h, l, c = _bars(p)
    ds = [d for d in X.divergences(h, l, c, ema200=np.full(len(c), np.nan)) if d["side"] == "bear"]
    assert any(d["kind"] == "regular" and d["p2"] > d["p1"] and d["r2"] < d["r1"] for d in ds)


def test_no_look_ahead():
    rng = np.random.default_rng(5)
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 700)))
    h, l = c * 1.01, c * 0.99
    full = X.divergences(h, l, c)
    for e in range(250, 690, 41):
        cut = X.divergences(h[:e + 1], l[:e + 1], c[:e + 1])
        a = [(d["i1"], d["i2"], d["kind"], d["side"]) for d in full if d["confirm"] <= e]
        b = [(d["i1"], d["i2"], d["kind"], d["side"]) for d in cut]
        assert a == b, e


def test_markets_unfinished_bar():
    import pandas as pd
    from scanner.markets import unfinished
    now = pd.Timestamp("2026-12-08 03:00", tz="UTC")
    today, yday = pd.Timestamp("2026-12-08"), pd.Timestamp("2026-12-07")
    assert unfinished("^N225", today, now)          # Tokyo still trading
    assert not unfinished("^N225", yday, now)
    assert unfinished("SPY", today, now)
    assert not unfinished("^N225", today, pd.Timestamp("2026-12-08 07:00", tz="UTC"))
    assert unfinished("BTC-USD", today, pd.Timestamp("2026-12-08 23:00", tz="UTC"))
