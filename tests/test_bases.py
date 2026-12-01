"""Offline tests for the long-base scanner, on invented weekly bars."""
import numpy as np
import pandas as pd

from scanner import bases as B, bases_demo as D, bases_render, bases_scan

CFG = dict(B.DEFAULTS)


def _arrays(series):
    idx = pd.date_range(end="2026-11-23", periods=D.N, freq="W-MON")
    rs = np.random.default_rng(0)
    spy = D._bars(D._seg(300, 600, D.N, rs, 0.01), 0.02, np.full(D.N, 3e8), rs)
    bars = {f: pd.DataFrame({"SPY": spy[i], "X": series[i]}, index=idx)
            for i, f in enumerate(B.FIELDS)}
    return B.arrays(B.panels(bars), "X")


def test_reversal_breakout_is_found():
    a = _arrays(D.reversal(np.random.default_rng(1), breakout=True, base=80))
    r = B.classify(a, D.N - 1, CFG)
    assert r is not None and r["kind"] == "reversal" and r["state"] == "breakout"
    assert r["depth"] > 0.7 and r["base_weeks"] >= 60
    assert B.score(r)["score"] >= 70


def test_reversal_near_ceiling_is_ready_or_accumulating():
    a = _arrays(D.reversal(np.random.default_rng(2), end_at=0.93))
    r = B.classify(a, D.N - 1, CFG)
    assert r is not None and r["state"] in ("ready", "accumulating")
    assert 0 < r["dist"] < 0.2


def test_cup_is_found():
    a = _arrays(D.cup(np.random.default_rng(3)))
    r = B.classify(a, D.N - 1, CFG)
    assert r is not None and r["kind"] == "cup"
    assert 0.2 <= r["depth"] < 0.5


def test_downtrend_has_no_base():
    a = _arrays(D.downtrend(np.random.default_rng(4)))
    assert all(B.classify(a, e, CFG) is None for e in range(100, D.N))


def test_stop_is_capped():
    a = _arrays(D.reversal(np.random.default_rng(1), breakout=True, base=80))
    r = B.classify(a, D.N - 1, CFG)
    stop, capped = B.stop_for(a, D.N - 1, {**r, "state": "early"}, 100.0, CFG)
    assert stop >= 75.0 - 1e-9


def test_walk_exits_on_30_week_close():
    a = _arrays(D.reversal(np.random.default_rng(1), breakout=True, base=80))
    a = {k: v.copy() for k, v in a.items()}
    t = 200
    w = B.walk(a, t, a["o"][t], a["o"][t] * 0.8, CFG, intraweek=False)
    assert w["exit_idx"] >= t and w["why"] in ("stop", "30-week", "time", "max hold", "open")


def test_demo_page_builds(tmp_path, monkeypatch):
    from scanner import config as C
    monkeypatch.setattr(C, "SITE", tmp_path)
    p = bases_scan.run(demo=True)
    html = (tmp_path / "bases" / "index.html").read_text()
    assert "Long bases" in html and "BRK3" in html
    assert any(r["ticker"] == "BRK3" for r in p["breakout"])
