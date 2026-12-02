"""Track record: picks, repeats, horizons, trigger and stop, splits."""
import numpy as np
import pandas as pd
import pytest

from scanner import track, track_render

IDX = pd.bdate_range("2026-10-01", periods=40)


def panel(series: dict) -> dict:
    c = pd.DataFrame(series, index=IDX[:len(next(iter(series.values())))])
    return {"Close": c, "Open": c, "High": c * 1.01, "Low": c * 0.99, "Volume": c * 0 + 1e6}


def log(rows):
    return pd.DataFrame(rows, columns=["date", "ticker", "setup", "status", "score", "grade",
                                       "regime", "close", "trigger", "stop"])


def d(i):
    return IDX[i].strftime("%Y-%m-%d")


def test_a_stock_on_the_list_for_days_is_one_pick_until_it_has_been_off_for_ten_sessions():
    h = log([(d(i), "AAA", "breakout", "ready", 80, "A", "green", 10, 11, 9) for i in (2, 3, 4, 5)]
            + [(d(12), "AAA", "breakout", "ready", 80, "A", "green", 10, 11, 9)]     # 7 off: same pick
            + [(d(30), "AAA", "breakout", "ready", 80, "A", "green", 10, 11, 9)])    # 18 off: new pick
    pk = track.picks({"daily": h, "bases": pd.DataFrame()}, IDX)
    assert pk["p"].tolist() == [2, 30]
    # the same stock on a different list is its own pick
    h2 = pd.concat([h, log([(d(3), "AAA", "breakout", "building", 60, "C", "green", 10, 11, 9)])])
    assert len(track.picks({"daily": h2, "bases": pd.DataFrame()}, IDX)) == 3


def test_returns_against_the_nasdaq_and_unfinished_horizons():
    a = np.linspace(10, 13.9, 40)              # +0.1 a session
    q = np.full(40, 100.0)
    q[5:] = 101.0                              # QQQ +1% from session 5 on
    bars = panel({"AAA": a, "QQQ": q})
    h = log([(d(2), "AAA", "breakout", "ready", 80, "A", "green", a[2], 99, 1)])
    m = track.measure(track.picks({"daily": h, "bases": pd.DataFrame()}, IDX), bars)
    r = m.iloc[0]
    assert r["r1"] == pytest.approx(a[3] / a[2] - 1)
    assert r["x1"] == pytest.approx(r["r1"])                     # QQQ flat over that day
    assert r["x5"] == pytest.approx(r["r5"] - 0.01)              # QQQ +1% over those five
    assert r["r21"] == pytest.approx(a[23] / a[2] - 1)
    assert pd.isna(r.get("r63"))                                 # not 63 sessions old yet
    assert r["now"] == pytest.approx(a[-1] / a[2] - 1)
    assert r["triggered"] is False or r["triggered"] == False    # trigger 99 never reached  # noqa: E712


def test_trigger_then_stop_and_a_later_split():
    c = np.full(40, 10.0)
    c[4], c[5], c[6] = 10.6, 10.8, 9.0       # through the 10.5 trigger on day 2, then under the 9.5 stop
    c[20:] = c[20:] / 2                      # a 2-for-1 split later: the log was written before it
    adj = c.copy()
    adj[:20] = adj[:20] / 2                  # what Yahoo serves now: history split-adjusted
    bars = panel({"AAA": adj, "QQQ": np.full(40, 100.0)})
    h = log([(d(2), "AAA", "breakout", "ready", 80, "A", "green", 10.0, 10.5, 9.5)])
    r = track.measure(track.picks({"daily": h, "bases": pd.DataFrame()}, IDX), bars).iloc[0]
    assert r["base"] == pytest.approx(5.0)                       # from the adjusted bars
    assert r["triggered"] and r["trig_day"] == 2
    assert r["stopped"] and r["stop_day"] == 4
    assert r["now"] == pytest.approx(0.0)                        # no fake 50% crash
    assert track_render._trig(r.to_dict()) == "day 2, stopped day 4"


def test_summary_page_and_missing_prices(tmp_path, monkeypatch):
    a = np.linspace(10, 12, 40)
    bars = panel({"AAA": a, "QQQ": np.full(40, 100.0)})
    h = log([(d(i), t, "ep", "today", 70, "B", "green", 10, 10.5, 9) for i, t in ((1, "AAA"), (3, "GONE"))])
    b = pd.DataFrame([{"date": d(2), "ticker": "AAA", "state": "ready", "kind": "reversal", "score": 80,
                       "close": a[2], "trigger": 99, "stop": 1, "regime": "up"}])
    (tmp_path / "data").mkdir()
    h.to_csv(tmp_path / "data" / "history.csv", index=False)
    b.to_csv(tmp_path / "data" / "bases_history.csv", index=False)
    monkeypatch.setattr(track.C, "DATA", tmp_path / "data")
    monkeypatch.setattr(track.C, "SITE", tmp_path / "site")
    assert track.tickers(track.load_logs()) == ["AAA", "GONE"]
    rec = track.build(bars, d(39))
    labels = {L["key"]: L for L in rec["lists"]}
    assert set(labels) == {"ep", "bases"}
    assert labels["ep"]["picks"] == 1                            # GONE has no prices: not averaged
    assert labels["ep"]["horizons"]["1"]["ret"]["n"] == 1
    assert any(p["missing"] for p in rec["picks"])
    track.save(rec)
    track.write_page()
    html = (tmp_path / "site" / "track" / "index.html").read_text()
    assert "Track record" in html and "Episodic pivots" in html and "Long bases" in html
    assert "no price data" in html and "too few to judge" in html


def test_long_bases_are_measured_from_when_the_list_was_first_published():
    from datetime import datetime, timezone
    from scanner import bases_scan
    a = np.linspace(10, 13.9, 40)
    bars = panel({"AAA": a, "BBB": a, "QQQ": np.full(40, 100.0)})
    m = next(i for i in range(5, 15) if IDX[i].weekday() == 0)   # a Monday; its Friday is m + 4
    monday = IDX[m]
    rows = [{"date": monday.strftime("%Y-%m-%d"), "ticker": "AAA", "state": "ready", "score": 80,
             "close": a[m + 4], "trigger": 99, "stop": 1, "found": d(m + 6)},           # published 2 sessions late
            {"date": monday.strftime("%Y-%m-%d"), "ticker": "BBB", "state": "ready", "score": 80,
             "close": a[m + 4], "trigger": 99, "stop": 1}]                           # older row, no found date
    pk = track.picks({"daily": pd.DataFrame(), "bases": pd.DataFrame(rows)}, IDX).set_index("ticker")
    assert pk.loc["AAA", "p"] == m + 6 and pk.loc["AAA", "date"] == d(m + 6)
    assert pk.loc["BBB", "p"] == m + 4                                                # the week's Friday
    # the last finished session: after the close it is today, before it the day before, weekends roll back
    utc = timezone.utc
    assert bases_scan.last_session_closed(datetime(2026, 12, 1, 23, 0, tzinfo=utc)) == "2026-12-01"
    assert bases_scan.last_session_closed(datetime(2026, 12, 1, 15, 0, tzinfo=utc)) == "2026-11-30"
    assert bases_scan.last_session_closed(datetime(2026, 11, 29, 12, 0, tzinfo=utc)) == "2026-11-27"
