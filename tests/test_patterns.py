"""Chart patterns on invented price paths with known answers."""
import numpy as np

from scanner import patterns as P


def _bars(path):
    """Daily bars from a close path: highs/lows 0.6% around a close that moves smoothly."""
    c = np.asarray(path, dtype=float)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * 1.006
    l = np.minimum(o, c) * 0.994
    v = np.full(len(c), 1e6)
    return P.prepare(o, h, l, c, v)


def _seg(a, b, n):
    return list(np.linspace(a, b, n, endpoint=False))


def rectangle(top=100.0, bot=80.0):
    # run-up, then three swings between bot and top, ending just under the top
    p = _seg(60, top, 60)
    for _ in range(3):
        p += _seg(top, bot, 25) + _seg(bot, top, 25)
    p += _seg(top, bot + 8, 12) + _seg(bot + 8, top * 0.985, 12)
    return p


def test_rectangle_found_with_tech_charts_levels():
    a = _bars(rectangle())
    e = len(a["c"]) - 1
    p = P.detect(a, e, "bull", P.DEFAULTS)
    assert p is not None
    assert p["kind"] in ("rect", "asc")
    assert abs(p["boundary"] / 100.6 - 1) < 0.02            # the highs, with the 0.6% wick
    assert abs(p["confirm_at"] / p["boundary"] - 1.03) < 1e-9
    assert abs((p["target"] - p["boundary"]) - (p["boundary"] - p["extreme"])) < 1e-6
    assert p["negation"] < a["c"][e]


def test_breakout_confirms_only_on_a_3pct_close():
    path = rectangle()
    a = _bars(path + [101.5, 102.0])            # above the boundary but under the 3% line
    d = len(a["c"]) - 1
    p = P.active(a, d, "bull", P.DEFAULTS)
    assert p is not None and not P.confirmed(a, d, p)
    a = _bars(path + [101.5, 104.5])            # 3%+ through: confirmed
    d = len(a["c"]) - 1
    p = P.active(a, d, "bull", P.DEFAULTS)
    assert p is not None and P.confirmed(a, d, p)
    bo = P.breakout_day(a, d, p)
    assert bo["lfd"] < bo["first_close"] <= d


def test_breakdown_mirror():
    # the same rectangle upside down (as a share of price) is a breakdown pattern
    top = np.array(rectangle())
    inv = 8000 / top
    a = _bars(inv)
    e = len(a["c"]) - 1
    p = P.detect(a, e, "bear", P.DEFAULTS)
    assert p is not None
    assert p["target"] < p["boundary"] < a["c"][e]
    assert p["negation"] > a["c"][e]


def test_follow_target_and_type1():
    path = rectangle() + [104.5]
    a0 = _bars(path)
    d = len(a0["c"]) - 1
    p = P.active(a0, d, "bull", P.DEFAULTS)
    a = _bars(path + list(np.linspace(105, 130, 20)))
    bo = P.breakout_day(a, d, p)
    fw = P.follow(a, p, bo, P.DEFAULTS)
    assert fw["status"] == "target" and fw["type"] == 1


def test_follow_negation():
    path = rectangle() + [104.5]
    a0 = _bars(path)
    d = len(a0["c"]) - 1
    p = P.active(a0, d, "bull", P.DEFAULTS)
    a = _bars(path + list(np.linspace(104, 70, 20)))
    bo = P.breakout_day(a, d, p)
    fw = P.follow(a, p, bo, P.DEFAULTS)
    assert fw["status"] == "negated"


def test_no_pattern_in_a_straight_trend():
    a = _bars(np.linspace(20, 80, 400))
    assert P.detect(a, 399, "bull", P.DEFAULTS) is None


def test_no_look_ahead():
    """A pattern judged at day e is the same whether or not later bars exist."""
    rng = np.random.default_rng(3)
    path = 50 * np.exp(np.cumsum(rng.normal(0, 0.018, 900)))
    full = _bars(path)
    for e in range(300, 860, 37):
        cut = _bars(path[:e + 1])
        for side in ("bull", "bear"):
            a, b = P.detect_all(full, e, side, P.DEFAULTS), P.detect_all(cut, e, side, P.DEFAULTS)
            assert [(x["boundary"], x["negation"], x["kind"]) for x in a] == \
                   [(x["boundary"], x["negation"], x["kind"]) for x in b], (e, side)


def test_market_state_labels():
    from scanner.markets import state
    assert state(110, 105, 100, 0.01) == "Uptrend"
    assert state(90, 95, 100, -0.01) == "Downtrend"
    assert state(101, 99, 100, -0.01) == "Above 200-day"
    assert state(99, 101, 100, 0.01) == "Below 200-day"
