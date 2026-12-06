"""The markets page (/markets/): the big picture before the stock lists, in the spirit of
the first part of a Tech Charts weekly report."""
from __future__ import annotations

import math
from datetime import date

from jinja2 import Environment
from markupsafe import Markup

from . import render as R
from .patterns_render import _style, pattern_chart


def candles(ch: dict, w: int = 340, h: int = 150) -> Markup:
    """A small weekly chart: candles, the 200-day EMA (sampled weekly), and under it an RSI
    strip with recent divergences drawn on both."""
    nan = float("nan")
    o, hi, lo, c = ([nan if x is None else x for x in ch[k]] for k in ("open", "high", "low", "close"))
    ema = [nan if x is None else x for x in ch["ema200"]]
    n = len(c)
    ok = [i for i in range(n) if not any(math.isnan(x) for x in (o[i], hi[i], lo[i], c[i]))]
    if not ok:
        return Markup("")
    vals = [hi[i] for i in ok] + [lo[i] for i in ok] + [x for x in ema if not math.isnan(x)]
    pmax, pmin = max(vals), min(vals)
    span = (pmax - pmin) or 1
    pmax, pmin = pmax + span * 0.04, pmin - span * 0.04
    step = w / n
    bw = max(step * 0.6, 0.8)

    def y(p):
        return round((pmax - p) / (pmax - pmin) * h, 1)

    def x(i):
        return round(i * step + step / 2, 1)

    up, down = [], []
    for i in ok:
        cx, x0 = x(i), round(x(i) - bw / 2, 1)
        top, bot = y(max(o[i], c[i])), y(min(o[i], c[i]))
        seg = (f"M{cx} {y(hi[i])}V{y(lo[i])}M{x0} {top}h{round(bw, 1)}"
               f"v{round(max(bot - top, 0.6), 1)}h{-round(bw, 1)}z")
        (up if c[i] >= o[i] else down).append(seg)
    pts = [f"{x(i)},{y(p)}" for i, p in enumerate(ema) if not math.isnan(p)]
    line = f'<polyline class="ema" points="{" ".join(pts)}"/>' if len(pts) > 1 else ""
    extra, total = "", h
    rv = ch.get("rsi")
    if rv:
        rt, rh = h + 4, 40
        total = rt + rh

        def ry(v):
            return round(rt + (100 - v) / 100 * rh, 1)

        rp = [f"{x(i)},{ry(v)}" for i, v in enumerate(rv) if v is not None and i < n]
        extra += (f'<rect class="rpane" x="0" y="{rt}" width="{w}" height="{rh}"/>'
                  f'<line class="r3070" x1="0" x2="{w}" y1="{ry(30)}" y2="{ry(30)}"/>'
                  f'<line class="r3070" x1="0" x2="{w}" y1="{ry(70)}" y2="{ry(70)}"/>')
        if len(rp) > 1:
            extra += f'<polyline class="rsi" points="{" ".join(rp)}"/>'
        for d in ch.get("divs", []):
            if not (0 <= d["i1"] < n and 0 <= d["i2"] < n):
                continue
            cls = f'dv {"dvu" if d["side"] == "bull" else "dvd"}{" dvh" if d["kind"] == "hidden" else ""}'
            extra += (f'<line class="{cls}" x1="{x(d["i1"])}" x2="{x(d["i2"])}" y1="{y(d["p1"])}" y2="{y(d["p2"])}"/>'
                      f'<line class="{cls}" x1="{x(d["i1"])}" x2="{x(d["i2"])}" y1="{ry(d["r1"])}" y2="{ry(d["r2"])}"/>')
    return Markup(f'<svg viewBox="0 0 {w} {total}" style="aspect-ratio:{w}/{total}" preserveAspectRatio="none" role="img">{line}'
                  f'<path class="cup" d="{"".join(up)}"/><path class="cdown" d="{"".join(down)}"/>{extra}</svg>')


def breadth_chart(hist: dict, w: int = 640, h: int = 170) -> Markup:
    a200, a50 = hist["a200"], hist["a50"]
    n = len(a200)
    if n < 2:
        return Markup("")

    def y(v):
        return round((1 - v) * h, 1)

    def x(i):
        return round(i / (n - 1) * (w - 40), 1)

    def poly(vals, cls):
        return f'<polyline class="{cls}" points="{" ".join(f"{x(i)},{y(v)}" for i, v in enumerate(vals))}"/>'

    grid = "".join(f'<line class="grid" x1="0" x2="{w - 40}" y1="{y(v)}" y2="{y(v)}"/>'
                   f'<text class="lbl" x="{w - 2}" y="{y(v) + 4}" text-anchor="end">{int(v * 100)}%</text>'
                   for v in (0.2, 0.5, 0.8))
    years = []
    last = None
    for i, d in enumerate(hist["dates"]):
        if d[:4] != last and i > 0:
            years.append(f'<text class="lbl" x="{x(i)}" y="{h - 4}">{d[:4]}</text>')
        last = d[:4]
    return Markup(f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" aria-label="breadth">'
                  f'{grid}{"".join(years)}{poly(a50, "b50")}{poly(a200, "b200")}</svg>')


EXTRA = """
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:10px 12px}
.tile h3{margin:0;font:600 1.05rem Barlow,sans-serif;display:flex;justify-content:space-between;gap:8px}
.tile h3 small{color:var(--muted);font-weight:500}
.tile .st{font:500 .78rem Barlow,sans-serif;padding:1px 6px;border-radius:3px;border:1.5px solid var(--muted);color:var(--muted);white-space:nowrap}
.st.Uptrend{border-color:var(--up);color:var(--up)} .st.Downtrend{border-color:var(--down);color:var(--down)}
.st.Above{color:var(--up)} .st.Below{color:var(--down)}
.tile .nums{display:flex;gap:10px;flex-wrap:wrap;font-size:.82rem;color:var(--muted);margin:4px 0}
.tile .nums b{color:var(--ink);font-weight:600}
.tile .chart svg{width:100%}
.tile .pat{font-size:.82rem;margin:4px 0 0}
.bchart svg{width:100%;aspect-ratio:64/17}
.bchart .b200{fill:none;stroke:var(--ma10);stroke-width:2;vector-effect:non-scaling-stroke}
.bchart .b50{fill:none;stroke:var(--ma20);stroke-width:1.4;stroke-dasharray:3 3;vector-effect:non-scaling-stroke}
.bchart .grid{stroke:var(--rule);stroke-width:1;vector-effect:non-scaling-stroke}
.bchart text.lbl{font:500 11px Barlow,sans-serif;fill:var(--muted)}
.rank{width:100%} .rank td,.rank th{white-space:nowrap}
"""

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Markets {{ asof_short }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap" rel="stylesheet">
{{ style }}
</head>
<body>
<div class="light {{ 'green' if summ.score > 0 else 'red' if summ.score < 0 else 'amber' }}"><div class="wrap">
  <p class="nav"><a href="../">Daily breakout sheet</a> · <a href="../bases/">Long bases</a> · <a href="../patterns/">Chart patterns</a> · Markets · <a href="../track/">Track record</a></p>
  <p class="when">The big picture after the close on {{ asof_nice }}</p>
  <h1 class="verdict">{{ summ.verdict }}</h1>
  <p class="do">{{ lead }}</p>
  <ul>{% for b in bullets %}<li>{{ b }}</li>{% endfor %}</ul>
</div></div>

<div class="wrap">

{% if events %}
<section>
  <h2>Patterns on the big picture</h2>
  <p class="lede">Indexes, sectors, industries and assets that confirmed a classical pattern in the last five sessions, or are within 3% of the confirmation level (patterns further away are noted under each chart below). Same rules as the stock page: a daily close 3% through the boundary confirms it.</p>
  {% for r in events %}
  <article class="panel setup {{ 'bear' if r.pattern.side == 'bear' }}">
    <header><div>
      <h3 class="ticker">{{ r.name }}<span class="tag {{ 'with' if r.pattern.side == 'bull' else 'against' }}">{{ ('confirmed ' ~ short(r.pattern.confirmed)) if r.pattern.confirmed else ('breakout watch' if r.pattern.side == 'bull' else 'breakdown watch') }}</span></h3>
      <p class="co">{{ r.ticker }} · {{ groups[r.group] }} · {{ r.state }}</p>
    </div><div class="rating"><span class="score">{{ (r.pattern.days / 21)|round|int }}m</span><span class="grade">{{ r.pattern.tests }} tests</span></div></header>
    <p class="text">{{ ptext(r) }}</p>
    <div class="chart">{{ pchart(r) }}</div>
  </article>
  {% endfor %}
</section>
{% endif %}

<section>
  <h2>US indexes</h2>
  <p class="lede">Weekly candles over about two and a half years; the dotted line is the 200-day EMA, the strip below is the 14-day RSI with any divergence of the last six months drawn in (green bullish, red bearish, dashed hidden). Read them as context: tested on 81,766 divergences in US stocks since 2013 they had no edge on their own. The equal-weight S&amp;P and the small caps show whether the average stock is joining in.</p>
  <div class="tiles">{% for r in by.us %}{{ tile(r) }}{% endfor %}</div>
</section>

{% if breadth %}
<section>
  <h2>Breadth</h2>
  <p class="lede">Share of the {{ "{:,}".format(breadth.stocks) }} US stocks the scanners follow that close above their 200-day EMA (solid) and 50-day EMA (dashed), weekly. Rallies with breadth above about 50% and rising tend to carry; index highs on falling breadth are narrow.</p>
  <div class="panel bchart">{{ bchart }}</div>
</section>
{% endif %}

<section>
  <h2>US sectors</h2>
  <p class="lede">Ranked by relative strength against the S&amp;P 500 over six months: leaders first.</p>
  <div class="tiles">{% for r in by.sector %}{{ tile(r) }}{% endfor %}</div>
</section>

<section>
  <h2>US industries</h2>
  <p class="lede">Industry ETFs ranked by six-month relative strength. Breakouts in the stock lists from the top of this table have the group behind them.</p>
  <div class="panel scroll">
    <table class="rank">
      <thead><tr><th>Industry</th><th>Trend</th><th>vs S&amp;P 6m</th><th>3m</th><th>1m</th><th>From high</th></tr></thead>
      <tbody>{% for r in by.industry %}
        <tr><th><a href="{{ tv(r.ticker) }}">{{ r.ticker }}</a> {{ r.name }}{% if r.pattern %} ◆{% endif %}</th><td class="{{ tcls(r) }}">{{ r.state }}</td>
        <td class="{{ 'pos' if (r.rs6 or 0) > 0 else 'neg' }}">{{ p(r.rs6) }}</td><td>{{ p(r.m3) }}</td><td>{{ p(r.m1) }}</td><td>{{ p(r.off_high) }}</td></tr>
      {% endfor %}</tbody>
    </table>
    <p class="dim">◆ has a classical pattern within 10% of its boundary.</p>
  </div>
  <div class="tiles">{% for r in by.industry[:8] %}{{ tile(r) }}{% endfor %}</div>
  <details class="panel"><summary>Charts for the other {{ by.industry|length - 8 }} industries</summary>
    <div class="tiles">{% for r in by.industry[8:] %}{{ tile(r) }}{% endfor %}</div>
  </details>
</section>

<section>
  <h2>World markets</h2>
  <p class="lede">Main indexes in their own currencies (ACWI and EEM in dollars), ranked by six-month return.</p>
  <div class="tiles">{% for r in by.world %}{{ tile(r) }}{% endfor %}</div>
</section>

<section>
  <h2>Rates, dollar, commodities, crypto</h2>
  <p class="lede">The backdrop: a rising dollar and yields usually weigh on equities abroad and on small caps; copper and oil track the cycle; gold and bitcoin track liquidity and fear.</p>
  <div class="tiles">{% for r in by.cross %}{{ tile(r) }}{% endfor %}</div>
</section>

<footer>
  Data from Yahoo Finance, daily bars, each market on its own calendar. Built {{ generated }}. A screening tool, not advice.
</footer>
</div>
</body>
</html>
"""

TILE = r"""
<div class="tile">
  <h3><span><a href="{{ tv(r.ticker) }}">{{ r.name }}</a> <small>{{ r.ticker }}</small></span><span class="st {{ r.state.split(' ')[0] }}">{{ r.state }}</span></h3>
  <div class="nums"><span>1m <b>{{ p(r.m1) }}</b></span><span>3m <b>{{ p(r.m3) }}</b></span><span>6m <b>{{ p(r.m6) }}</b></span>{% if r.rs6 is not none %}<span>vs {{ bench(r) }} <b>{{ p(r.rs6) }}</b></span>{% endif %}<span>from high <b>{{ p(r.off_high) }}</b></span>{% if r.rsi is not none %}<span>RSI <b>{{ "%.0f"|format(r.rsi) }}</b></span>{% endif %}</div>
  <div class="chart">{{ chart(r) }}</div>
  {% for d in r.divs or [] %}<p class="pat {{ 'pos' if d.side == 'bull' else 'neg' }}">{{ d.name }}, {{ short(d.d1) }} to {{ short(d.d2) }} (RSI {{ "%.0f"|format(d.r1) }} to {{ "%.0f"|format(d.r2) }}).</p>{% endfor %}
  {% if r.pattern %}<p class="pat"><b>{{ r.pattern.name }}</b>, {{ (r.pattern.days / 21)|round|int }} months: {% if r.pattern.confirmed %}confirmed {{ short(r.pattern.confirmed) }}{% else %}{{ 'above' if r.pattern.side == 'bull' else 'below' }} {{ price(r.pattern.confirm_at) }} confirms ({{ p(r.pattern.dist) }} away){% endif %}, target {{ price(r.pattern.target) }}.</p>{% endif %}
</div>
"""


def _pct(x, nd=1):
    if x is None:
        return "–"
    return R.pct(x, nd)


def page(m: dict) -> str:
    env = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    tv = lambda t: f"https://www.tradingview.com/chart/?symbol={t}"   # noqa: E731
    env.globals.update(p=_pct, price=R.price, short=R.short_date, tv=tv)
    tile_t = env.from_string(TILE)
    rows = m["rows"]
    by: dict[str, list] = {g: [] for g in ("us", "sector", "industry", "world", "cross")}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    key_rs = lambda r: -(r["rs6"] if r["rs6"] is not None else -9)   # noqa: E731
    by["sector"].sort(key=key_rs)
    by["industry"].sort(key=key_rs)
    by["world"].sort(key=lambda r: -(r["m6"] if r["m6"] is not None else -9))

    def week_start(r) -> int:
        ds = r["_chart"].get("dates") or []
        sd = r["pattern"]["start_date"]
        for i, d in enumerate(ds):
            if d >= sd:
                return max(0, i - 1)
        return 0

    def pchart(r) -> Markup:
        pt = r["pattern"]
        ch = r.get("_pchart") or {**r["_chart"], "start": week_start(r)}
        s = {**pt, "ticker": r["ticker"], "months": max(1, round(pt["days"] / 21)),
             "lfd": pt.get("lfd") if pt.get("confirmed") else None}
        return pattern_chart(ch, s)

    def chart(r) -> Markup:
        return candles(r["_chart"])

    def bench(r):
        return "world" if r["group"] == "world" else "S&P"

    def tile(r) -> Markup:
        return Markup(tile_t.render(r=r, chart=chart, bench=bench))

    def ptext(r) -> str:
        pt = r["pattern"]
        months = max(1, round(pt["days"] / 21))
        lvl = "resistance" if pt["side"] == "bull" else "support"
        word = "above" if pt["side"] == "bull" else "below"
        move = "breakout" if pt["side"] == "bull" else "breakdown"
        t = (f"{r['name']} formed a {months} month-long {pt['name'].lower()} with the horizontal boundary "
             f"acting as {lvl} at {R.price(pt['boundary'])}. ")
        if pt.get("confirmed"):
            t += (f"The daily close {word} {R.price(pt['confirm_at'])} on {R.short_date(pt['confirmed'])} "
                  f"confirmed the {move} with the price target of {R.price(pt['target'])}.")
        else:
            t += (f"A daily close {word} {R.price(pt['confirm_at'])} would confirm the {move} with the "
                  f"price target of {R.price(pt['target'])}.")
        return t.replace("h&s", "H&S") + f" Negation level {R.price(pt['negation'])}."

    def tcls(r):
        return "pos" if r["state"] in ("Uptrend", "Above 200-day") else "neg"

    # the highlight: confirmations this week and patterns within 3% of the trigger;
    # other patterns are mentioned under their tiles
    events = [r for r in rows if r["pattern"] and (r["pattern"].get("confirmed") or r["pattern"]["dist"] <= 0.03)]
    events.sort(key=lambda r: (not r["pattern"].get("confirmed"), ["us", "world", "sector", "cross", "industry"].index(r["group"]),
                               r["pattern"]["dist"]))
    summ, breadth = m["summary"], m.get("breadth")
    g = summ["groups"]
    spy = next((r for r in rows if r["ticker"] == "SPY"), None)

    def frac(k):
        return f"{g[k]['above200']} of {g[k]['n']}" if k in g else "–"

    lead = (f"S&P 500 {R.pct(spy['vs200'], 1)} vs its 200-day EMA ({spy['state'].lower()})." if spy else "")
    if breadth:
        lead += f" {breadth['above200'] * 100:.0f}% of US stocks above their own 200-day."
    lead += {"Risk on": " Trend and participation agree: a market for breakouts.",
             "Leaning up": " More is going right than wrong; stick to the strongest groups.",
             "Mixed": " Evidence split: be selective and keep size down.",
             "Leaning down": " More is going wrong than right: fewer, smaller positions.",
             "Risk off": " Trend and participation both down: protect capital."}[summ["verdict"]]
    bullets = [f"Above their 200-day EMA: {frac('us')} US indexes, {frac('sector')} sectors, "
               f"{frac('industry')} industries, {frac('world')} world markets."]
    if by["sector"]:
        top = ", ".join(r["name"] for r in by["sector"][:3])
        bot = ", ".join(r["name"] for r in by["sector"][-3:])
        bullets.append(f"Leading sectors over six months: {top}. Lagging: {bot}.")
    if by["industry"]:
        bullets.append("Strongest industries: " + ", ".join(f"{r['name']} ({R.pct(r['rs6'], 0)})" for r in by["industry"][:4]) + ".")
    if breadth:
        bullets.append(f"{breadth['highs']} US stocks at 52-week highs, {breadth['lows']} at lows.")
    dv = [r for r in rows if r.get("divs") and r["group"] in ("us", "sector", "world", "cross")]
    if dv:
        bullets.append("RSI divergences in the last month: " + "; ".join(
            f"{r['name']} ({'bullish' if r['divs'][-1]['side'] == 'bull' else 'bearish'}, {r['divs'][-1]['kind']})" for r in dv[:10]) + ".")
    conf = [r for r in events if r["pattern"].get("confirmed")]
    if conf:
        bullets.append("Confirmed this week: " + "; ".join(
            f"{r['name']} {'breakout' if r['pattern']['side'] == 'bull' else 'breakdown'}" for r in conf) + ".")
    return env.from_string(TEMPLATE).render(
        summ=summ, by=by, events=events, breadth=breadth, groups=__import__("scanner.markets", fromlist=["GROUPS"]).GROUPS,
        bchart=breadth_chart(breadth["history"]) if breadth else "", lead=lead, bullets=bullets,
        tile=tile, pchart=pchart, ptext=ptext, tcls=tcls,
        style=Markup(str(_style()).replace("</style>", EXTRA + "</style>")),
        asof_nice=R.nice_date(m["asof"]), asof_short=R.short_date(m["asof"]), generated=m["generated"])
