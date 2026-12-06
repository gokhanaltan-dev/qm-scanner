"""The chart-pattern page: one phone-first HTML file at /patterns/, styled like the
breakout sheet, laid out like a Tech Charts weekly report."""
from __future__ import annotations

import math
import re
from datetime import date

from jinja2 import Environment
from markupsafe import Markup

from . import render as R


def _weekly(ch: dict) -> dict:
    """Fold daily bars into weeks (for patterns longer than about a year)."""
    has_rsi = "rsi" in ch
    keys = ("open", "high", "low", "close", "volume", "ema200") + (("rsi",) if has_rsi else ())
    out = {k: [] for k in keys}
    start = ch["start"]
    wk_start = None
    cur = None
    wmap = []                      # daily index -> weekly index
    for i, d in enumerate(ch["dates"]):
        y, w, _ = date.fromisoformat(d).isocalendar()
        key = (y, w)
        o, h, l, c, v, m = (ch[k][i] for k in ("open", "high", "low", "close", "volume", "ema200"))
        rv = ch["rsi"][i] if has_rsi else None
        if None in (o, h, l, c):
            wmap.append(len(out["open"]))     # the week under way
            continue
        if cur is None or key != cur["key"]:
            if cur:
                for k in out:
                    out[k].append(cur[k])
            cur = {"key": key, "open": o, "high": h, "low": l, "close": c, "volume": v or 0, "ema200": m, "rsi": rv}
            if wk_start is None and i >= start:
                wk_start = len(out["open"])
        else:
            cur["high"] = max(cur["high"], h)
            cur["low"] = min(cur["low"], l)
            cur["close"] = c
            cur["volume"] += v or 0
            cur["ema200"] = m
            cur["rsi"] = rv
        wmap.append(len(out["open"]))
    if cur:
        for k in out:
            out[k].append(cur[k])
    out["start"] = wk_start or 0
    if has_rsi:
        out["divs"] = [{**d, "i1": wmap[d["i1"]], "i2": wmap[d["i2"]]} for d in ch.get("divs", [])
                       if 0 <= d["i1"] < len(wmap) and 0 <= d["i2"] < len(wmap)]
    return out


def pattern_chart(ch: dict, s: dict, w: int = 640, h: int = 280) -> Markup:
    weekly = len(ch["close"]) > 300
    if weekly:
        ch = _weekly(ch)
    nan = float("nan")
    o, hi, lo, c, v = ([nan if x is None else x for x in ch[k]] for k in ("open", "high", "low", "close", "volume"))
    ema = [nan if x is None else x for x in ch["ema200"]]
    n = len(c)
    ok = [i for i in range(n) if not any(math.isnan(x) for x in (o[i], hi[i], lo[i], c[i]))]
    if not ok:
        return Markup("")
    levels = [s["boundary"], s["confirm_at"], s["target"], s["negation"]]
    pmax = max(max(hi[i] for i in ok), *levels)
    pmin = min(min(lo[i] for i in ok), *levels)
    span = (pmax - pmin) or 1
    pmax, pmin = pmax + span * 0.04, pmin - span * 0.03
    ph, vh, vtop = h * 0.80, h * 0.15, h * 0.85
    step = (w - 70) / n                  # room on the right for labels
    bw = max(step * 0.62, 1.0)
    vmax = max((v[i] for i in ok if not math.isnan(v[i])), default=1) or 1

    def y(p):
        return round((pmax - p) / (pmax - pmin) * ph, 1)

    def x(i):
        return round(i * step + step / 2, 1)

    up, down, vup, vdown = [], [], [], []
    for i in ok:
        cx, x0 = x(i), round(x(i) - bw / 2, 1)
        top, bot = y(max(o[i], c[i])), y(min(o[i], c[i]))
        seg = (f"M{cx} {y(hi[i])}V{y(lo[i])}"
               f"M{x0} {top}h{round(bw, 1)}v{round(max(bot - top, 0.8), 1)}h{-round(bw, 1)}z")
        vol = 0 if math.isnan(v[i]) else v[i] / vmax * vh
        vseg = f"M{x0} {round(vtop + vh - vol, 1)}h{round(bw, 1)}v{round(vol, 1)}h{-round(bw, 1)}z"
        (up if c[i] >= o[i] else down).append(seg)
        (vup if c[i] >= o[i] else vdown).append(vseg)
    xs = x(ch["start"]) - step / 2
    xe = w - 70
    area_lo = s["boundary"] + 0.8 * (s["target"] - s["boundary"])
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{s["ticker"]} chart" preserveAspectRatio="none">',
             f'<rect class="span" x="{round(xs, 1)}" y="0" width="{round(xe - xs, 1)}" height="{ph}"/>',
             f'<rect class="tarea" x="{round(xs, 1)}" y="{min(y(area_lo), y(s["target"]))}" width="{round(w - xs, 1)}" '
             f'height="{abs(y(area_lo) - y(s["target"]))}"/>']
    pts = [f"{x(i)},{y(p)}" for i, p in enumerate(ema) if not math.isnan(p) and pmin <= p <= pmax]
    if len(pts) > 1:
        parts.append(f'<polyline class="ema" points="{" ".join(pts)}"/>')
    parts += [f'<path class="vup" d="{"".join(vup)}"/><path class="vdown" d="{"".join(vdown)}"/>',
              f'<path class="cup" d="{"".join(up)}"/><path class="cdown" d="{"".join(down)}"/>']

    lines = [(s["target"], "tgt", f"target {R.price(s['target'])}"),
             (s["confirm_at"], "conf", R.price(s["confirm_at"])),
             (s["boundary"], "bnd", R.price(s["boundary"])),
             (s["negation"], "negl", f"negation {R.price(s['negation'])}")]
    if s.get("lfd"):
        lines.append((s["lfd"], "lfdl", f"LFD {R.price(s['lfd'])}"))
    # labels: in level order, pushed apart so none overlap
    placed = []
    for level, cls, label in sorted(lines, key=lambda t: -t[0]):
        ly = y(level) - 3
        if placed and ly < placed[-1] + 11:
            ly = placed[-1] + 11
        placed.append(ly)
        yy = y(level)
        parts.append(f'<line class="{cls}" x1="{round(xs, 1)}" x2="{w - 70}" y1="{yy}" y2="{yy}"/>'
                     f'<text class="lbl {cls}" x="{w - 2}" y="{round(ly + 3, 1)}" text-anchor="end">{label}</text>')
    parts.append(f'<text class="lbl span-l" x="{round(xs + 4, 1)}" y="{round(ph - 6, 1)}">'
                 f'{s["months"]} month-long {s["name"].upper()}</text>')
    total = h
    rsi_v = ch.get("rsi")
    if rsi_v:
        # divergence lines on price
        for d in ch.get("divs", []):
            if not (0 <= d["i1"] < n and 0 <= d["i2"] < n):
                continue
            cls = f'dv {"dvu" if d["side"] == "bull" else "dvd"}{" dvh" if d["kind"] == "hidden" else ""}'
            parts.append(f'<line class="{cls}" x1="{x(d["i1"])}" x2="{x(d["i2"])}" y1="{y(d["p1"])}" y2="{y(d["p2"])}"/>')
        rt, rh = h + 6, 70
        total = rt + rh + 2

        def ry(v):
            return round(rt + (100 - v) / 100 * rh, 1)

        parts.append(f'<rect class="rpane" x="0" y="{rt}" width="{w - 70}" height="{rh}"/>')
        for lvl in (30, 70):
            parts.append(f'<line class="r3070" x1="0" x2="{w - 70}" y1="{ry(lvl)}" y2="{ry(lvl)}"/>'
                         f'<text class="lbl rl" x="{w - 2}" y="{ry(lvl) + 4}" text-anchor="end">{lvl}</text>')
        pts = [f"{x(i)},{ry(v)}" for i, v in enumerate(rsi_v) if v is not None and i < n]
        if len(pts) > 1:
            parts.append(f'<polyline class="rsi" points="{" ".join(pts)}"/>')
        last = next((v for v in reversed(rsi_v) if v is not None), None)
        if last is not None:
            parts.append(f'<text class="lbl rl" x="4" y="{rt + 11}">RSI(14) {last:.0f}</text>')
        for d in ch.get("divs", []):
            if not (0 <= d["i1"] < n and 0 <= d["i2"] < n):
                continue
            cls = f'dv {"dvu" if d["side"] == "bull" else "dvd"}{" dvh" if d["kind"] == "hidden" else ""}'
            parts.append(f'<line class="{cls}" x1="{x(d["i1"])}" x2="{x(d["i2"])}" y1="{ry(d["r1"])}" y2="{ry(d["r2"])}"/>')
    parts[0] = parts[0].replace(f'viewBox="0 0 {w} {h}"', f'viewBox="0 0 {w} {total}" style="aspect-ratio:{w}/{total}"')
    parts.append("</svg>")
    return Markup("".join(parts))


EXTRA_CSS = """
.chart svg{aspect-ratio:64/28}
.chart .rpane{fill:none;stroke:var(--rule);stroke-width:1;vector-effect:non-scaling-stroke}
.chart .r3070{stroke:var(--rule);stroke-dasharray:3 3}
.chart .rsi{fill:none;stroke:var(--ink);stroke-width:1.2;vector-effect:non-scaling-stroke}
.chart text.rl{fill:var(--muted)}
.chart .dv{stroke-width:2.2} .chart .dvu{stroke:var(--up)} .chart .dvd{stroke:var(--down)} .chart .dvh{stroke-dasharray:5 3}
.key .kdu{border-color:var(--up)} .key .kdd{border-color:var(--down)}
.chart .span{fill:var(--track);opacity:.55}
.chart .tarea{fill:var(--up);opacity:.10}
.bear .chart .tarea{fill:var(--down)}
.chart .ema{fill:none;stroke:var(--ma20);stroke-width:1.4;stroke-dasharray:2 3;vector-effect:non-scaling-stroke}
.chart line{vector-effect:non-scaling-stroke;stroke-width:1.4}
.chart .bnd{stroke:var(--ma10);stroke-width:1.8}
.chart .conf{stroke:var(--muted);stroke-dasharray:5 4}
.chart .tgt{stroke:var(--ma10);stroke-dasharray:6 4}
.chart .negl{stroke:var(--down);stroke-dasharray:2 3}
.chart .lfdl{stroke:var(--trigger);stroke-dasharray:4 3}
.chart text.lbl{font:500 11px Barlow,sans-serif;stroke:none}
.chart text.bnd,.chart text.tgt{fill:var(--ma10)} .chart text.conf{fill:var(--muted)}
.chart text.negl{fill:var(--down)} .chart text.lfdl{fill:var(--trigger)} .chart text.span-l{fill:var(--ma10);font-weight:600}
.key .kb{border-color:var(--ma10)} .key .kc{border-color:var(--muted);border-top-style:dashed}
.key .kn{border-color:var(--down);border-top-style:dotted} .key .ke{border-color:var(--ma20);border-top-style:dotted}
.key .kl{border-color:var(--trigger);border-top-style:dashed}
.nav{margin:0 0 12px;font-size:.95rem} .nav a{color:#fff}
.tag{display:inline-block;margin-left:8px;padding:1px 7px;border:1.5px solid var(--muted);color:var(--muted);
  border-radius:3px;font:500 .8rem Barlow,sans-serif;vertical-align:middle;letter-spacing:0}
.tag.with{border-color:var(--up);color:var(--up)} .tag.against{border-color:var(--down);color:var(--down)}
.scroll{overflow-x:auto}
.text{margin:10px 0 12px;line-height:1.5}
.stat{display:grid;grid-template-columns:repeat(4,1fr);gap:0;margin:0 0 10px}
.stat div{padding:8px 8px 8px 0} .stat div + div{border-left:1px solid var(--rule);padding-left:10px}
.stat dt{font-size:.8rem;color:var(--muted)} .stat dd{margin:0;font:600 1.6rem/1.1 "Barlow Condensed",sans-serif}
td.st-target{color:var(--up)} td.st-negated{color:var(--down)}
.rows{padding-top:10px} details.row{border-top:1px solid var(--rule);padding:9px 0}
details.row summary{cursor:pointer;line-height:1.45} details.row summary b{font-size:1.05rem}
details.row .miss{color:var(--muted);font-size:.85rem}
details.row .co{margin:6px 0 4px} .chart.mini svg{width:100%}
"""

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chart patterns {{ asof_short }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap" rel="stylesheet">
{{ style }}
</head>
<body>
<div class="light {{ 'green' if market_up else 'red' }}"><div class="wrap">
  <p class="nav"><a href="../">Daily breakout sheet</a> · <a href="../bases/">Long bases</a> · Chart patterns · <a href="../markets/">Markets</a> · <a href="../track/">Track record</a></p>
  <p class="when">Classical chart patterns after the close on {{ asof_nice }}</p>
  <h1 class="verdict">{{ 'Above the 200-day' if market_up else 'Below the 200-day' }}</h1>
  <p class="do">{% for t, r in regime.items() %}{{ t }} {{ pct(r.vs, 1) }} vs its 200-day EMA{{ '. ' if loop.last else ' · ' }}{% endfor %}
  {% if market_up %}The S&amp;P 500 is above its long-term average: grade A breakouts are on.{% else %}The S&amp;P 500 is below its long-term average: no grade A tonight. Grade B (strong stocks still above their own 200-day) is the list to work, at smaller size.{% endif %}</p>
  <ul>
    <li>{{ fresh.bull|length }} breakout{{ 's' if fresh.bull|length != 1 }} and {{ fresh.bear|length }} breakdown{{ 's' if fresh.bear|length != 1 }} confirmed in the last five sessions; {{ watch.bull|length }} long and {{ watch.bear|length }} short setups within {{ watch_within }} of their boundary.</li>
    {% if breadth %}<li>Breadth: {{ "%.0f"|format(breadth.above200 * 100) }}% of {{ "{:,}".format(breadth.stocks) }} US stocks above their 200-day EMA, {{ "%.0f"|format(breadth.above50 * 100) }}% above their 50-day; {{ breadth.highs }} new 52-week highs, {{ breadth.lows }} new lows. <a href="../markets/" style="color:#fff">Indexes, sectors and world markets</a>.</li>{% endif %}
    {% if bt_line %}<li>{{ bt_line }}</li>{% endif %}
  </ul>
</div></div>

<div class="wrap">

<section>
  <h2>Confirmed breakouts, grade A and B</h2>
  <p class="lede">A daily close 3% or more above the boundary in the last five sessions. Grade A: a pattern of 6 months or more, the stock and the S&amp;P 500 above their 200-day EMA, the stock ahead of the S&amp;P 500 over 6 months, $20m a day. Grade B: all of that except the S&amp;P 500, which is below its 200-day (backtest +0.13R against +0.19R for grade A: take smaller size).</p>
  {% for s in fresh.bull if s.card %}{{ card(s, true) }}{% else %}<div class="panel"><p class="empty">No grade A or B breakout confirmed this week.</p></div>{% endfor %}
  {{ rows(fresh.bull | rejectattr('card') | list, true, 'other confirmations this week') }}
</section>

<section>
  <h2>Watchlist, grade A and B</h2>
  <p class="lede">Grade A and B patterns whose close is within {{ watch_within }} of the boundary, longest first. Set an alert at each confirmation level; the signal is the daily close beyond it.</p>
  {% for s in watch.bull if s.card %}{{ card(s, false) }}{% else %}<div class="panel"><p class="empty">No grade A or B pattern near its boundary tonight.</p></div>{% endfor %}
  {{ rows(watch.bull | rejectattr('card') | list, false, 'more patterns near the boundary') }}
</section>

<section class="bear">
  <h2>Breakdown warnings</h2>
  <p class="lede">Tops and bearish continuations confirmed by a daily close 3% under support in the last five sessions. In the backtest shorting these lost money, so read them as warnings on stocks you hold, not as trades.</p>
  {% for s in fresh.bear if s.card %}{{ card(s, true) }}{% else %}<div class="panel"><p class="empty">No breakdown confirmed this week.</p></div>{% endfor %}
  {{ rows(fresh.bear | rejectattr('card') | list, true, 'more breakdowns this week') }}
</section>

<section class="bear">
  <h2>Near a breakdown</h2>
  <p class="lede">Tops and bearish continuations within {{ watch_within }} of support. Worth a look if you own one.</p>
  {{ rows(watch.bear, false, 'patterns near support', true) }}
</section>

<section>
  <h2>Breakouts tracker</h2>
  <p class="lede">Every confirmation this page has found (↓ breakdown, A/B grade), followed until it reaches its price target or closes through its negation level. Type 1 reached the target area without coming back to the boundary, Type 2 came back but held the LFD, Type 3 closed through the LFD but held the negation level.</p>
  {% for side, st in tracker.sides.items() %}
  <div class="panel">
    <p class="sum-h">{{ {'A': 'Grade A breakouts', 'B': 'Grade B breakouts', 'bull': 'All breakouts', 'bear': 'Breakdowns'}[side] }}</p>
    <dl class="stat">
      <div><dt>Confirmed</dt><dd>{{ st.total }}</dd></div>
      <div><dt>Hit target</dt><dd class="pos">{{ st.target }}</dd></div>
      <div><dt>Negated</dt><dd class="neg">{{ st.negated }}</dd></div>
      <div><dt>Success</dt><dd>{{ ('%.0f%%'|format(st.success)) if st.success is not none else '–' }}</dd></div>
    </dl>
    <p class="dim">{{ st.open }} still open. Types so far: {{ st.type1 }} Type 1, {{ st.type2 }} Type 2, {{ st.type3 }} Type 3.</p>
  </div>
  {% else %}<div class="panel"><p class="empty">The tracker starts with the first confirmation.</p></div>{% endfor %}
  {% if tracker.rows %}
  <div class="panel scroll">
    <table>
      <thead><tr><th>Stock</th><th>Pattern</th><th>Confirmed</th><th>Entry</th><th>Target</th><th>Negation</th><th>Status</th></tr></thead>
      <tbody>
      {% for r in tracker.rows %}
        <tr><th><a href="{{ tv(r.ticker) }}">{{ r.ticker }}</a>{{ ' ↓' if r.side == 'bear' }}{{ (' ' ~ r.grade) if r.grade in ('A', 'B') }}</th><td>{{ r.name }}</td>
        <td>{{ short(r.confirm_date) }}</td><td>{{ price(r.entry|float) }}</td><td>{{ price(r.target|float) }}</td><td>{{ price(r.negation|float) }}</td>
        <td class="st-{{ r.status }}">{{ status(r) }}</td></tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
  {% endif %}
</section>

{% if bt %}
<section>
  <h2>What the backtest found</h2>
  <p class="lede">Every confirmation replayed from {{ bt_from }} to {{ bt_to }} over {{ "{:,}".format(bt.run.tickers) }} US stocks, seeing only what was known at each close. Success = target reached before a daily close through the negation level. R = entry at the confirmation close, stop at the negation level, exit at the target, after 0.3% costs.</p>
  {% for side, sd in bt.sides.items() %}
  <div class="panel scroll">
    <p class="sum-h">{{ 'Breakouts (long)' if side == 'bull' else 'Breakdowns (short)' }}</p>
    <table>
      <thead><tr><th>Pattern</th><th>Signals</th><th>Hit target</th><th>Negated</th><th>Avg R</th><th>Avg %</th></tr></thead>
      <tbody>
      {% for b in ([dict(band='Grade A', **sd.grade_a)] if sd.grade_a else []) + [dict(band='All', **sd.all), dict(band='With the trend', **sd.with_trend)] + sd.pattern %}
        <tr><th>{{ b.band }}</th><td>{{ "{:,}".format(b.n) }}</td><td>{{ "%.0f"|format(b.target) }}%</td><td>{{ "%.0f"|format(b.negated) }}%</td>
        <td class="{{ 'pos' if b.avg_r > 0 else 'neg' }}">{{ rr(b.avg_r) }}</td><td>{{ pct(b.avg_ret / 100, 1) }}</td></tr>
      {% endfor %}
      </tbody>
    </table>
    <table>
      <thead><tr><th>Pattern length</th><th>Signals</th><th>Hit target</th><th>Negated</th><th>Avg R</th><th>Avg %</th></tr></thead>
      <tbody>
      {% for b in (sd.length if side == 'bull' else sd.length) %}
        <tr><th>{{ b.band }}</th><td>{{ "{:,}".format(b.n) }}</td><td>{{ "%.0f"|format(b.target) }}%</td><td>{{ "%.0f"|format(b.negated) }}%</td>
        <td class="{{ 'pos' if b.avg_r > 0 else 'neg' }}">{{ rr(b.avg_r) }}</td><td>{{ pct(b.avg_ret / 100, 1) }}</td></tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
  {% endfor %}
  {% if bt_notes %}<div class="panel"><ul class="more">{% for n in bt_notes %}<li>{{ n }}</li>{% endfor %}</ul></div>{% endif %}
  {% if rsi_bt %}
  <div class="panel scroll">
    <p class="sum-h">RSI(14) divergences</p>
    <p class="dim">{{ "{:,}".format(rsi_bt.run.divergences) }} divergences in {{ "{:,}".format(rsi_bt.run.tickers) }} US stocks, judged at the close 5 sessions after the second swing point (when it is first visible). "vs S&amp;P" is the next 20 sessions against the S&amp;P 500 in the signal's direction; an ordinary day in the same stocks gives {{ "%+.2f"|format(-rsi_bt.baseline_x20) }}% for a short and {{ "%+.2f"|format(rsi_bt.baseline_x20) }}% for a long.</p>
    <table>
      <thead><tr><th>On their own</th><th>Per year</th><th>vs S&amp;P, 20 days</th><th>Trade at confirmation</th></tr></thead>
      <tbody>{% for d in rsi_bt.div %}<tr><th>{{ d.label }}</th><td>{{ "{:,}".format(d.per_year) }}</td><td>{{ "%+.2f"|format(d.x20) }}%</td><td class="{{ 'pos' if d.r > 0 else 'neg' }}">{{ rr(d.r) }}</td></tr>{% endfor %}</tbody>
    </table>
    <table>
      <thead><tr><th>Grade A breakouts</th><th>Signals</th><th>Hit target</th><th>Avg R</th></tr></thead>
      <tbody>
      {% for lab, k in [('With RSI cooling into the boundary', 'counter'), ('Without', 'no_counter'), ('With a bullish divergence inside the pattern', 'div_in'), ('Without', 'no_div_in')] %}
        {% set v = rsi_bt.grade_a[k] %}<tr><th>{{ lab }}</th><td>{{ "{:,}".format(v.n) }}</td><td>{{ "%.0f"|format(v.target) }}%</td><td class="pos">{{ rr(v.avg_r) }}</td></tr>
      {% endfor %}
      </tbody>
    </table>
    <p class="dim">Divergences on their own came out at the baseline: no edge on individual US stocks, either side. Inside a pattern, a bullish divergence added nothing. The one useful reading runs against the textbook: when RSI made lower highs while price pressed the boundary, the later breakout did better ({{ rr(rsi_bt.grade_a.counter.avg_r) }} against {{ rr(rsi_bt.grade_a.no_counter.avg_r) }}, in both halves of the test). It moves those setups up the list; the lines are drawn on every chart for reading, not as signals.</p>
  </div>
  {% endif %}
</section>
{% endif %}

<section>
  <h2>How to trade this page</h2>
  <div class="panel">
    <ol class="steps">{% for s in steps %}<li>{{ s }}</li>{% endfor %}</ol>
  </div>
</section>

<footer>
  Checked {{ "{:,}".format(counts.scanned) }} US stocks above {{ money(settings.min_price) }} trading {{ money(settings.min_dollar_volume) }} a day, on daily bars. Stock list from {{ health.stock_list }}. Built {{ generated }}.
  Patterns are found by code, not drawn by hand: check every chart yourself. This is a screening tool, not advice.
</footer>
</div>
</body>
</html>
"""

CARD = r"""
<article class="panel setup">
  <header>
    <div>
      <h3 class="ticker"><a href="{{ tv(s.ticker) }}">{{ s.ticker }}</a>{% if s.grade == 'A' %}<span class="tag with">grade A</span>{% elif s.grade == 'B' %}<span class="tag">grade B · market below 200-day</span>{% elif s.side == 'bull' %}<span class="tag {{ 'with' if s.with_trend else 'against' }}">{{ 'with the trend' if s.with_trend else 'against the trend' }}</span>{% else %}<span class="tag against">breakdown</span>{% endif %}</h3>
      <p class="co">{{ company(s.company) }}{% if s.industry %}{{ ', ' if s.company }}{{ s.industry }}{% endif %}</p>
    </div>
    <div class="rating"><span class="score">{{ months }}m</span><span class="grade">{{ s.tests }} tests</span></div>
  </header>
  <p class="headline">{{ s.name }}{% if confirmed %}, confirmed {{ short(s.confirm_date) }}{% endif %}</p>
  <p class="text">{{ s.text }}</p>
  {% if s.rsi_notes %}<p class="more">{% for n in s.rsi_notes %}{{ n }}{{ ' ' if not loop.last }}{% endfor %}</p>{% endif %}
  <div class="chart">{{ chart }}</div>
  <ul class="key"><li><i class="kb"></i>Boundary</li><li><i class="kc"></i>3% confirmation</li><li><i class="kn"></i>Negation</li>{% if confirmed %}<li><i class="kl"></i>Last full day</li>{% endif %}<li><i class="ke"></i>200-day EMA</li><li><i class="kdu"></i>Bullish RSI divergence</li><li><i class="kdd"></i>Bearish</li></ul>
  <dl class="plan">
    {% if confirmed %}
    <div><dt>Confirmed at</dt><dd>{{ price(s.entry) }}<small>last close {{ price(s.close) }}</small></dd></div>
    <div><dt>Target</dt><dd>{{ price(s.target) }}<small>{{ pct(gain, 0) }} from entry</small></dd></div>
    <div><dt>Negation / LFD</dt><dd>{{ price(s.negation) }}<small>LFD {{ price(s.lfd) }}</small></dd></div>
    {% else %}
    <div><dt>{{ 'Close above' if s.side == 'bull' else 'Close below' }}</dt><dd>{{ price(s.confirm_at) }}<small>last close {{ price(s.close) }}, {{ pct(s.dist, 1, false) }} away</small></dd></div>
    <div><dt>Target</dt><dd>{{ price(s.target) }}<small>{{ pct(gain, 0) }} from confirmation</small></dd></div>
    <div><dt>Negation</dt><dd>{{ price(s.negation) }}<small>{{ pct(risk, 1, false) }} from confirmation</small></dd></div>
    {% endif %}
  </dl>
  {% if confirmed and s.follow %}<p class="warn">{{ follow_line }}</p>{% endif %}
  {% if s.side == 'bull' and s.checks %}<p class="more dim">{% for k, lab in [('long', '6 months+'), ('stock', 'above its 200-day'), ('market', 'S&P 500 above its 200-day'), ('leader', 'ahead of S&P 500 over 6 months'), ('liquid', '$20m a day')] %}{{ '✓' if s.checks.get(k) else '✗' }} {{ lab }}{{ ' · ' if not loop.last }}{% endfor %}</p>{% endif %}
  <p class="more dim">Trades {{ money(s.dollar_vol) }} a day.{% if s.vol_mult %} Breakout volume {{ "%.1f"|format(s.vol_mult) }}x the 50-day average.{% endif %}</p>
</article>
"""

TABLE = r"""
{% if rows %}
<div class="panel scroll">
  <table>
    <thead><tr><th>Stock</th><th>Pattern</th><th>Length</th><th>Confirm</th><th>Away</th><th>Target</th></tr></thead>
    <tbody>
    {% for s in rows %}
      <tr><th><a href="{{ tv(s.ticker) }}">{{ s.ticker }}</a></th><td>{{ s.name }}</td><td>{{ (s.days / 21)|round|int }}m</td>
      <td>{{ price(s.confirm_at) }}</td><td>{{ pct(s.dist, 1, false) }}</td><td>{{ price(s.target) }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
</div>
{% endif %}
"""

ROWS = r"""
{% if items %}
<div class="panel rows">
  <p class="sum-h">{{ items|length }} {{ label }}</p>
  {% for s in items %}
  <details class="row">
    <summary><b>{{ s.ticker }}</b> {{ s.name }} · {{ (s.days / 21)|round|int }}m ·
      {% if confirmed %}confirmed {{ short(s.confirm_date) }} at {{ price(s.entry) }}{% else %}{{ 'above' if s.side == 'bull' else 'below' }} {{ price(s.confirm_at) }}, {{ pct(s.dist, 1, false) }} away{% endif %}
      · target {{ price(s.target) }}{% if s.div_against and s.side == 'bull' %} · <span class="pos">RSI cooled into boundary</span>{% elif s.div_against %} · <span class="neg">RSI divergence against</span>{% endif %}{% if s.side == 'bull' %} <span class="miss">{{ missing(s) }}</span>{% endif %}</summary>
    <p class="co">{{ company(s.company) }}{% if s.industry %}{{ ', ' if s.company }}{{ s.industry }}{% endif %} · <a href="{{ tv(s.ticker) }}">TradingView</a></p>
    <div class="chart mini">{{ chart(s) }}</div>
    <p class="dim">{{ s.text }}{% for n in s.rsi_notes or [] %} {{ n }}{% endfor %}</p>
  </details>
  {% endfor %}
</div>
{% endif %}
"""

FTABLE = r"""
<div class="scroll">
  <table>
    <thead><tr><th>Stock</th><th>Pattern</th><th>Length</th><th>Confirmed</th><th>Target</th><th>Negation</th></tr></thead>
    <tbody>
    {% for s in rows %}
      <tr><th><a href="{{ tv(s.ticker) }}">{{ s.ticker }}</a></th><td>{{ s.name }}</td><td>{{ (s.days / 21)|round|int }}m</td>
      <td>{{ short(s.confirm_date) }} at {{ price(s.entry) }}</td><td>{{ price(s.target) }}</td><td>{{ price(s.negation) }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
</div>
"""

STEPS = [
    "Trade the grade A list. Grade A needs the S&P 500 above its 200-day EMA, so in a market below it the list empties by itself: that is the signal to wait.",
    "Watchlist: set an alert at each confirmation level (3% beyond the boundary). The signal is the daily close there, not an intraday poke.",
    "On a confirmed close, the protective stop goes under the negation level, or under the last full day's low if you prefer a tight stop (more stop-outs, smaller losses).",
    "The price target is the pattern's height measured from the boundary. Once price reaches the target area (80% of the way), protect the open profit: trail the stop.",
    "A breakout that rallies straight into the target area is usually a Type 1 and often runs past the target. Pullbacks to the boundary are normal; a close back through the negation level ends the trade.",
    "RSI divergences are drawn on every chart (green bullish, red bearish, dashed hidden). Treat them as context: on their own they had no edge on US stocks. RSI making lower highs into the boundary before a breakout was a plus, not a warning.",
    "Expect more losers than winners: in the backtest 44% of grade A breakouts reached their target and the median trade lost a little. The edge is the size of the winners, so never let a stop slide.",
    "Size every position from the distance to your stop, never from conviction.",
]


def _style() -> Markup:
    m = re.search(r"<style>.*?</style>", R.TEMPLATE, re.S)
    css = m.group(0) if m else "<style></style>"
    return Markup(css.replace("</style>", EXTRA_CSS + "</style>"))


def _status(r: dict) -> str:
    st = r.get("status")
    typ = r.get("type")
    typ = f", Type {int(float(typ))}" if typ not in (None, "", "nan") and str(typ) != "nan" else ""
    if st == "target":
        return f"Target {R.short_date(r['resolved_date'])}{typ}"
    if st == "negated":
        return f"Negated {R.short_date(r['resolved_date'])}"
    if st == "expired":
        return "Expired"
    best = r.get("best")
    return f"Open{typ}" + (f", best {R.pct(float(best), 0)}" if best not in (None, "") else "")


def page(p: dict) -> str:
    env = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    helpers = dict(price=R.price, pct=R.pct, money=R.money, company=R.company, rr=R.rr,
                   short=R.short_date, status=_status, dict=dict,
                   tv=lambda t: f"https://www.tradingview.com/chart/?symbol={t.replace('-', '.')}")
    env.globals.update(helpers)
    card_t, table_t, ftable_t = env.from_string(CARD), env.from_string(TABLE), env.from_string(FTABLE)

    def card(s: dict, confirmed: bool) -> Markup:
        months = max(1, round(s["days"] / 21))
        s = {**s, "months": months}
        sign = 1 if s["side"] == "bull" else -1
        base = s["entry"] if confirmed else s["confirm_at"]
        gain = sign * (s["target"] / base - 1)
        risk = sign * (base / s["negation"] - 1)
        follow_line = ""
        if confirmed and s.get("follow"):
            f = s["follow"]
            follow_line = {"target": "Already reached its price target.",
                           "negated": "Already closed through its negation level: the pattern failed.",
                           }.get(f["status"], "Confirmed at the last close." if f["days"] == 0 else
                 f"Open. Best so far {R.pct(f['best'], 1)}, worst {R.pct(f['worst'], 1)} from the confirmation close.")
        return Markup(card_t.render(s=s, months=months, confirmed=confirmed, gain=gain, risk=risk,
                                    follow_line=follow_line,
                                    chart=pattern_chart(s["_chart"], {**s, "lfd": s.get("lfd") if confirmed else None})))

    def table(rows: list) -> Markup:
        return Markup(table_t.render(rows=rows))

    def ftable(rows: list) -> Markup:
        return Markup(ftable_t.render(rows=rows))

    labels = {"long": "under 6 months", "stock": "below its 200-day", "market": "market below 200-day",
              "leader": "lagging the S&P", "liquid": "under $20m a day"}

    def missing(s: dict) -> str:
        miss = [labels[k] for k, v in (s.get("checks") or {}).items() if not v and k in labels]
        return ("(" + ", ".join(miss) + ")") if miss else ""

    def mini(s: dict) -> Markup:
        months = max(1, round(s["days"] / 21))
        return pattern_chart(s["_chart"], {**s, "months": months, "lfd": None}, h=230)

    rows_t = env.from_string(ROWS)

    def rows(items: list, confirmed: bool, label: str, bear: bool = False) -> Markup:
        items = [s for s in items if s.get("_chart")]
        return Markup(rows_t.render(items=items, confirmed=confirmed, label=label, chart=mini,
                                    missing=missing))

    bt = p.get("backtest")
    extra = {"bt": bt, "bt_line": None, "bt_notes": (bt or {}).get("notes"), "rsi_bt": p.get("rsi_backtest")}
    if bt:
        extra["bt_from"] = R._month(bt["run"]["first"])
        extra["bt_to"] = R._month(bt["run"]["last"])
        extra["bt_line"] = bt.get("headline")
    return env.from_string(TEMPLATE).render(
        **extra, **{k: v for k, v in p.items() if not k.startswith("_")},
        style=_style(), card=card, table=table, ftable=ftable, rows=rows, asof_nice=R.nice_date(p["asof"]),
        asof_short=R.short_date(p["asof"]),
        watch_within=f"{p['settings']['watch_within'] * 100:.0f}%", steps=STEPS)
