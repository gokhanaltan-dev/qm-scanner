"""The long-base page: one phone-first HTML file at /bases/, styled like the breakout sheet."""
from __future__ import annotations

import math
import re

from jinja2 import Environment
from markupsafe import Markup

from . import render as R
from .bases import PARTS


def weekly_chart(ch: dict, trigger: float, low: float | None, w: int = 640, h: int = 260,
                 label: str = "") -> Markup:
    nan = float("nan")
    ch = {k: [nan if x is None else x for x in vals] for k, vals in ch.items()}
    o, hi, lo, c, v = ch["open"], ch["high"], ch["low"], ch["close"], ch["volume"]
    n = len(c)
    ok = [i for i in range(n) if not any(math.isnan(x) for x in (o[i], hi[i], lo[i], c[i]))]
    if not ok:
        return Markup("")
    ph, vh, vtop = h * 0.74, h * 0.20, h * 0.80
    pmax = max(max(hi[i] for i in ok), trigger)
    pmin = min(min(lo[i] for i in ok), low or pmax)
    # log scale, like a weekly chart of a stock that fell 80%
    lmax, lmin = math.log(pmax) + 0.04, math.log(max(pmin, 1e-6)) - 0.03
    step = (w - 6) / n
    bw = max(step * 0.62, 1.2)
    vmax = max((v[i] for i in ok if not math.isnan(v[i])), default=1) or 1

    def y(p):
        return round((lmax - math.log(max(p, 1e-6))) / (lmax - lmin) * ph, 1)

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

    def line(vals, cls):
        pts = [f"{x(i)},{y(p)}" for i, p in enumerate(vals) if not math.isnan(p)]
        return f'<polyline class="{cls}" points="{" ".join(pts)}"/>' if len(pts) > 1 else ""

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" preserveAspectRatio="none">',
             line(ch["s40"], "ma40"), line(ch["s30"], "ma30"), line(ch["s10"], "ma10"),
             f'<path class="vup" d="{"".join(vup)}"/><path class="vdown" d="{"".join(vdown)}"/>',
             f'<path class="cup" d="{"".join(up)}"/><path class="cdown" d="{"".join(down)}"/>']
    ty = y(trigger)
    parts.append(f'<line class="trig" x1="0" x2="{w}" y1="{ty}" y2="{ty}"/>')
    if low:
        parts.append(f'<line class="lowline" x1="0" x2="{w}" y1="{y(low)}" y2="{y(low)}"/>')
    parts.append("</svg>")
    return Markup("".join(parts))


EXTRA_CSS = """
.chart .ma30,.chart .ma40{fill:none;stroke-width:1.6;vector-effect:non-scaling-stroke}
.chart .ma30{stroke:var(--ma20)} .chart .ma40{stroke:var(--muted);stroke-dasharray:2 3}
.chart .lowline{stroke:var(--muted);stroke-width:1;stroke-dasharray:3 4;vector-effect:non-scaling-stroke}
.key .k30{border-color:var(--ma20)} .key .k40{border-color:var(--muted);border-top-style:dotted}
.key .klow{border-color:var(--muted);border-top-style:dashed}
.nav{margin:0 0 12px;font-size:.95rem} .nav a{color:#fff}
.tag{display:inline-block;margin-left:8px;padding:1px 7px;border:1.5px solid var(--muted);color:var(--muted);
  border-radius:3px;font:500 .8rem Barlow,sans-serif;vertical-align:middle;letter-spacing:0}
.scroll{overflow-x:auto}
"""

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Long bases {{ asof_short }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap" rel="stylesheet">
{{ style }}
</head>
<body>
{% if demo %}<div class="demo"><div class="wrap">Sample page built from invented data. None of these tickers exist.</div></div>{% endif %}

<div class="light {{ 'green' if regime.up else 'amber' if regime.slope > 0 else 'red' }}"><div class="wrap">
  <p class="nav"><a href="../">Daily breakout sheet</a> · Long bases (weekly) · <a href="../patterns/">Chart patterns</a> · <a href="../markets/">Markets</a> · <a href="../track/">Track record</a></p>
  <p class="when">Long bases for the week ending {{ week_end }}</p>
  <h1 class="verdict">{{ 'Market uptrend' if regime.up else 'Market wobbling' if regime.slope > 0 else 'Market downtrend' }}</h1>
  <p class="do">The S&amp;P 500 is {{ pct(regime.vs40, 1, false) if regime.up else pct(-regime.vs40, 1, false) }} {{ 'above' if regime.up else 'below' }} its 40-week average. In the backtest the market trend made little difference to these weekly setups, so it is shown for context, not as a filter.</p>
  <ul>
    <li>Stocks that fell hard and then went sideways for months, or long cups in uptrends, getting close to the level that would start a new uptrend.</li>
    {% if bt_line %}<li>{{ bt_line }}</li>{% endif %}
  </ul>
</div></div>

<div class="wrap">

<section>
  <h2>Broke out this week</h2>
  <p class="lede">First weekly close above the base's trigger, on at least 1.5 times normal volume.</p>
  {% if breakout %}{% for s in breakout %}{{ card(s) }}{% endfor %}
  {% else %}<div class="panel"><p class="empty">No long base broke out this week.</p></div>{% endif %}
</section>

<section>
  <h2>Ready</h2>
  <p class="lede">Within {{ ready_within }} of the trigger, above a 30-week average that is above or turning up, and the trigger level is at least {{ settings.min_ceiling_age }} weeks old. Set an alert at each trigger.</p>
  {% if ready %}{% for s in ready %}{{ card(s) }}{% endfor %}
  {% else %}<div class="panel"><p class="empty">Nothing is within reach of its trigger this week.</p></div>{% endif %}
</section>

{% if pullback %}
<section>
  <h2>First pullback</h2>
  <p class="lede">Broke out of a long base 2 to {{ settings.pullback_weeks }} weeks ago, has come back to the 10-week average and is holding above the old trigger. The second chance at the same move.</p>
  {% for s in pullback %}{{ card(s) }}{% endfor %}
</section>
{% endif %}

{% if early %}
<section>
  <h2>Early entries</h2>
  <p class="lede">Reversal bases where the low has held and price has just closed back above the 30-week average. Bought inside the base, so the stop is under the recent low and the trigger is still some way off. This was the weakest entry in the backtest: watch-list material more than buys.</p>
  {% for s in early %}{{ card(s) }}{% endfor %}
</section>
{% endif %}

{% if accumulating %}
<section>
  <h2>Still accumulating</h2>
  <p class="lede">Valid long bases that are not near the trigger yet. Next weeks' ready list comes from here.</p>
  <div class="panel scroll">
    <table>
      <thead><tr><th>Stock</th><th>Rating</th><th>Base</th><th>Trigger</th><th>Away</th></tr></thead>
      <tbody>
      {% for s in accumulating %}
        <tr><th><a href="{{ tv(s.ticker) }}">{{ s.ticker }}</a></th><td>{{ s.score }} {{ s.grade }}</td>
        <td>{{ s.base_weeks }}w {{ 'rev' if s.kind == 'reversal' else 'cup' }}</td>
        <td>{{ price(s.pivot) }}</td><td>{{ pct(s.dist, 0, false) }}</td></tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
</section>
{% endif %}

{% if blocked %}
<section><div class="panel">Hidden because {{ 'it is' if blocked|length == 1 else 'they are' }} on your no-trade list: <strong>{{ join_names(blocked) }}</strong>.</div></section>
{% endif %}

{% if bt %}
<section>
  <h2>What the backtest found</h2>
  <p class="lede">Replayed week by week from {{ bt_from }} to {{ bt_to }} over {{ "{:,}".format(bt.run.tickers) }} stocks, seeing only what was known each Friday. Every signal was traded: exit on a weekly close under the 30-week average, at the stop, or after {{ settings.time_stop_weeks }} weeks if not up {{ pct(settings.time_stop_gain, 0, false) }}. Returns after 0.3% costs.</p>
  <div class="panel scroll">
    <table>
      <thead><tr><th>Entry</th><th>Trades</th><th>Winners</th><th>Average</th><th>Avg %</th><th>Doubled</th></tr></thead>
      <tbody>
      {% for k, x in bt.entries.items() %}
        <tr><th>{{ x.name }}</th><td>{{ "{:,}".format(x.all.n) }}</td><td>{{ "%.0f"|format(x.all.win) }}%</td>
        <td class="{{ 'pos' if x.all.avg_r > 0 else 'neg' }}">{{ rr(x.all.avg_r) }}</td>
        <td class="{{ 'pos' if x.all.avg_ret > 0 else 'neg' }}">{{ pct(x.all.avg_ret / 100, 1) }}</td>
        <td>{{ "%.1f"|format(x.all.pct_100) }}%</td></tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
  <div class="panel scroll">
    <table>
      <thead><tr><th>By market trend</th><th>Trades</th><th>Winners</th><th>Average</th><th>Avg %</th></tr></thead>
      <tbody>
      {% for k, x in bt.entries.items() %}{% for b in x.by_regime %}
        <tr><th>{{ k }}, {{ 'uptrend' if b.band == 'up' else 'downtrend' }}</th><td>{{ "{:,}".format(b.n) }}</td><td>{{ "%.0f"|format(b.win) }}%</td>
        <td class="{{ 'pos' if b.avg_r > 0 else 'neg' }}">{{ rr(b.avg_r) }}</td><td>{{ pct(b.avg_ret / 100, 1) }}</td></tr>
      {% endfor %}{% endfor %}
      </tbody>
    </table>
    {% if bt_notes %}<ul class="more">{% for n in bt_notes %}<li>{{ n }}</li>{% endfor %}</ul>{% endif %}
  </div>
</section>
{% endif %}

<section>
  <h2>How to trade this page</h2>
  <div class="panel">
    <ol class="steps">
      {% for s in steps %}<li>{{ s }}</li>{% endfor %}
    </ol>
    <details><summary>How the ratings are built</summary>
      <ul class="parts">{% for key, label, mx in parts %}<li><span>{{ label }}</span><span>{{ mx }} points</span></li>{% endfor %}</ul>
      <p class="more">The rating is a checklist of how closely the chart matches the pattern. Sizes use an account of {{ money(account.size_usd) }} and {{ account.risk_per_trade_pct }}% risk per trade, capped at {{ account.max_position_pct }}% per position.</p>
    </details>
  </div>
</section>

<footer>
  Checked {{ "{:,}".format(counts.scanned) }} liquid stocks (above {{ money(settings.min_price) }}, {{ money(settings.min_dollar_volume) }} a day) on weekly bars. Stock list from {{ health.stock_list }}. Built {{ generated }}.
  This is a screening tool, not advice. Check every chart yourself before trading.
</footer>
</div>
</body>
</html>
"""

CARD = r"""
<article class="panel setup">
  <header>
    <div>
      <h3 class="ticker"><a href="{{ tv(s.ticker) }}">{{ s.ticker }}</a><span class="tag">{{ 'reversal' if s.kind == 'reversal' else 'long cup' }}</span></h3>
      <p class="co">{{ company(s.name) }}{% if s.industry %}{{ ', ' if s.name }}{{ s.industry }}{% endif %}</p>
    </div>
    <div class="rating"><span class="score">{{ s.score }}</span><span class="grade">grade {{ s.grade }}</span></div>
  </header>
  <p class="headline">{{ s.why[0] }}</p>
  <p class="call">{{ s.call }}</p>
  <div class="chart">{{ chart }}</div>
  <ul class="key"><li><i class="k10"></i>10-week</li><li><i class="k30"></i>30-week</li><li><i class="k40"></i>40-week</li><li><i class="kt"></i>Trigger {{ price(s.pivot) }}</li><li><i class="klow"></i>Base low {{ price(s.low) }}</li></ul>
  <dl class="plan">
    {% if s.state == 'ready' %}
    <div><dt>Buy above</dt><dd>{{ price(s.plan.entry) }}<small>last close {{ price(s.close) }}</small></dd></div>
    {% else %}
    <div><dt>Closed at</dt><dd>{{ price(s.close) }}<small>trigger {{ price(s.pivot) }}</small></dd></div>
    {% endif %}
    <div><dt>Stop</dt><dd>{{ price(s.plan.stop) }}<small>{{ s.plan.risk_pct }}% risk{{ ', at the cap' if s.plan.stop_capped }}</small></dd></div>
    <div><dt>Size</dt>
      {% if s.plan.shares > 0 %}<dd>{{ s.plan.shares }}<small>shares, {{ s.plan.position_pct }}% of account</small></dd>
      {% else %}<dd>None<small>one share risks more than the limit</small></dd>{% endif %}
    </div>
  </dl>
  {% if s.plan.capped %}<p class="warn">Size is held at the {{ account.max_position_pct }}% position cap.</p>{% endif %}
  <div class="bar" aria-hidden="true">{% for p in bar %}<span style="flex:{{ p.max }}" title="{{ p.label }}"><b style="width:{{ p.fill }}%"></b></span>{% endfor %}</div>
  <details><summary>Why it rates {{ s.score }}</summary>
    <ul>{% for w in s.why[1:] %}<li>{{ w }}</li>{% endfor %}</ul>
    <ul class="parts">{% for p in bar %}<li><span>{{ p.label }}</span><span>{{ "%.0f"|format(p.got) }} of {{ p.max }}</span></li>{% endfor %}</ul>
    <p class="more">Trades {{ money(s.dollar_vol) }} a day.</p>
  </details>
</article>
"""

STEPS = [
    "The trend at the top is context only: it did not change the results of these weekly setups.",
    "Ready: set a TradingView alert at each trigger. Buy when it trades through. Prefer stocks whose relative strength is already at a 26-week high: that was the filter that held up in the backtest.",
    "Stop under the low of the last five weeks (shown), never more than 25% below the entry. Long bases need room; size the position down rather than tighten the stop.",
    "Hold while the weekly close stays above the 30-week average. Sell on the first weekly close under it.",
    "Time stop: if a position is not up 10% after 13 weeks, sell it and wait for the next one.",
    "Expect most trades to be small losses or small gains. The result comes from the few that run: never let one of those turn into a loss.",
    "Missed the breakout? The first pullback to the 10-week average, still above the old trigger, is the second entry.",
]


def _style() -> Markup:
    m = re.search(r"<style>.*?</style>", R.TEMPLATE, re.S)
    css = m.group(0) if m else "<style></style>"
    return Markup(css.replace("</style>", EXTRA_CSS + "</style>"))


def page(p: dict) -> str:
    env = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    helpers = dict(price=R.price, pct=R.pct, money=R.money, company=R.company, rr=R.rr,
                   join_names=R.join_names,
                   tv=lambda t: f"https://www.tradingview.com/chart/?symbol={t.replace('-', '.')}&interval=W")
    env.globals.update(helpers)
    card_t = env.from_string(CARD)

    def card(s: dict) -> Markup:
        chart = weekly_chart(s["_chart"], s["pivot"], s["low"], label=f"{s['ticker']} weekly chart")
        return Markup(card_t.render(s=s, chart=chart, bar=R.score_bar(s["parts"], PARTS),
                                    account=p["account"]))

    from datetime import date, timedelta
    week_end = R.nice_date((date.fromisoformat(p["asof"]) + timedelta(days=4)).isoformat())
    bt = p.get("backtest")
    extra = {"bt": bt, "bt_line": None, "bt_notes": (bt or {}).get("notes")}
    if bt:
        extra["bt_from"] = R._month(bt["run"]["first"])
        extra["bt_to"] = R._month(bt["run"]["last"])
        extra["bt_line"] = bt.get("headline")
    return env.from_string(TEMPLATE).render(
        **extra, **{k: v for k, v in p.items() if not k.startswith("_")},
        style=_style(), card=card, week_end=week_end, asof_short=R.short_date(p["asof"]),
        ready_within=f"{p['settings']['ready_within'] * 100:.0f}%", parts=PARTS, steps=STEPS)
