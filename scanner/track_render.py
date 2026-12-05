"""The track-record page at /track/, styled like the breakout sheet."""
from __future__ import annotations

from jinja2 import Environment
from markupsafe import Markup

from . import render as R
from .bases_render import _style

MIN_N = 20          # below this many picks a figure is shown but marked as too few to judge
MAX_ROWS = 400

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Track record {{ asof_short }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap" rel="stylesheet">
{{ style }}
<style>
.wrap{max-width:1000px}
.top{background:var(--ink);color:var(--bg);padding:26px 0 22px}
.top a{color:inherit}
.top .when{margin:0 0 12px;font-size:.95rem;opacity:.85}
.top p.do{margin:12px 0 0;max-width:36em}
.sum td,.sum th{white-space:nowrap}
.sum td:nth-child(n+2){width:20%}
.note{margin:10px 0 0;font-size:.92rem;color:var(--muted)}
.few{color:var(--muted)}
.filters{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}
.filters button{font:500 .9rem Barlow,sans-serif;padding:6px 12px;border-radius:3px;border:1.5px solid var(--rule);
  background:var(--surface);color:var(--ink);cursor:pointer}
.filters button[aria-pressed="true"]{border-color:var(--ink);background:var(--ink);color:var(--bg)}
.filters button:focus-visible{outline:2px solid var(--trigger);outline-offset:2px}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:0 -16px;padding:0 16px}
.picks{min-width:880px;font-size:.9rem}
.picks th,.picks td{padding:7px 0 7px 12px}
.picks th:first-child,.picks td:first-child{padding-left:0;position:sticky;left:0;background:var(--surface);z-index:1}
.picks .tk{font:600 1.05rem/1.1 "Barlow Condensed","Arial Narrow",sans-serif}
.picks .tk a{text-decoration:none}
.picks small{display:block;color:var(--muted);font-size:.78rem;white-space:nowrap}
.picks td.na{color:var(--muted)}
.picks thead th{white-space:nowrap}
</style>
</head>
<body>
<div class="top"><div class="wrap">
  <p class="when"><a href="../">Daily breakout sheet</a> · <a href="../bases/">Long bases (weekly)</a> · <a href="../patterns/">Chart patterns</a> · <a href="../markets/">Markets</a> · Track record</p>
  <h1 class="verdict">Track record</h1>
  <p class="do">Every stock the sheets picked out since {{ first_long }}, measured from its close on the day it was flagged, and against the Nasdaq 100 over the same days. Updated with each evening scan, last on {{ asof_long }}.</p>
</div></div>

<div class="wrap">

{% for L in lists %}
<section>
  <h2>{{ L.label }}</h2>
  <p class="lede">{{ L.picks }} pick{{ '' if L.picks == 1 else 's' }} since {{ short_date(L.first) }}.{% if L.trig_line %} {{ L.trig_line }}{% endif %}</p>
  <div class="panel">
    <table class="sum">
      <thead><tr><th>After</th><th>Picks</th><th>Average</th><th>vs Nasdaq</th><th>Up</th></tr></thead>
      <tbody>
      {% for h in L.rows %}
        <tr class="{{ 'few' if h.few }}"><th>{{ h.label }}</th>
        {% if h.n %}
          <td>{{ h.n }}</td>
          <td class="{{ 'pos' if h.avg > 0 else 'neg' }}">{{ pct(h.avg) }}</td>
          <td class="{{ 'pos' if h.vs > 0 else 'neg' }}">{{ pct(h.vs) }}</td>
          <td>{{ "%.0f"|format(h.up) }}%</td>
        {% else %}
          <td class="na" colspan="4">not yet</td>
        {% endif %}
        </tr>
      {% endfor %}
      </tbody>
    </table>
    {% if L.any_few %}<p class="note">Greyed rows have fewer than {{ min_n }} picks: too few to judge yet.</p>{% endif %}
  </div>
</section>
{% endfor %}

<section>
  <h2>Every pick</h2>
  <p class="lede">Newest first. "Now" is the change since the flagged close; best and worst are the highest high and lowest low since. Scroll sideways for the horizons.</p>
  <div class="filters" role="group" aria-label="Show picks from">
    <button type="button" data-f="all" aria-pressed="true">All</button>
    {% for L in lists %}<button type="button" data-f="{{ L.key }}" aria-pressed="false">{{ L.label }}</button>{% endfor %}
  </div>
  <div class="panel">
    <div class="scroll">
    <table class="picks">
      <thead><tr><th>Stock</th><th>Now</th><th>vs Nasdaq</th>{% for h in horizons %}<th>{{ h.short }}</th>{% endfor %}<th>Best</th><th>Worst</th><th>Trigger</th></tr></thead>
      <tbody>
      {% for p in picks %}
        <tr data-l="{{ p.list }}">
          <td><span class="tk"><a href="{{ tv(p.ticker) }}">{{ p.ticker }}</a></span><small>{{ list_names[p.list] }}, {{ short_date(p.date) }}{% if p.score is not none %}, {{ p.score|int }}{% endif %}</small></td>
          {% if p.missing %}<td class="na" colspan="{{ 5 + horizons|length }}">no price data</td>
          {% else %}
          <td class="{{ cls(p.now) }}">{{ pct(p.now) if p.now is not none else '' }}</td>
          <td class="{{ cls(p.now_x) }}">{{ pct(p.now_x) if p.now_x is not none else '' }}</td>
          {% for h in horizons %}{% set v = p['r' ~ h.n] %}<td class="{{ cls(v) if v is not none else 'na' }}">{{ pct(v) if v is not none else '·' }}</td>{% endfor %}
          <td class="{{ cls(p.best) }}">{{ pct(p.best) if p.best is not none else '' }}</td>
          <td class="{{ cls(p.worst) }}">{{ pct(p.worst) if p.worst is not none else '' }}</td>
          <td>{{ trig(p) }}</td>
          {% endif %}
        </tr>
      {% endfor %}
      </tbody>
    </table>
    </div>
  </div>
</section>

<section>
  <div class="panel">
    <details><summary>How this is measured</summary>
      <ul>
        <li>A pick is the first time a stock appears on a list. It counts again only after 10 sessions off the daily sheet's list, or 4 weeks off the long-base page.</li>
        <li>Returns run from the close on the day it was flagged to the close that many sessions later. 2 weeks is 10 sessions, 1 month 21, 3 months 63. "vs Nasdaq" subtracts QQQ's change over the same days.</li>
        <li>This is what the stock did, not a trade result: it ignores the trigger, the stop and costs. The trigger column shows whether price reached the trigger within {{ trig_days }} sessions, and whether it then fell to the planned stop within a month.</li>
        <li>Long bases counts the breakout, ready and pullback lists of the weekly page.</li>
        <li>Picks from the same week are not independent: in a strong or weak week they rise or fall together. Read the averages with that in mind.</li>
      </ul>
    </details>
  </div>
</section>

<footer>Built {{ generated }}. Screening record, not advice.</footer>
</div>

<script>
(function () {
  var btns = document.querySelectorAll('.filters button');
  var rows = document.querySelectorAll('.picks tbody tr');
  btns.forEach(function (b) {
    b.addEventListener('click', function () {
      var f = b.getAttribute('data-f');
      btns.forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
      rows.forEach(function (r) { r.hidden = !(f === 'all' || r.getAttribute('data-l') === f); });
    });
  });
})();
</script>
</body>
</html>
"""

SHORT = {1: "1d", 3: "3d", 5: "5d", 7: "7d", 10: "2w", 21: "1m", 63: "3m"}


def _trig(p: dict) -> str:
    t = p.get("triggered")
    if t is None:
        return "" if p.get("list") not in ("ready", "bases", "ep") else "waiting"
    if not t:
        return "no"
    s = f"day {p['trig_day']}"
    if p.get("stopped"):
        s += f", stopped day {p['stop_day']}"
    return s


def page(track: dict) -> str:
    env = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    env.globals.update(
        pct=R.pct, short_date=R.short_date, trig=_trig,
        tv=lambda t: f"https://www.tradingview.com/chart/?symbol={t.replace('-', '.')}",
        cls=lambda v: "" if v is None else ("pos" if v > 0 else "neg"))
    lists = []
    for L in track["lists"]:
        rows, any_few = [], False
        for h in track["horizons"]:
            x = L["horizons"].get(str(h["n"])) or L["horizons"].get(h["n"]) or {}
            ret, vs = x.get("ret"), x.get("vs")
            if ret:
                few = ret["n"] < MIN_N
                any_few |= few
                rows.append({"label": h["label"], "n": ret["n"], "avg": ret["avg"],
                             "vs": vs["avg"] if vs else 0.0, "up": ret["up"], "few": few})
            else:
                rows.append({"label": h["label"], "n": 0})
        line = None
        if L.get("triggered"):
            tr = L["triggered"]
            line = f"{tr['pct']:.0f}% reached the trigger within {5} sessions"
            if L.get("stopped"):
                line += f", and {L['stopped']['pct']:.0f}% of those then hit the stop within a month"
            line += "."
        lists.append({**L, "rows": rows, "any_few": any_few, "trig_line": line})
    first = min((L["first"] for L in track["lists"]), default=track["asof"])
    return env.from_string(TEMPLATE).render(
        style=_style(), lists=lists, picks=track["picks"][:MAX_ROWS], min_n=MIN_N,
        horizons=[{**h, "short": SHORT.get(h["n"], str(h["n"]))} for h in track["horizons"]],
        list_names={L["key"]: L["label"] for L in track["lists"]},
        asof_short=R.short_date(track["asof"]), asof_long=R.nice_date(track["asof"]),
        first_long=R.nice_date(first).split(" ", 1)[1], generated=track["generated"], trig_days=5)
