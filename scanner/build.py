"""Run the daily scan and write the report.

    python -m scanner.build          # live data
    python -m scanner.build --demo   # invented data, for a preview without network
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import regime, screen, setups


def _log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def _arrays(bars: dict[str, pd.DataFrame], t: str):
    return tuple(bars[f][t].to_numpy(dtype=float) for f in ("Open", "High", "Low", "Close", "Volume"))


def _chart(bars: dict[str, pd.DataFrame], t: str, n: int = 70) -> dict:
    c = bars["Close"][t]
    out = {f.lower(): bars[f][t].iloc[-n:].round(4).tolist() for f in ("Open", "High", "Low", "Close", "Volume")}
    out["sma10"] = c.rolling(10).mean().iloc[-n:].round(4).tolist()
    out["sma20"] = c.rolling(20).mean().iloc[-n:].round(4).tolist()
    return out


def _pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f}%"


def _why_base(b: dict) -> list[str]:
    ma = ("Riding its rising 10-day and 20-day averages." if b["ma_stack"]
          else "Under its 10-day average but holding a rising 20-day." if b["ma_ok"]
          else "Below its 20-day average: the base is not being supported yet.")
    lows = ("higher lows" if b["higher_lows"] else "lows holding level" if b["holding"]
            else "lower lows")
    return [
        f"Ran {_pct(b['leg_gain'])} in {b['leg_days']} sessions, then a {b['base_days']}-day "
        f"base that gave back {_pct(b['retrace'])} of the move, with {lows}.",
        f"Daily range is {_pct(b['tight'])} of what it was during the run, and volume is "
        f"{_pct(b['vol_ratio'])} of its 50-day average.",
        ma,
    ]


def _base_call(b: dict, status: str) -> str:
    if status == "ready":
        return (f"Trigger is {_pct(b['pivot'] / b['close'] - 1, 1)} away "
                f"({b['dist']:.1f} daily ranges).")
    gaps = []
    if b["tight"] > 0.85:
        gaps.append("the range is still wide")
    if b["dist"] > 1.0:
        gaps.append(f"it is {b['dist']:.1f} daily ranges below the trigger")
    if not b["ma_ok"]:
        gaps.append("it is under its 20-day average")
    return "Not ready: " + " and ".join(gaps) + "." if gaps else "Close to ready."


def analyse(bars: dict[str, pd.DataFrame], meta: pd.DataFrame, cfg: dict) -> dict:
    """Everything the report shows, from price panels. Pure function of its inputs."""
    asof = bars["Close"].index[-1]
    end = len(bars["Close"]) - 1
    skip = set(C.INDEXES) | set(C.GROUPS)
    m = screen.metrics(bars, cfg, skip)
    br = screen.breadth(bars, m)
    reg = regime.assess({t: bars["Close"][t] for t in C.INDEXES}, br)
    grp = screen.groups(bars, C.GROUPS)
    info = meta.set_index("symbol").to_dict("index") if len(meta) else {}
    no_trade = set(cfg["no_trade"])
    sf = reg["size_factor"]

    def common(t: str) -> dict:
        r = m.loc[t]
        i = info.get(t, {})
        return {
            "ticker": t, "name": i.get("name", ""), "sector": i.get("sector", ""),
            "industry": i.get("industry", ""), "close": float(r["close"]),
            "chg": float(r["chg"]), "adr_pct": float(r["adr"] * 100),
            "dollar_vol": float(r["dollar_vol"]),
            "rs": None if pd.isna(r["rs"]) else float(r["rs"]),
            "p1m": None if pd.isna(r["p1m"]) else float(r["p1m"]),
            "p3m": None if pd.isna(r["p3m"]) else float(r["p3m"]),
            "_chart": _chart(bars, t),
        }

    # --- Episodic pivots: any liquid stock with a recent big gap ----------------
    eps, blocked = [], []
    e = cfg["episodic_pivot"]
    o, c = bars["Open"], bars["Close"]
    gaps = (o / c.shift(1) - 1).iloc[-(e["lookback_days"] + 1):].max()
    for t in m.index[m["liquid"] & (gaps.reindex(m.index) >= e["min_gap_pct"] / 100)]:
        try:
            ep = setups.detect_ep(*_arrays(bars, t), end, cfg)
        except Exception as err:
            _log(f"{t}: episodic pivot check failed ({err})")
            continue
        if ep is None:
            continue
        if t in no_trade:
            blocked.append(t)
            continue
        sc = setups.score_ep(ep, m.loc[t, "dollar_vol"])
        entry = ep["pivot"] * 1.001
        row = {**common(t), "setup": "ep", "status": "today" if ep["age"] == 0 else "holding",
               **sc, "grade": setups.grade(sc["score"]), "pivot": ep["pivot"],
               "plan": setups.plan(entry, ep["recent_low"], ep["adr"], cfg, max(sf, 0.5)),
               "gap_date": bars["Close"].index[end - ep["age"]].strftime("%Y-%m-%d"),
               "facts": {k: ep[k] for k in ("age", "gap", "vol_mult", "close_pos", "prior_3m",
                                            "clears_6m_high", "gap_low", "dist")}}
        when = "today" if ep["age"] == 0 else f"{ep['age']} session{'s' if ep['age'] > 1 else ''} ago"
        row["headline"] = f"Gapped up {_pct(ep['gap'])} {when} on {ep['vol_mult']:.1f}x normal volume"
        row["why"] = [
            f"Closed in the top {_pct(1 - ep['close_pos'])} of the gap day's range."
            if ep["close_pos"] >= 0.5 else
            f"Closed in the lower half of the gap day's range ({_pct(ep['close_pos'])} up from the low).",
            (f"Was down {_pct(-ep['prior_3m'])} over the three months before: a fresh move."
             if ep["prior_3m"] < 0 else
             f"Was up only {_pct(ep['prior_3m'])} in the three months before: a fresh move."
             if ep["prior_3m"] < 0.3 else
             f"Had already run {_pct(ep['prior_3m'])} in the three months before: less fresh."),
            "Cleared its six-month high." if ep["clears_6m_high"] else "Still below its six-month high.",
        ]
        below = ep["pivot"] / ep["close"] - 1
        row["call"] = ((f"Gap day, closed {_pct(below, 1)} under its high. " if ep["age"] == 0 else
                        f"Holding {_pct(below, 1)} under its high since the gap. ")
                       + "Buyable on a break of that high.")
        eps.append(row)
    ep_names = {r["ticker"] for r in eps}

    # --- Breakouts: leaders only ---------------------------------------------------
    ready, building, fired = [], [], []
    for t in m.index[m["leader"]]:
        if t in ep_names:
            continue
        arr = _arrays(bars, t)
        try:
            hit = setups.detect_breakout_today(*arr, end, cfg)
            base = None if hit else setups.detect_base(*arr, end, cfg)
        except Exception as err:
            _log(f"{t}: base check failed ({err})")
            continue
        if hit is None and base is None:
            continue
        if t in no_trade:
            blocked.append(t)
            continue
        r = m.loc[t]
        if hit:
            sc = setups.score_base(hit, r["rs"], r["dollar_vol"])
            p = setups.plan(hit["close"], hit["low_of_day"], hit["adr"], cfg, sf, fixed_stop=True)
            late = hit["extension"] > 1.0
            if late or p["stop_too_wide"]:   # no size on an entry that has already gone
                p.update(shares=0, position_pct=0.0, risk_usd=0, no_size_reason="wait for a new entry")
            row = {**common(t), "setup": "breakout", "status": "fired", **sc,
                   "grade": setups.grade(sc["score"]), "pivot": hit["pivot"], "plan": p,
                   "facts": {k: hit[k] for k in ("leg_gain", "leg_days", "base_days", "retrace",
                                                 "tight", "vol_ratio", "vol_mult", "extension",
                                                 "close_pos", "day_gain")}}
            row["headline"] = (f"Broke out of a {hit['base_days']}-day base today, "
                               f"up {_pct(hit['day_gain'], 1)} on {hit['vol_mult']:.1f}x volume")
            row["why"] = _why_base(hit)[:2] + [
                f"Closed {hit['extension']:.1f} daily ranges above the trigger, "
                f"in the top {_pct(1 - hit['close_pos'])} of the day's range."]
            row["call"] = ("Too far above the trigger to chase. Wait for it to rest on the 10-day."
                           if late else "Stop wider than one daily range: the entry has gone. Wait."
                           if p["stop_too_wide"] else
                           "Still buyable near the close, with the stop at today's low.")
            fired.append(row)
            continue
        status = setups.base_status(base)
        sc = setups.score_base(base, r["rs"], r["dollar_vol"])
        entry = base["pivot"] * 1.001
        recent_low = float(np.nanmin(arr[2][end - 2:end + 1]))
        row = {**common(t), "setup": "breakout", "status": status, **sc,
               "grade": setups.grade(sc["score"]), "pivot": base["pivot"],
               "plan": setups.plan(entry, recent_low, base["adr"], cfg, sf),
               "facts": {k: base[k] for k in ("leg_gain", "leg_days", "base_days", "retrace",
                                              "depth", "tight", "vol_ratio", "dist", "ma_stack",
                                              "higher_lows")}}
        row["headline"] = (f"{base['base_days']}-day base after a {_pct(base['leg_gain'])} run")
        row["why"] = _why_base(base)
        row["call"] = _base_call(base, status)
        (ready if status == "ready" else building).append(row)

    rep = cfg["report"]
    for lst in (ready, building, fired, eps):
        lst.sort(key=lambda r: r["score"], reverse=True)
    ready = [r for r in ready if r["score"] >= rep["min_score"]][:rep["max_ready"]]
    building = [r for r in building if r["score"] >= rep["min_score"] - 5][:rep["max_building"]]
    eps = eps[:rep["max_episodic"]]

    return {
        "asof": asof.strftime("%Y-%m-%d"),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "regime": reg, "breadth": br, "groups": grp,
        "ready": ready, "fired": fired, "episodic": eps, "building": building,
        "blocked": sorted(set(blocked)),
        "counts": {"scanned": int(m["close"].notna().sum()), "liquid": int(m["liquid"].sum()),
                   "leaders": int(m["leader"].sum())},
        "account": cfg["account"],
        "_index_chart": _chart(bars, "QQQ", 110),
    }


# ---------------------------------------------------------------------------
# History: what changed since the last run, and a log to measure the scanner by
# ---------------------------------------------------------------------------
def compare_with_previous(payload: dict, bars: dict[str, pd.DataFrame]) -> None:
    path = C.DATA / "latest.json"
    payload["followup"] = None
    payload["changes"] = None
    if not path.exists():
        return
    try:
        prev = json.loads(path.read_text())
    except Exception:
        return
    if prev.get("demo") != payload.get("demo") or prev.get("asof", "") > payload["asof"]:
        return
    if prev.get("asof") == payload["asof"]:
        # A second scan of the same session (after a settings change, say): keep what the
        # first one worked out against the session before.
        payload["followup"] = prev.get("followup")
        was_new = {r["ticker"]: r.get("new") for r in prev.get("ready", [])}
        for r in payload["ready"]:
            r["new"] = was_new.get(r["ticker"], False)
        fu = payload["followup"]
        before = _lists_from_log(fu["date"]) if fu else None
        payload["changes"] = (list_changes(before, payload, fu["date"]) if before
                              else prev.get("changes"))
        if fu and "rows" not in fu:
            # written before the per-stock follow-up existed: rebuild it from the log
            earlier = _ready_from_log(fu["date"])
            if earlier:
                fu["rows"] = followup_rows(earlier, fu["triggered"], payload, bars)
        return
    seen = {r["ticker"] for k in ("ready", "building") for r in prev.get(k, [])}
    for r in payload["ready"]:
        r["new"] = r["ticker"] not in seen
    high = bars["High"].iloc[-1]
    triggered, waiting = [], []
    for r in prev.get("ready", []):
        t = r["ticker"]
        if t in high and pd.notna(high[t]) and high[t] > r["pivot"]:
            triggered.append(t)
        else:
            waiting.append(t)
    earlier = [{"ticker": r["ticker"], "pivot": r["pivot"], "entry": r["plan"]["entry"],
                "stop": r["plan"]["stop"], "grade": r.get("grade")} for r in prev.get("ready", [])]
    payload["followup"] = {"date": prev["asof"], "triggered": triggered, "waiting": waiting,
                           "rows": followup_rows(earlier, triggered, payload, bars)}
    before = {k: [r["ticker"] for r in prev.get(k, [])] for k, _ in LIST_NAMES}
    payload["changes"] = list_changes(before, payload, prev["asof"])


LIST_NAMES = [("ready", "Ready to trigger"), ("fired", "Broke out"),
              ("episodic", "Episodic pivots"), ("building", "Still building")]


def _lists_from_log(day: str) -> dict[str, list[str]] | None:
    """Every list of an earlier session, as logged in history.csv."""
    log = C.DATA / "history.csv"
    if not log.exists():
        return None
    h = pd.read_csv(log)
    h = h[h["date"] == day]
    if not len(h):
        return None
    key = lambda r: "episodic" if r.setup == "ep" else r.status   # noqa: E731
    out: dict[str, list[str]] = {k: [] for k, _ in LIST_NAMES}
    for r in h.itertuples(index=False):
        if key(r) in out:
            out[key(r)].append(r.ticker)
    return out


def list_changes(before: dict[str, list[str]], payload: dict, day: str) -> dict:
    """Per list: how many today and the session before, what is new, what left and where to."""
    now = {k: [r["ticker"] for r in payload.get(k, [])] for k, _ in LIST_NAMES}
    where_now = {t: k for k, ts in now.items() for t in ts}
    where_before = {t: k for k, ts in before.items() for t in ts}
    lists = []
    for k, label in LIST_NAMES:
        old = set(before.get(k, []))
        new = [{"ticker": t, "from": where_before.get(t)} for t in now[k] if t not in old]
        gone = [{"ticker": t, "to": where_now.get(t)} for t in before.get(k, []) if t not in set(now[k])]
        lists.append({"key": k, "label": label, "count": len(now[k]), "before": len(old),
                      "new": new, "gone": gone})
    return {"date": day, "lists": lists}


def _ready_from_log(day: str) -> list[dict]:
    """The ready list of an earlier session, as logged in history.csv."""
    log = C.DATA / "history.csv"
    if not log.exists():
        return []
    h = pd.read_csv(log)
    h = h[(h["date"] == day) & (h["setup"] == "breakout") & (h["status"] == "ready")]
    return [{"ticker": r.ticker, "pivot": float(r.trigger), "entry": round(float(r.trigger) * 1.001, 2),
             "stop": float(r.stop), "grade": r.grade} for r in h.itertuples(index=False)]


def followup_rows(earlier: list[dict], triggered: list[str], payload: dict,
                  bars: dict[str, pd.DataFrame]) -> list[dict]:
    """For each of the previous session's ready names that traded through its trigger:
    how today went, where it sits on today's sheet, and if it has gone, why."""
    cfg = C.load()
    min_base = cfg["breakout"]["min_base_days"]
    where = {}
    for key, label in (("fired", "Broke out today"), ("ready", "Ready again"),
                       ("building", "Still building"), ("episodic", "Episodic pivot")):
        for r in payload.get(key, []):
            where.setdefault(r["ticker"], (label, r.get("pivot")))
    rows = []
    for e in earlier:
        t = e["ticker"]
        if t not in triggered or t not in bars["Close"]:
            continue
        o, h, l, c, v = (float(x) for x in (bars[f][t].iloc[-1] for f in ("Open", "High", "Low", "Close", "Volume")))
        hs = bars["High"][t].to_numpy(float)
        vs = bars["Volume"][t].to_numpy(float)
        avg_vol = float(np.nanmean(vs[-51:-1]))
        vol_mult = v / avg_vol if avg_vol else float("nan")
        pivot, entry, stop = e["pivot"], e["entry"], e["stop"]
        fill = max(entry, o)
        stopped = l <= stop
        if stopped:
            state, label = "stopped", ("Hit the stop and closed under it" if c <= stop
                                       else "Traded down to the stop")
        elif c > pivot:
            state, label = "holding", "Closed above the trigger"
        else:
            state, label = "back_under", "Closed back under the trigger"
        notes = []
        if o > entry:
            notes.append(f"Gapped over the trigger: a buy at the open filled at {o:.2f}.")
        listed = where.get(t)
        if listed:
            lab, piv = listed
            notes.append(f"On today's sheet: {lab.lower()}"
                         + (f", trigger now {piv:.2f}." if piv and lab != "Broke out today" else "."))
        else:
            if c > pivot:
                miss = []
                if c <= o:
                    miss.append("it closed below its open")
                if not vol_mult >= 1.3:
                    miss.append(f"volume was {vol_mult:.1f}x the 50-day average (a breakout needs 1.3x)")
                if miss:
                    notes.append("Not counted as a breakout today because " + " and ".join(miss) + ".")
            new_high = np.isfinite(hs[-41:-1]).any() and h >= np.nanmax(hs[-41:-1])
            if new_high:
                notes.append(f"It made a new 40-day high, so its base starts again from today; "
                             f"it returns to the sheet once a new base of {min_base}+ sessions forms.")
            else:
                notes.append("Its base no longer meets the list rules (rating, tightness or trend).")
        rows.append({"ticker": t, "grade": e.get("grade"), "trigger": round(pivot, 2), "entry": entry,
                     "stop": stop, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2),
                     "close": round(c, 2), "fill": round(fill, 2), "vs_trigger": c / pivot - 1,
                     "vs_fill": c / fill - 1, "vol_mult": vol_mult, "state": state, "label": label,
                     "listed": listed[0] if listed else None, "notes": notes})
    return rows


def save(payload: dict) -> None:
    C.DATA.mkdir(exist_ok=True)

    def plain(x):   # numpy types and NaN are not valid JSON
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, list):
            return [plain(v) for v in x]
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            x = x.item()
        if isinstance(x, float) and x != x:
            return None
        return x

    # Chart bars are kept in the file, so the page can be rebuilt from it without a download
    keep = {k: v for k, v in payload.items() if k not in ("open_check", "backtest")}
    (C.DATA / "latest.json").write_text(json.dumps(plain(keep), separators=(",", ":")))
    if payload.get("demo"):
        return
    rows = []
    for key in ("ready", "fired", "episodic", "building"):
        for r in payload[key]:
            rows.append({"date": payload["asof"], "ticker": r["ticker"], "setup": r["setup"],
                         "status": r["status"], "score": r["score"], "grade": r["grade"],
                         "regime": payload["regime"]["state"], "close": round(r["close"], 2),
                         "trigger": round(r["pivot"], 2), "stop": r["plan"]["stop"]})
    log = C.DATA / "history.csv"
    new = pd.DataFrame(rows)
    if log.exists():
        old = pd.read_csv(log)
        new = pd.concat([old[old["date"] != payload["asof"]], new], ignore_index=True)
    new.to_csv(log, index=False)


def attach_backtest(payload: dict) -> None:
    """The saved backtest summary, shown on the page next to the live lists."""
    path = C.ROOT / "backtest" / "summary.json"
    payload["backtest"] = json.loads(path.read_text()) if path.exists() else None


def attach_earnings(payload: dict) -> None:
    """Next report date for every stock shown, and the result behind each gap."""
    from datetime import date

    from . import earnings
    asof = date.fromisoformat(payload["asof"])
    main = [r for k in ("ready", "fired", "episodic") for r in payload[k]]
    try:
        cal = earnings.load(asof)
        source = "nasdaq calendar"
        if cal["health"]["earnings_days_read"] == 0:      # calendar down: ask Yahoo per stock
            y = earnings.from_yahoo([r["ticker"] for r in main], asof)
            cal["upcoming"], cal["recent"] = y["upcoming"], y["recent"]
            source = "yahoo" if (y["upcoming"] or y["recent"]) else "none"
    except Exception as err:                              # never let this stop the scan
        _log(f"earnings lookup failed ({err})")
        cal, source = {"upcoming": {}, "recent": {}, "health": {}}, "none"
    for r in main + payload["building"]:
        r["earnings"] = cal["upcoming"].get(r["ticker"])
    found = 0
    for r in payload["episodic"]:
        cat = earnings.catalyst(cal["recent"], r["ticker"], r["gap_date"])
        r["catalyst"] = cat
        found += cat is not None
        r["catalyst_text"] = (earnings.describe(cat) if cat else
                              "No earnings report on the gap day: check the news for the cause."
                              if source != "none" else
                              "Earnings data was not available: check what caused the gap.")
    payload["health"].update(cal["health"], earnings_source=source, gaps_on_earnings=found)


def attach_open_check(payload: dict) -> None:
    """Show the after-open check while it still belongs to this sheet."""
    path = C.DATA / "open_check.json"
    payload.pop("open_check", None)
    if path.exists():
        try:
            chk = json.loads(path.read_text())
        except Exception:
            return
        if chk.get("for_asof") == payload["asof"]:
            payload["open_check"] = chk


def run(demo: bool = False) -> dict:
    cfg = C.load()
    health = {}
    if demo:
        from . import demo as D
        bars, meta = D.make()
        source = "invented demo data"
    else:
        from . import fetch, universe
        u = cfg["universe"]
        meta, source = universe.load(C.DATA / "universe.json", u["min_price"], u["min_dollar_volume"])
        from . import track
        tickers = list(C.INDEXES) + list(C.GROUPS) + meta["symbol"].tolist()
        # past picks too, so the track record can follow stocks that have since dropped
        # out of the price and volume filters
        tickers += [t for t in track.tickers(track.load_logs()) if t not in set(tickers)]
        bars, health = fetch.fetch_bars(tickers, C.HISTORY_DAYS)
        if not bars or "QQQ" not in bars["Close"]:
            raise RuntimeError("Price download failed: no data for QQQ. Nothing was published.")
        if health["received"] < 0.6 * health["requested"]:
            raise RuntimeError(f"Price download too thin ({health['received']} of "
                               f"{health['requested']} tickers). Nothing was published.")
        bars = fetch.align(bars)

    payload = analyse(bars, meta, cfg)
    payload["demo"] = demo
    payload["health"] = {"stock_list": source, **health}

    if not demo:
        attach_earnings(payload)

    compare_with_previous(payload, bars)
    attach_open_check(payload)
    attach_backtest(payload)

    from . import render
    C.SITE.mkdir(exist_ok=True)
    (C.SITE / "index.html").write_text(render.page(payload), encoding="utf-8")
    if not demo:                 # a preview on invented data never replaces the saved scan
        save(payload)
        # the track record is measured after today's picks are logged, so they appear at once
        from . import track
        try:
            rec = track.build(bars, payload["asof"])
            track.save(rec)
            track.write_page(rec)
        except Exception as err:     # never let the track record stop the sheet
            _log(f"track record failed ({err})")
            track.write_page()
    _log(f"{payload['asof']}: regime {payload['regime']['state']}, {len(payload['ready'])} ready, "
         f"{len(payload['fired'])} fired, {len(payload['episodic'])} episodic pivots, "
         f"{len(payload['building'])} building")
    return payload


def rerender() -> None:
    """Rebuild the page from the last saved scan (no download)."""
    from . import render
    payload = json.loads((C.DATA / "latest.json").read_text())
    attach_open_check(payload)
    attach_backtest(payload)
    C.SITE.mkdir(exist_ok=True)
    (C.SITE / "index.html").write_text(render.page(payload), encoding="utf-8")
    from . import track
    track.write_page()
    _log(f"page rebuilt from the {payload['asof']} scan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use invented data (no network)")
    ap.add_argument("--render", action="store_true", help="rebuild the page from data/latest.json")
    args = ap.parse_args()
    rerender() if args.render else run(args.demo)
