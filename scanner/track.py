"""Track record: what happened to every stock the sheets picked out.

A pick is the first time a stock appears on a list. It counts again only after it has
been off that list for a while (10 sessions for the daily sheet, 4 weeks for the
long-base page), so a stock that sits on the ready list for a week is one pick, not five.

Each pick is measured from its close on the day it was flagged (the price you saw when
you read the sheet) to the close 1, 3, 5, 7, 10, 21 and 63 sessions later, and against
the Nasdaq 100 (QQQ) over the same days. For lists with a trigger it also records
whether price reached the trigger within 5 sessions and whether it then fell to the
planned stop within 21 sessions.

Prices come from the evening scan's own download, so nothing extra is fetched.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

HORIZONS = [(1, "1 day"), (3, "3 days"), (5, "5 days"), (7, "7 days"),
            (10, "2 weeks"), (21, "1 month"), (63, "3 months")]
TRIGGER_DAYS = 5
STOP_DAYS = 21

# list key -> (label, which log it comes from, rows that belong to it, gap before a repeat counts)
LISTS = {
    "ready": ("Ready to trigger", "daily", lambda h: (h["setup"] == "breakout") & (h["status"] == "ready"), 10),
    "fired": ("Broke out", "daily", lambda h: (h["setup"] == "breakout") & (h["status"] == "fired"), 10),
    "ep": ("Episodic pivots", "daily", lambda h: h["setup"] == "ep", 10),
    "building": ("Still building", "daily", lambda h: (h["setup"] == "breakout") & (h["status"] == "building"), 10),
    "bases": ("Long bases", "bases", lambda h: h["state"].isin(["breakout", "ready", "pullback"]), 20),
}


def _log(msg: str) -> None:
    print(f"[track] {msg}", flush=True)


def load_logs(data: Path | None = None) -> dict[str, pd.DataFrame]:
    data = data or C.DATA
    out = {}
    for name, file in (("daily", "history.csv"), ("bases", "bases_history.csv")):
        p = data / file
        out[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    return out


def tickers(logs: dict[str, pd.DataFrame]) -> list[str]:
    """Every stock ever picked, so the evening download includes them."""
    s = set()
    for df in logs.values():
        if len(df):
            s |= set(df["ticker"].astype(str))
    return sorted(s)


def picks(logs: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """First appearances, one row per pick."""
    rows = []
    pos_of = {d: i for i, d in enumerate(sessions)}

    def pos(day: str) -> int | None:
        d = pd.Timestamp(day)
        if d in pos_of:
            return pos_of[d]
        i = sessions.searchsorted(d, side="right") - 1      # a date with no session: the one before
        return int(i) if i >= 0 else None

    for key, (label, src, keep, gap) in LISTS.items():
        h = logs.get(src)
        if h is None or not len(h):
            continue
        h = h[keep(h)].copy()
        if src == "bases":
            # The weekly log labels a week by its Monday. Measure from the close the scan
            # could first be acted on: the session it was published after, or at the
            # earliest the Friday that ended the week.
            week_end = (pd.to_datetime(h["date"]) + pd.Timedelta(days=4)).dt.strftime("%Y-%m-%d")
            found = h["found"] if "found" in h else pd.Series(None, index=h.index, dtype=object)
            h["date"] = [max(f, w) if isinstance(f, str) and f else w for f, w in zip(found, week_end)]
        h["p"] = h["date"].map(pos)
        h = h.dropna(subset=["p"]).sort_values(["ticker", "p"])
        last_seen: dict[str, int] = {}
        for r in h.itertuples(index=False):
            p, t = int(r.p), r.ticker
            prev = last_seen.get(t)
            last_seen[t] = p
            if prev is not None and p - prev <= gap:
                continue
            rows.append({"list": key, "ticker": t, "date": r.date, "p": p,
                         "score": getattr(r, "score", np.nan),
                         "status": getattr(r, "status", getattr(r, "state", "")),
                         "trigger": getattr(r, "trigger", np.nan), "stop": getattr(r, "stop", np.nan),
                         "logged_close": getattr(r, "close", np.nan)})
    return pd.DataFrame(rows)


def measure(pk: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Returns at each horizon, against QQQ, plus trigger and stop outcomes."""
    if not len(pk):
        return pk
    C_, H, L, O = bars["Close"], bars["High"], bars["Low"], bars["Open"]
    q = C_["QQQ"].to_numpy(float)
    last = len(C_) - 1
    out = []
    for r in pk.to_dict("records"):
        t, p = r["ticker"], r["p"]
        r["sessions"] = last - p
        if t not in C_ or not np.isfinite(C_[t].iloc[p]):
            r["missing"] = True
            out.append(r)
            continue
        c, h, l, o = (x[t].to_numpy(float) for x in (C_, H, L, O))
        # The scan's prices are split-adjusted; take the base price from them, not the log,
        # so a later split cannot show up as a crash.
        base = c[p]
        r["base"] = base
        for n, _ in HORIZONS:
            if p + n <= last and np.isfinite(c[p + n]):
                r[f"r{n}"] = c[p + n] / base - 1
                r[f"x{n}"] = r[f"r{n}"] - (q[p + n] / q[p] - 1)
        k = last
        while k > p and not np.isfinite(c[k]):
            k -= 1
        r["now"] = c[k] / base - 1
        r["now_x"] = r["now"] - (q[k] / q[p] - 1)
        span = slice(p + 1, k + 1)
        if k > p:
            r["best"] = np.nanmax(h[span]) / base - 1
            r["worst"] = np.nanmin(l[span]) / base - 1
        # Trigger and stop, scaled to today's split-adjusted prices
        trig, stop = r.get("trigger"), r.get("stop")
        scale = base / r["logged_close"] if r.get("logged_close") and np.isfinite(r["logged_close"]) else 1.0
        if np.isfinite(trig if trig is not None else np.nan) and r["list"] in ("ready", "bases", "ep"):
            trig, stop = trig * scale, (stop * scale if stop is not None and np.isfinite(stop) else np.nan)
            hit = next((d for d in range(p + 1, min(last, p + TRIGGER_DAYS) + 1)
                        if np.isfinite(h[d]) and h[d] >= trig), None)
            if hit is not None:
                entry = max(trig, o[hit]) if np.isfinite(o[hit]) else trig
                r["triggered"] = True
                r["trig_day"] = hit - p
                r["since_trigger"] = c[k] / entry - 1
                if np.isfinite(stop):
                    stopped = next((d for d in range(hit, min(last, hit + STOP_DAYS) + 1)
                                    if np.isfinite(l[d]) and l[d] <= stop and not (d == hit and c[d] >= entry)),
                                   None)
                    r["stopped"] = stopped is not None
                    r["stop_day"] = None if stopped is None else stopped - p
            elif p + TRIGGER_DAYS <= last:
                r["triggered"] = False
        out.append(r)
    return pd.DataFrame(out)


def _stat(s: pd.Series) -> dict | None:
    s = s.dropna()
    if not len(s):
        return None
    return {"n": int(len(s)), "avg": float(s.mean()), "median": float(s.median()),
            "up": float((s > 0).mean() * 100)}


def summarise(m: pd.DataFrame, sessions: pd.DatetimeIndex) -> dict:
    lists = []
    for key, (label, *_rest) in LISTS.items():
        g = m[(m["list"] == key)] if len(m) else m
        if not len(g):
            continue
        g = g[~g.get("missing", pd.Series(False, index=g.index)).fillna(False).astype(bool)]
        row = {"key": key, "label": label, "picks": int(len(g)),
               "first": g["date"].min(), "horizons": {}}
        for n, _ in HORIZONS:
            if f"r{n}" in g:
                row["horizons"][str(n)] = {"ret": _stat(g[f"r{n}"]), "vs": _stat(g[f"x{n}"])}
        if "triggered" in g and key in ("ready", "bases", "ep"):
            t = g["triggered"].dropna()
            if len(t):
                row["triggered"] = {"n": int(len(t)), "pct": float(t.astype(bool).mean() * 100)}
                done = g[g["triggered"] == True]  # noqa: E712
                if "stopped" in done and done["stopped"].notna().any():
                    st = done["stopped"].dropna()
                    row["stopped"] = {"n": int(len(st)), "pct": float(st.astype(bool).mean() * 100)}
        lists.append(row)
    return {"lists": lists}


def build(bars: dict[str, pd.DataFrame], asof: str, data: Path | None = None) -> dict:
    logs = load_logs(data)
    sessions = bars["Close"].index
    pk = picks(logs, sessions)
    m = measure(pk, bars)
    track = {"asof": asof, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
             "horizons": [{"n": n, "label": lab} for n, lab in HORIZONS],
             **summarise(m, sessions), "picks": []}
    if len(m):
        m = m.sort_values(["p", "list", "score"], ascending=[False, True, False])
        cols = ["list", "ticker", "date", "score", "status", "sessions", "base", "now", "now_x",
                "best", "worst", "triggered", "trig_day", "since_trigger", "stopped", "stop_day",
                "missing"] + [f"r{n}" for n, _ in HORIZONS] + [f"x{n}" for n, _ in HORIZONS]
        for r in m.to_dict("records"):
            row = {}
            for k in cols:
                v = r.get(k)
                if isinstance(v, (np.floating, float)):
                    v = None if not np.isfinite(v) else round(float(v), 5)
                elif isinstance(v, (np.integer,)):
                    v = int(v)
                elif isinstance(v, (np.bool_,)):
                    v = bool(v)
                elif v is not None and not isinstance(v, (str, int, bool)) and pd.isna(v):
                    v = None
                row[k] = v
            track["picks"].append(row)
    n = len(track["picks"])
    _log(f"{n} picks tracked since {min((p['date'] for p in track['picks']), default='-')}")
    return track


def save(track: dict, data: Path | None = None) -> None:
    (data or C.DATA).mkdir(exist_ok=True)
    ((data or C.DATA) / "track.json").write_text(json.dumps(track, separators=(",", ":")))


def write_page(track: dict | None = None) -> None:
    """Write site/track/index.html from the given record or the saved one."""
    from . import track_render
    if track is None:
        p = C.DATA / "track.json"
        if not p.exists():
            return
        track = json.loads(p.read_text())
    out = C.SITE / "track"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(track_render.page(track), encoding="utf-8")
