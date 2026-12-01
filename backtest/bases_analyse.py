"""Summarise a long-base backtest run.

    python -m backtest.bases_analyse bt_bases      # writes summary.json and summary.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {"A": "Early (30-week reclaim)", "B": "Pivot (buy stop at trigger)",
         "B2": "Chase (next open after breakout week)", "C": "First pullback to 10-week"}


def stats(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"n": 0}
    r, ret = df["r"], df["ret"]
    return {
        "n": int(len(df)),
        "win": round(float((ret > 0).mean() * 100), 1),
        "avg_r": round(float(r.mean()), 3),
        "se_r": round(float(r.std(ddof=1) / np.sqrt(len(r))), 3) if len(r) > 1 else None,
        "med_r": round(float(r.median()), 3),
        "avg_ret": round(float(ret.mean() * 100), 2),
        "med_ret": round(float(ret.median() * 100), 2),
        "avg_weeks": round(float(df["weeks"].mean()), 1),
        "risk_pct": round(float(df["risk_pct"].median()), 1),
        "pct_50": round(float((ret >= 0.5).mean() * 100), 1),
        "pct_100": round(float((ret >= 1.0).mean() * 100), 1),
        "share_of_gain_top10": (round(float(ret.nlargest(max(1, len(ret) // 10)).sum() / ret[ret > 0].sum() * 100), 0)
                                if (ret > 0).any() else None),
    }


def split(df: pd.DataFrame, col: str, bins=None, labels=None) -> list[dict]:
    out = []
    if bins is not None:
        cut = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
        for lab in labels:
            out.append({"band": str(lab), **stats(df[cut == lab])})
    else:
        for k, g in df.groupby(col):
            out.append({"band": str(k), **stats(g)})
    return out


def sig_stats(s: pd.DataFrame) -> dict:
    if len(s) == 0:
        return {"n": 0}
    out = {"n": int(len(s))}
    for hz in (13, 26, 52):
        x = s[f"ex{hz}"].dropna()
        f = s[f"fwd{hz}"].dropna()
        out[f"fwd{hz}"] = round(float(f.mean() * 100), 1) if len(f) else None
        out[f"med_fwd{hz}"] = round(float(f.median() * 100), 1) if len(f) else None
        out[f"ex{hz}"] = round(float(x.mean() * 100), 1) if len(x) else None
        out[f"beat{hz}"] = round(float((x > 0).mean() * 100), 1) if len(x) else None
    return out


def analyse(d: Path) -> dict:
    tr = pd.read_csv(d / "trades.csv")
    sg = pd.read_csv(d / "signals.csv")
    run = json.loads((d / "run.json").read_text())
    tr["half"] = np.where(tr["entry_date"] < "2018-01-01", "2009-2017", "2018-2026")
    res = {"run": {k: run[k] for k in ("weeks", "tickers", "first", "last")}, "entries": {}}
    for k, name in NAMES.items():
        g = tr[tr["entry_kind"] == k]
        if len(g) == 0:
            continue
        res["entries"][k] = {
            "name": name, "all": stats(g),
            "by_regime": split(g, "regime"), "by_kind": split(g, "kind"),
            "by_half": split(g, "half"), "by_year": split(g, "year"),
            "by_score": split(g, "score", [0, 55, 65, 75, 100], ["<55", "55-64", "65-74", "75+"]),
            "by_updown": split(g, "updown", [0, 1.0, 1.3, 1.6, 99], ["<1.0", "1.0-1.3", "1.3-1.6", "1.6+"]),
            "by_rs": split(g, "rs_hi", [0, 0.9, 0.97, 9], ["<0.90", "0.90-0.97", "0.97+"]),
            "by_bigup": split(g.assign(bu=g["big_up"].clip(upper=3)), "bu"),
            "by_tight": split(g, "tight", [0, 0.7, 1.0, 99], ["<0.7", "0.7-1.0", "1.0+"]),
            "by_base": split(g, "base_weeks", [0, 52, 104, 999], ["26-52w", "52-104w", "104w+"]),
            "by_slope": split(g, "ma40_slope", [-9, 0, 0.05, 9], ["falling", "0-5%", "5%+"]),
            "by_vol": split(g, "wrange", [0, 0.06, 0.10, 0.15, 9], ["<6%", "6-10%", "10-15%", "15%+"]),
            "by_price": split(g, "close", [0, 10, 30, 100, 1e9], ["<$10", "$10-30", "$30-100", "$100+"]),
            "by_why": split(g, "why"),
            "ambiguous_pct": round(float(g["ambiguous"].mean() * 100), 1),
            "capped_pct": round(float(g["stop_capped"].mean() * 100), 1),
        }
    first = sg[sg["first"]]
    res["signals"] = {st: {"all": sig_stats(g), "up": sig_stats(g[g["regime"] == "up"]),
                           "down": sig_stats(g[g["regime"] == "down"])}
                      for st, g in first.groupby("state")}
    return res


def _row(lab, s):
    if not s.get("n"):
        return f"| {lab} | 0 | | | | | | | |"
    return (f"| {lab} | {s['n']} | {s['win']}% | {s['avg_r']:+.2f}R (±{s['se_r'] or 0:.2f}) | "
            f"{s['avg_ret']:+.1f}% | {s['med_ret']:+.1f}% | {s['avg_weeks']} | {s['pct_100']}% | {s['risk_pct']}% |")


def markdown(res: dict) -> str:
    L = [f"# Long-base backtest, {res['run']['first']} to {res['run']['last']}",
         f"{res['run']['tickers']} tickers, {res['run']['weeks']} weeks.", ""]
    H = "| | Trades | Winners | Avg R (±se) | Avg % | Median % | Weeks | ≥+100% | Median stop |\n|---|---|---|---|---|---|---|---|---|"
    for k, x in res["entries"].items():
        L += [f"## {k}: {x['name']}", H, _row("All", x["all"])]
        for key in ("by_regime", "by_kind", "by_half", "by_score", "by_updown", "by_rs", "by_bigup",
                    "by_tight", "by_base", "by_slope", "by_vol", "by_price", "by_why", "by_year"):
            L.append(f"| **{key[3:]}** | | | | | | | | |")
            L += [_row(b["band"], b) for b in x[key]]
        L += [f"Ambiguous entry weeks: {x['ambiguous_pct']}%. Stops pulled in to the cap: {x['capped_pct']}%.", ""]
    L += ["## Signals: forward return and excess over the median stock (first week of each signal)",
          "| Signal | Regime | n | 13w | 26w | 52w | Excess 13w | 26w | 52w | Beat median 26w |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for st, x in res["signals"].items():
        for reg in ("all", "up", "down"):
            s = x[reg]
            if s.get("n"):
                L.append(f"| {st} | {reg} | {s['n']} | {s['fwd13']}% | {s['fwd26']}% | {s['fwd52']}% | "
                         f"{s['ex13']}% | {s['ex26']}% | {s['ex52']}% | {s['beat26']}% |")
    return "\n".join(L)


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "bt_bases")
    res = analyse(d)
    (d / "summary.json").write_text(json.dumps(res, indent=1))
    (d / "summary.md").write_text(markdown(res))
    print(markdown(res))
