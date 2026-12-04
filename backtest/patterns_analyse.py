"""Summarise a chart-pattern backtest: success ratio (target vs negation), R and % by
pattern, length, trend, volume and year.

    python -m backtest.patterns_analyse bt_patterns
writes summary.md and summary.json in that folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def stats(g: pd.DataFrame) -> dict:
    n = len(g)
    if n == 0:
        return {"n": 0}
    st = g["status"]
    r = g["r_neg"].dropna()
    rl = g["r_lfd"].dropna()
    se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else float("nan")
    return {
        "n": int(n),
        "target": round(float((st == "target").mean() * 100), 1),
        "negated": round(float((st == "negated").mean() * 100), 1),
        "expired": round(float((st == "expired").mean() * 100), 1),
        "type1": round(float((g["type"] == 1).mean() * 100), 1),
        "avg_r": round(float(r.mean()), 3) if len(r) else None,
        "se_r": round(se, 3) if np.isfinite(se) else None,
        "avg_r_lfd": round(float(rl.mean()), 3) if len(rl) else None,
        "avg_ret": round(float(g["ret"].mean() * 100), 2),
        "med_ret": round(float(g["ret"].median() * 100), 2),
        "days": int(g["days"].median()),
    }


def table(df: pd.DataFrame, by, order=None) -> list[dict]:
    out = []
    keys = order if order is not None else sorted(df[by].dropna().unique(), key=str)
    for k in keys:
        g = df[df[by] == k]
        if len(g):
            out.append({"band": str(k), **stats(g)})
    return out


def grade_a(d: pd.DataFrame) -> pd.Series:
    """The page's grade A: pattern of 6 months+, stock and S&P 500 above their 200-day EMA,
    stock ahead of the S&P 500 over 6 months, $20m a day."""
    return ((d["days_pattern"] >= 126) & (d["trend"] == "both with it") & (d["rs126"] > 0)
            & (d["dvol"] >= 2e7))


def bands(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["length"] = pd.cut(df["days_pattern"], [0, 65, 130, 260, 600],
                          labels=["2-3 months", "3-6 months", "6-12 months", "12-24 months"])
    df["volume"] = pd.cut(df["vol_mult"], [0, 1, 1.5, 2.5, 1e9],
                          labels=["under 1x", "1-1.5x", "1.5-2.5x", "2.5x+"])
    df["tests_band"] = pd.cut(df["tests"], [0, 2, 3, 4, 99], labels=["2", "3", "4", "5+"])
    df["height_band"] = pd.cut(df["height"], [0, 0.15, 0.25, 0.4, 1],
                               labels=["under 15%", "15-25%", "25-40%", "40%+"])
    df["rs_band"] = pd.cut(df["rs126"], [-9, -0.2, 0, 0.2, 99],
                           labels=["lagging 20%+", "lagging", "leading", "leading 20%+"])
    df["trend"] = np.where(df["spy_up"] & df["above200"], "both with it",
                           np.where(df["spy_up"] | df["above200"], "one with it", "both against"))
    df["year"] = df["date"].str[:4]
    df["dvol_band"] = pd.cut(df["dvol"], [0, 2e7, 1e8, 1e18], labels=["$5-20m", "$20-100m", "$100m+"])
    return df


def main(folder: str) -> None:
    f = Path(folder)
    df = pd.read_csv(f / "breakouts.csv", dtype={"date": str, "found": str}, low_memory=False)
    for col in ("above200", "spy_up"):
        df[col] = df[col].astype(str) == "True"
    run = json.loads((f / "run.json").read_text()) if (f / "run.json").exists() else {}
    closed = bands(df[df["status"] != "open"])
    summ = {"run": run, "sides": {}}
    md = [f"# Chart-pattern backtest\n\n{run}\n",
          "Success = price target reached before a daily close through the negation level "
          "(the Tech Charts Breakouts scoring). R = stop at negation, exit at target, "
          "entry at the confirmation close, 0.3% costs.\n"]
    for side in ("bull", "bear"):
        d = closed[closed["side"] == side]
        if not len(d):
            continue
        s = {"all": stats(d)}
        for key, col, order in (
                ("pattern", "name", None), ("length", "length", None), ("trend", "trend",
                ["both with it", "one with it", "both against"]),
                ("volume", "volume", None), ("tests", "tests_band", None),
                ("height", "height_band", None), ("rs", "rs_band", None),
                ("liquidity", "dvol_band", None), ("year", "year", None),
                ("type", "type", [1.0, 2.0, 3.0])):
            if order is None and hasattr(d[col], "cat"):
                order = list(d[col].cat.categories)
            s[key] = table(d, col, order)
        # the combination the page uses for its "best" filter
        good = d[(d["trend"] == "both with it")]
        s["with_trend"] = stats(good)
        if side == "bull":
            ga = d[grade_a(d)]
            s["grade_a"] = stats(ga)
            s["grade_a_pattern"] = table(ga, "name")
            gh = ga["date"].sort_values().iloc[len(ga) // 2] if len(ga) else ""
            s["grade_a_halves"] = [stats(ga[ga["date"] < gh]), stats(ga[ga["date"] >= gh])]
            s["grade_a_year"] = table(ga, "year")
        half = d["date"].sort_values().iloc[len(d) // 2]
        s["first_half"] = stats(d[d["date"] < half])
        s["second_half"] = stats(d[d["date"] >= half])
        summ["sides"][side] = s
        md.append(f"\n## {'Breakouts (long)' if side == 'bull' else 'Breakdowns (short)'}\n")
        if "grade_a" in s:
            md.append(f"Grade A: {s['grade_a']}\n\nGrade A halves: {s['grade_a_halves']}\n")
        md.append(f"All: {s['all']}\n\nWith the trend (market and stock on the right side of "
                  f"their 200-day EMA): {s['with_trend']}\n\nFirst half: {s['first_half']}\n\n"
                  f"Second half: {s['second_half']}\n")
        for key in ("pattern", "length", "trend", "volume", "tests", "height", "rs",
                    "liquidity", "type", "year"):
            md.append(f"\n### By {key}\n\n| Band | n | Target % | Negated % | Type 1 % | Avg R | Avg R (LFD stop) | Avg % | Median % | Days |\n|---|---|---|---|---|---|---|---|---|---|")
            for r in s[key]:
                md.append(f"| {r['band']} | {r['n']} | {r.get('target')} | {r.get('negated')} | "
                          f"{r.get('type1')} | {r.get('avg_r')} | {r.get('avg_r_lfd')} | "
                          f"{r.get('avg_ret')} | {r.get('med_ret')} | {r.get('days')} |")
    (f / "summary.md").write_text("\n".join(md))
    (f / "summary.json").write_text(json.dumps(summ, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bt_patterns")
