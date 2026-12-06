"""Summarise the RSI divergence backtest.

    python -m backtest.rsi_analyse bt_rsi      -> summary.md, summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _m(x):
    x = pd.Series(x).dropna()
    return (round(float(x.mean()), 4), round(float(x.std(ddof=1) / np.sqrt(len(x))), 4)) if len(x) > 1 else (None, None)


def div_stats(g: pd.DataFrame, years: float) -> dict:
    if not len(g):
        return {"n": 0}
    sign = np.where(g["side"] == "bull", 1, -1)
    x20 = g["x20"] * sign            # in the direction of the signal
    f20 = g["f20"] * sign
    half = g["date"].sort_values().iloc[len(g) // 2]
    rc, rc_se = _m(g["r_confirm"])
    rt, rt_se = _m(g["r_trigger"])
    return {
        "n": int(len(g)), "per_year": round(len(g) / years),
        "f20": round(float(f20.mean() * 100), 2), "x20": round(float(x20.mean() * 100), 2),
        "x20_se": round(float(x20.std(ddof=1) / np.sqrt(len(x20)) * 100), 2),
        "x20_win": round(float((x20 > 0).mean() * 100), 1),
        "x60": round(float((g["x60"] * sign).mean() * 100), 2),
        "r_confirm": rc, "r_confirm_se": rc_se,
        "triggered": round(float(g["r_trigger"].notna().mean() * 100), 1),
        "r_trigger": rt, "r_trigger_se": rt_se,
        "x20_halves": [round(float((g.loc[g["date"] < half, "x20"] * sign[g["date"] < half]).mean() * 100), 2),
                       round(float((g.loc[g["date"] >= half, "x20"] * sign[g["date"] >= half]).mean() * 100), 2)],
    }


def bo_stats(g: pd.DataFrame) -> dict:
    if not len(g):
        return {"n": 0}
    r = g["r_neg"].dropna()
    half = g["date"].sort_values().iloc[len(g) // 2]
    return {"n": int(len(g)), "target": round(float((g["status"] == "target").mean() * 100), 1),
            "avg_r": round(float(r.mean()), 3), "se": round(float(r.std(ddof=1) / np.sqrt(len(r))), 3) if len(r) > 1 else None,
            "halves": [round(float(g.loc[g["date"] < half, "r_neg"].mean()), 3),
                       round(float(g.loc[g["date"] >= half, "r_neg"].mean()), 3)]}


def main(folder: str) -> None:
    f = Path(folder)
    run = json.loads((f / "run.json").read_text())
    d = pd.read_csv(f / "divergences.csv", dtype={"date": str}, low_memory=False)
    base = pd.read_csv(f / "baseline.csv", dtype={"date": str})
    for df in (d, base):
        for col in ("above200", "spy_up"):
            df[col] = df[col].astype(str) == "True"
    years = (pd.Timestamp(d["date"].max()) - pd.Timestamp(d["date"].min())).days / 365.25
    S = {"run": run, "baseline": {}, "div": {}, "breakouts": {}}
    for lab, g in (("all", base), ("above200", base[base["above200"]]), ("below200", base[~base["above200"]])):
        S["baseline"][lab] = {"x20": round(float(g["x20"].mean() * 100), 2), "x20_win": round(float((g["x20"] > 0).mean() * 100), 1),
                              "f20": round(float(g["f20"].mean() * 100), 2)}
    md = [f"# RSI divergence backtest\n\n{run}\n",
          "x20 = 20-session return minus the S&P 500's, in the signal's direction (shorts flipped). "
          "R = stop on a close beyond the divergence point, exit after 20 sessions, 0.3% costs.\n",
          f"Baseline (any liquid stock, every 21st session): {S['baseline']}\n"]
    for side in ("bull", "bear"):
        for kind in ("regular", "hidden"):
            g = d[(d["side"] == side) & (d["kind"] == kind)]
            key = f"{side}_{kind}"
            s = {"all": div_stats(g, years)}
            s["stock_above200"] = div_stats(g[g["above200"]], years)
            s["stock_below200"] = div_stats(g[~g["above200"]], years)
            s["market_up"] = div_stats(g[g["spy_up"]], years)
            s["market_down"] = div_stats(g[~g["spy_up"]], years)
            s["leader"] = div_stats(g[g["rs126"] > 0], years)
            s["laggard"] = div_stats(g[g["rs126"] <= 0], years)
            if kind == "regular":
                z = g["r1"]
                s["deep"] = div_stats(g[(z < 30) if side == "bull" else (z > 70)], years)
                s["moderate"] = div_stats(g[~((z < 30) if side == "bull" else (z > 70))], years)
            s["wide_gap"] = div_stats(g[g["gap"] >= 25], years)
            s["narrow_gap"] = div_stats(g[g["gap"] < 25], years)
            S["div"][key] = s
            md.append(f"\n## {key}\n\n| Slice | n | /yr | x20 % | ±se | win % | x60 % | R confirm | R trigger | triggered % | x20 halves |\n|---|---|---|---|---|---|---|---|---|---|---|")
            for lab, v in s.items():
                if v.get("n"):
                    md.append(f"| {lab} | {v['n']} | {v['per_year']} | {v['x20']} | {v['x20_se']} | {v['x20_win']} | {v['x60']} | "
                              f"{v['r_confirm']} | {v['r_trigger']} | {v['triggered']} | {v['x20_halves']} |")
    bp = f / "breakouts_rsi.csv"
    if bp.exists():
        b = pd.read_csv(bp, dtype={"date": str}, low_memory=False)
        for col in ("above200", "spy_up", "div_in_reg", "div_in_hid", "div_against"):
            b[col] = b[col].astype(str) == "True"
        ga = (b["days_pattern"] >= 126) & b["above200"] & b["spy_up"] & (b["rs126"] > 0) & (b["dvol"] >= 2e7)
        gb = (b["days_pattern"] >= 126) & b["above200"] & ~b["spy_up"] & (b["rs126"] > 0) & (b["dvol"] >= 2e7)
        bands = pd.cut(b["rsi_at"], [0, 60, 70, 80, 101], labels=["under 60", "60-70", "70-80", "80+"])
        for side in ("bull", "bear"):
            for lab, sel in (("all", b["side"] == side), ("grade_a", (b["side"] == side) & ga), ("grade_b", (b["side"] == side) & gb)):
                if side == "bear" and lab != "all":
                    continue
                g = b[sel]
                gbands = bands[sel]
                s = {"all": bo_stats(g),
                     "div_in_pattern": bo_stats(g[g["div_in_reg"]]), "no_div_in_pattern": bo_stats(g[~g["div_in_reg"]]),
                     "hidden_in_pattern": bo_stats(g[g["div_in_hid"]]),
                     "counter_div": bo_stats(g[g["div_against"]]), "no_counter_div": bo_stats(g[~g["div_against"]])}
                for band in ["under 60", "60-70", "70-80", "80+"]:
                    s[f"rsi {band}"] = bo_stats(g[gbands == band])
                S["breakouts"][f"{side}_{lab}"] = s
                md.append(f"\n## Pattern breakouts: {side} {lab}\n\n| Slice | n | target % | avg R | ±se | halves |\n|---|---|---|---|---|---|")
                for k, v in s.items():
                    if v.get("n"):
                        md.append(f"| {k} | {v['n']} | {v['target']} | {v['avg_r']} | {v['se']} | {v['halves']} |")
    (f / "summary.md").write_text("\n".join(md))
    (f / "summary.json").write_text(json.dumps(S, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bt_rsi")
