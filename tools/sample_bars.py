"""Download daily bars for a sample of tickers to sample/bars.csv.gz (a tuning aid).

    python -m tools.sample_bars --n 400 --out sample
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from scanner import fetch

# Tech Charts' US watchlist, 28 Nov 2026, as reference cases
REFERENCE = ["GFF", "NOMD", "SKWD", "BFH", "HNI", "SOLS", "BF-A", "FWRG", "FSS", "BWMX", "SPY", "QQQ"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="sample")
    args = ap.parse_args()
    uni = [r["symbol"] for r in json.loads(Path("data/universe.json").read_text())]
    random.seed(7)
    pick = REFERENCE + random.sample([t for t in uni if t not in REFERENCE], args.n)
    bars, health = fetch.fetch_bars(pick, days=365 * 6)
    print(health)
    long = pd.concat({f: df.stack() for f, df in bars.items()}, axis=1)
    long.index.names = ["date", "ticker"]
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    long.reset_index().to_csv(out / "bars.csv.gz", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
