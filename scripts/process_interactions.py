#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from phagenius.interactions import process_interaction_data, balance_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean and balance interaction datasets.")
    parser.add_argument("--input", required=True, help="Raw interactions CSV.")
    parser.add_argument("--out", required=True, help="Cleaned interactions CSV.")
    parser.add_argument(
        "--balance",
        action="store_true",
        help="Apply negative undersampling (default 2:1).",
    )
    parser.add_argument(
        "--neg-pos-ratio",
        type=int,
        default=2,
        help="Negative to positive ratio when balancing.",
    )
    parser.add_argument(
        "--keep-partial",
        action="store_true",
        help="Keep 0.5 interactions instead of dropping them.",
    )

    args = parser.parse_args()

    df = process_interaction_data(
        args.input,
        require_genomes=False,
        keep_partial=args.keep_partial,
    )

    if args.balance:
        df = balance_dataset(df, neg_pos_ratio=args.neg_pos_ratio)

    df.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
