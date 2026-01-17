#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from phagenius.feature_engineering import create_feature_matrix  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ML feature matrix from datasets.")
    parser.add_argument("--phage", required=True, help="Phage features CSV.")
    parser.add_argument("--bacteria", required=True, help="Bacteria features CSV.")
    parser.add_argument("--interactions", required=True, help="Interactions CSV.")
    parser.add_argument("--out", required=True, help="Output NPZ path.")
    parser.add_argument(
        "--artifacts",
        help="Optional joblib path to store encoders and scaler.",
    )

    args = parser.parse_args()

    phage_df = pd.read_csv(args.phage)
    bacteria_df = pd.read_csv(args.bacteria)
    interactions_df = pd.read_csv(args.interactions)

    X, y, feature_cols, merged, encoders, scaler = create_feature_matrix(
        phage_df, bacteria_df, interactions_df
    )

    np.savez_compressed(
        args.out,
        X=X,
        y=y.to_numpy(),
        feature_cols=np.array(feature_cols, dtype=object),
    )

    if args.artifacts:
        joblib.dump(
            {"encoders": encoders, "scaler": scaler, "feature_cols": feature_cols},
            args.artifacts,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
