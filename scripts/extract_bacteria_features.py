#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from phagenius.bacteria_features import extract_bacterial_features  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract bacterial features from GenBank files.")
    parser.add_argument("--genbank", nargs="+", required=True, help="GenBank file(s).")
    parser.add_argument("--out", required=True, help="Output CSV path.")

    args = parser.parse_args()

    frames = []
    for gbk in args.genbank:
        frames.append(extract_bacterial_features(gbk))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
