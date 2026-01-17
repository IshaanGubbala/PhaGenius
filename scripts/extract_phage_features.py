#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from phagenius.phage_features import extract_phage_features  # noqa: E402


def write_fasta(records: list[tuple[str, str]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        for header, seq in records:
            handle.write(f">{header}\n")
            handle.write(f"{seq}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract phage features from GenBank files.")
    parser.add_argument("--genbank", nargs="+", required=True, help="GenBank file(s).")
    parser.add_argument("--out", required=True, help="Output CSV path.")
    parser.add_argument("--tail-fibers", help="Optional FASTA output for tail fibers.")
    parser.add_argument("--rbps", help="Optional FASTA output for RBPs.")

    args = parser.parse_args()

    frames = []
    for gbk in args.genbank:
        frames.append(extract_phage_features(gbk))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False)

    if args.tail_fibers:
        records = []
        for _, row in df.dropna(subset=["tail_fiber_seq"]).iterrows():
            records.append((f"{row['phage_id']}|tail_fiber", row["tail_fiber_seq"]))
        write_fasta(records, Path(args.tail_fibers))

    if args.rbps:
        records = []
        for _, row in df.dropna(subset=["rbp_seq"]).iterrows():
            records.append((f"{row['phage_id']}|rbp", row["rbp_seq"]))
        write_fasta(records, Path(args.rbps))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
