#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

REQUIRED_COLUMNS = [
    "phage_id",
    "phage_accession",
    "bacteria_id",
    "bacteria_accession",
    "interaction",
    "source_paper",
]

ALLOWED_INTERACTIONS = {0, 1}
ALLOWED_WITH_PARTIAL = {0, 0.5, 1}


def write_template(path: Path) -> None:
    df = pd.DataFrame(columns=REQUIRED_COLUMNS)
    df.to_csv(path, index=False)


def validate_interactions(df: pd.DataFrame, allow_partial: bool) -> list[str]:
    errors = []

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return errors

    if df[REQUIRED_COLUMNS].isnull().any().any():
        errors.append("Missing values found in required columns.")

    allowed = ALLOWED_WITH_PARTIAL if allow_partial else ALLOWED_INTERACTIONS
    if not df["interaction"].isin(allowed).all():
        errors.append("Invalid interaction values found.")

    dup_cols = ["phage_id", "bacteria_id", "source_paper"]
    if df.duplicated(subset=dup_cols).any():
        errors.append("Duplicate phage/bacteria/source rows detected.")

    return errors


def summarize(df: pd.DataFrame) -> None:
    total = len(df)
    positives = int((df["interaction"] == 1).sum())
    negatives = int((df["interaction"] == 0).sum())
    partials = int((df["interaction"] == 0.5).sum())
    print(f"Rows: {total}")
    print(f"Positives: {positives}")
    print(f"Negatives: {negatives}")
    if partials:
        print(f"Partials (0.5): {partials}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create or validate phage-bacteria interaction CSVs."
    )
    parser.add_argument("--input", type=Path, help="CSV to validate.")
    parser.add_argument(
        "--template",
        type=Path,
        help="Write a blank template CSV to this path.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow 0.5 interaction values for partial lysis.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print summary statistics for the input CSV.",
    )

    args = parser.parse_args()

    if args.template:
        write_template(args.template)
        print(f"Template written to {args.template}")

    if args.input:
        df = pd.read_csv(args.input)
        errors = validate_interactions(df, allow_partial=args.allow_partial)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        if args.summary:
            summarize(df)
        print("Validation OK")

    if not args.template and not args.input:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
