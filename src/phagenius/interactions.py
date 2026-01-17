from __future__ import annotations

from pathlib import Path
import pandas as pd

from .utils import check_genome_exists


INTERACTION_MAP = {
    "+": 1,
    "positive": 1,
    "lysis": 1,
    "1": 1,
    1: 1,
    "-": 0,
    "negative": 0,
    "no lysis": 0,
    "0": 0,
    0: 0,
    "weak": 0.5,
    "turbid": 0.5,
}


def process_interaction_data(
    extracted_csv: str | Path,
    phage_genome_dirs: list[Path] | None = None,
    bacteria_genome_dirs: list[Path] | None = None,
    require_genomes: bool = False,
    keep_partial: bool = False,
) -> pd.DataFrame:
    """Clean and validate interaction data."""
    df = pd.read_csv(extracted_csv)

    if "interaction" not in df.columns:
        for alt in ("interaction_result", "interaction_type", "result", "outcome"):
            if alt in df.columns:
                df["interaction"] = df[alt]
                break

    df["interaction"] = df["interaction"].map(INTERACTION_MAP)

    if keep_partial:
        df = df[df["interaction"].isin([0, 0.5, 1])]
    else:
        df = df[df["interaction"].isin([0, 1])]

    if require_genomes:
        if phage_genome_dirs is None or bacteria_genome_dirs is None:
            raise ValueError("Genome directories must be provided when require_genomes=True.")

        df["phage_genome_available"] = df["phage_accession"].apply(
            lambda acc: check_genome_exists(acc, phage_genome_dirs)
        )
        df["bacteria_genome_available"] = df["bacteria_accession"].apply(
            lambda acc: check_genome_exists(acc, bacteria_genome_dirs)
        )

        df = df[df["phage_genome_available"] & df["bacteria_genome_available"]]

    if "source_paper" in df.columns:
        df["data_source"] = df["source_paper"]

    return df.reset_index(drop=True)


def balance_dataset(df: pd.DataFrame, neg_pos_ratio: int = 2) -> pd.DataFrame:
    """Handle class imbalance with simple undersampling of negatives."""
    positives = df[df["interaction"] == 1]
    negatives = df[df["interaction"] == 0]

    n_neg = min(len(negatives), len(positives) * neg_pos_ratio)
    neg_sample = negatives.sample(n=n_neg, random_state=42)

    balanced = pd.concat([positives, neg_sample])
    return balanced.sample(frac=1, random_state=42).reset_index(drop=True)
