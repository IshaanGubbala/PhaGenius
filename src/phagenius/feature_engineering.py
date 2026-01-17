"""
Feature engineering module for PhaGenius.

This module provides comprehensive feature engineering for phage-bacteria
interaction prediction, including:

1. Sequence-based features (k-mer frequencies, codon usage)
2. Genomic compatibility metrics (GC difference, size ratios)
3. Functional compatibility features (receptors vs RBPs)
4. Derived interaction features
5. Feature selection and dimensionality reduction
6. Train/test splitting with stratification

The goal is to create ML-ready feature matrices that capture the
biological determinants of phage-host specificity.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    mutual_info_classif,
    VarianceThreshold,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
)
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""

    # K-mer settings
    kmer_sizes: list[int] = field(default_factory=lambda: [3, 4])
    normalize_kmers: bool = True

    # Scaling
    scaler_type: Literal["standard", "minmax", "robust"] = "standard"

    # Feature selection
    variance_threshold: float = 0.01
    select_k_best: int | None = 50
    selection_method: Literal["f_classif", "mutual_info"] = "f_classif"

    # Dimensionality reduction
    use_pca: bool = False
    pca_components: int | float = 0.95  # Components or variance explained

    # Train/test split
    test_size: float = 0.2
    random_state: int = 42


DEFAULT_CATEGORICAL_COLS = [
    "phage_lifestyle",
    "phage_morphotype",
    "phage_family",
    "bacteria_species",
    "bacteria_capsule_type",
    "bacteria_mlst",
]


# =============================================================================
# Sequence-Based Features
# =============================================================================

def compute_kmer_frequencies(
    sequence: str,
    k: int = 4,
    normalize: bool = True,
) -> dict[str, float]:
    """
    Compute k-mer frequencies from a DNA sequence.

    Args:
        sequence: DNA sequence string
        k: K-mer size (default 4 for tetranucleotides)
        normalize: If True, return frequencies; if False, return counts

    Returns:
        Dict mapping k-mer to frequency/count
    """
    sequence = sequence.upper().replace("N", "")  # Remove ambiguous bases

    if len(sequence) < k:
        return {}

    # Count k-mers
    kmer_counts = Counter()
    for i in range(len(sequence) - k + 1):
        kmer = sequence[i:i + k]
        if all(base in "ACGT" for base in kmer):
            kmer_counts[kmer] += 1

    total = sum(kmer_counts.values())

    if normalize and total > 0:
        return {kmer: count / total for kmer, count in kmer_counts.items()}
    return dict(kmer_counts)


def get_all_kmers(k: int) -> list[str]:
    """Generate all possible k-mers of length k."""
    bases = ["A", "C", "G", "T"]
    return ["".join(p) for p in product(bases, repeat=k)]


def sequence_to_kmer_vector(
    sequence: str,
    k: int = 4,
    normalize: bool = True,
) -> np.ndarray:
    """
    Convert sequence to a fixed-length k-mer frequency vector.

    Args:
        sequence: DNA sequence
        k: K-mer size
        normalize: Normalize to frequencies

    Returns:
        Numpy array of k-mer frequencies in canonical order
    """
    all_kmers = get_all_kmers(k)
    freqs = compute_kmer_frequencies(sequence, k, normalize)

    return np.array([freqs.get(kmer, 0.0) for kmer in all_kmers])


def compute_codon_usage(sequence: str, normalize: bool = True) -> dict[str, float]:
    """
    Compute codon usage frequencies from a DNA sequence.

    Assumes sequence is in-frame (starts at position 0).

    Args:
        sequence: DNA sequence (coding region)
        normalize: If True, return frequencies; if False, return counts

    Returns:
        Dict mapping codon to frequency/count
    """
    sequence = sequence.upper()

    # Count codons
    codon_counts = Counter()
    for i in range(0, len(sequence) - 2, 3):
        codon = sequence[i:i + 3]
        if all(base in "ACGT" for base in codon):
            codon_counts[codon] += 1

    total = sum(codon_counts.values())

    if normalize and total > 0:
        return {codon: count / total for codon, count in codon_counts.items()}
    return dict(codon_counts)


def compute_codon_adaptation_index(
    phage_codon_usage: dict[str, float],
    host_codon_usage: dict[str, float],
) -> float:
    """
    Compute Codon Adaptation Index (CAI) between phage and host.

    CAI measures how well phage codon usage matches host preferences.
    Higher values suggest better translation efficiency in the host.

    Args:
        phage_codon_usage: Phage codon frequencies
        host_codon_usage: Host codon frequencies

    Returns:
        CAI score (0-1, higher = better adaptation)
    """
    if not phage_codon_usage or not host_codon_usage:
        return 0.0

    # Calculate relative adaptedness for each codon
    log_weights = []
    for codon, phage_freq in phage_codon_usage.items():
        if codon in host_codon_usage and host_codon_usage[codon] > 0:
            # Weight by how much the phage uses this codon
            log_weights.append(phage_freq * np.log(host_codon_usage[codon]))

    if not log_weights:
        return 0.0

    # Geometric mean
    return np.exp(sum(log_weights) / len(log_weights))


def compute_gc_content(sequence: str) -> float:
    """Compute GC content of a DNA sequence."""
    sequence = sequence.upper()
    gc = sequence.count("G") + sequence.count("C")
    total = len(sequence.replace("N", ""))
    return gc / total if total > 0 else 0.0


# =============================================================================
# Genomic Compatibility Features
# =============================================================================

def compute_gc_difference(phage_gc: float, bacteria_gc: float) -> float:
    """
    Compute absolute GC content difference.

    Lower difference may indicate better genomic compatibility.
    """
    return abs(phage_gc - bacteria_gc)


def compute_gc_ratio(phage_gc: float, bacteria_gc: float) -> float:
    """Compute GC content ratio (phage/bacteria)."""
    if bacteria_gc == 0:
        return 0.0
    return phage_gc / bacteria_gc


def compute_genome_size_ratio(phage_length: int, bacteria_length: int) -> float:
    """
    Compute genome size ratio (phage/bacteria).

    Typical ratio is very small (phages are ~50kb vs bacteria ~5Mb).
    """
    if bacteria_length == 0:
        return 0.0
    return phage_length / bacteria_length


def compute_gene_density_ratio(
    phage_genes: int,
    phage_length: int,
    bacteria_genes: int,
    bacteria_length: int,
) -> float:
    """Compute gene density ratio (genes per kb)."""
    phage_density = (phage_genes / phage_length * 1000) if phage_length > 0 else 0
    bacteria_density = (bacteria_genes / bacteria_length * 1000) if bacteria_length > 0 else 0

    if bacteria_density == 0:
        return 0.0
    return phage_density / bacteria_density


# =============================================================================
# Functional Compatibility Features
# =============================================================================

def compute_receptor_rbp_compatibility(
    phage_features: dict,
    bacteria_features: dict,
) -> dict[str, int]:
    """
    Compute compatibility between phage RBPs and bacterial receptors.

    Returns binary features for potential receptor-RBP matches.
    """
    compatibility = {}

    # Common receptor-RBP pairings
    receptor_pairs = [
        ("has_ompA", "has_tail_fiber"),
        ("has_ompC", "has_tail_fiber"),
        ("has_ompF", "has_tail_fiber"),
        ("has_lamB", "has_receptor_binding"),
        ("has_fhuA", "has_receptor_binding"),
        ("has_tonB", "has_receptor_binding"),
        ("has_flagella", "has_tail_spike"),
        ("has_lps", "has_depolymerase"),
        ("has_capsule", "has_depolymerase"),
    ]

    for bacteria_receptor, phage_rbp in receptor_pairs:
        # Check if both receptor and RBP are present
        bacteria_has = bacteria_features.get(bacteria_receptor, 0)
        phage_has = phage_features.get(phage_rbp, 0)

        feature_name = f"compat_{bacteria_receptor}_{phage_rbp}"
        compatibility[feature_name] = int(bacteria_has and phage_has)

    # Sum of compatible pairs
    compatibility["total_receptor_rbp_matches"] = sum(compatibility.values())

    return compatibility


def compute_defense_counter_defense(
    phage_features: dict,
    bacteria_features: dict,
) -> dict[str, int]:
    """
    Compute defense vs counter-defense features.

    Phages may have mechanisms to evade bacterial defenses.
    """
    features = {}

    # CRISPR evasion: anti-CRISPR genes (if annotated)
    bacteria_crispr = bacteria_features.get("has_crispr", 0) or \
                      bacteria_features.get("num_crispr_arrays", 0) > 0
    phage_anti_crispr = phage_features.get("has_anti_crispr", 0)

    features["crispr_vs_anti_crispr"] = int(bacteria_crispr and phage_anti_crispr)
    features["crispr_vulnerable"] = int(bacteria_crispr and not phage_anti_crispr)

    # R-M evasion: methyltransferases
    bacteria_rm = bacteria_features.get("has_restriction_mod", 0) or \
                  bacteria_features.get("num_rm_systems", 0) > 0
    phage_methylase = phage_features.get("has_methyltransferase", 0)

    features["rm_vs_methylase"] = int(bacteria_rm and phage_methylase)
    features["rm_vulnerable"] = int(bacteria_rm and not phage_methylase)

    # Abortive infection: phage counter-measures (rare, usually not annotated)
    bacteria_abi = bacteria_features.get("has_abortive_infection", 0)
    features["has_abi_defense"] = int(bacteria_abi)

    return features


# =============================================================================
# Feature Matrix Creation
# =============================================================================

def _prefix_columns(df: pd.DataFrame, prefix: str, key: str) -> pd.DataFrame:
    """Add prefix to all columns except the key column."""
    prefixed = df.add_prefix(prefix)
    return prefixed.rename(columns={f"{prefix}{key}": key})


def _is_prefixed(df: pd.DataFrame, prefix: str, key: str) -> bool:
    """Check whether a dataframe already has prefixed feature columns."""
    for col in df.columns:
        if col == key:
            continue
        if col.startswith(prefix):
            return True
    return False


def compute_genus_sample_weights(
    merged_df: pd.DataFrame,
    y: pd.Series,
) -> np.ndarray:
    """
    Compute per-sample weights to balance genus representation.

    Increases weight for under-represented genera, especially for positive interactions.
    This helps the model learn host specificity rather than just majority-class patterns.

    Args:
        merged_df: Merged dataframe with genus information
        y: Target labels (interaction)

    Returns:
        Array of sample weights (same length as y)
    """
    weights = np.ones(len(y))

    if "bacteria_genus" not in merged_df.columns:
        logger.warning("No bacteria_genus column found, using uniform weights")
        return weights

    # Count positive examples per genus
    genus_pos_counts = {}
    genus_neg_counts = {}
    for genus in merged_df["bacteria_genus"].unique():
        if pd.isna(genus) or genus == "unknown":
            continue
        genus_mask = merged_df["bacteria_genus"] == genus
        genus_pos_counts[genus] = int(y[genus_mask].sum())
        genus_neg_counts[genus] = int((1 - y[genus_mask]).sum())

    if not genus_pos_counts:
        return weights

    # Find max count for normalization
    max_pos_count = max(genus_pos_counts.values()) if genus_pos_counts else 1
    max_neg_count = max(genus_neg_counts.values()) if genus_neg_counts else 1

    # Assign weights: inversely proportional to representation
    # Under-represented genera get higher weights
    for idx in range(len(y)):
        genus = merged_df.iloc[idx]["bacteria_genus"]
        if pd.isna(genus) or genus == "unknown":
            continue

        is_positive = y.iloc[idx] > 0.5

        if is_positive:
            # Positive interactions: weight inversely to representation
            genus_count = genus_pos_counts.get(genus, 1)
            # Weight formula: max_count / genus_count
            # Rare genera get higher weight (up to 20x for Staphylococcus)
            max_weight = 20.0 if genus.lower() == "staphylococcus" else 10.0
            weight = min(max_weight, max_pos_count / max(genus_count, 1))
        else:
            # Negative interactions: slight upweighting for rare genera
            genus_count = genus_neg_counts.get(genus, 1)
            weight = min(2.0, max_neg_count / max(genus_count, 100))  # Cap at 2x

        weights[idx] = weight

    logger.info(f"Computed genus-aware sample weights:")
    logger.info(f"  Weight range: {weights.min():.2f} - {weights.max():.2f}")
    logger.info(f"  Mean weight: {weights.mean():.2f}")

    # Show per-genus weight distribution
    for genus in sorted(genus_pos_counts.keys()):
        genus_mask = merged_df["bacteria_genus"] == genus
        pos_mask = (y > 0.5) & genus_mask
        if pos_mask.sum() > 0:
            avg_weight = weights[pos_mask].mean()
            logger.info(f"  {genus}: {genus_pos_counts[genus]} pos examples, avg weight {avg_weight:.2f}x")

    return weights


def _ensure_prefixed(df: pd.DataFrame, prefix: str, key: str) -> pd.DataFrame:
    """Return a prefixed dataframe, avoiding extra copies when already prefixed."""
    if _is_prefixed(df, prefix, key):
        return df
    return _prefix_columns(df.copy(), prefix, key)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Safely divide arrays with zero-protection."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    out = np.zeros_like(numerator, dtype=float)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


def create_feature_matrix(
    phage_df: pd.DataFrame,
    bacteria_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    categorical_cols: list[str] | None = None,
    config: FeatureConfig | None = None,
) -> tuple:
    """
    Create ML-ready feature matrix from component dataframes.

    Args:
        phage_df: DataFrame with phage features (must have phage_id column)
        bacteria_df: DataFrame with bacteria features (must have bacteria_id column)
        interactions_df: DataFrame with phage_id, bacteria_id, interaction columns
        categorical_cols: Columns to encode as categorical
        config: Feature engineering configuration

    Returns:
        Tuple of (X_scaled, y, feature_names, merged_df, encoders, scaler, pca)
    """
    config = config or FeatureConfig()

    logger.info(f"Creating feature matrix from {len(phage_df)} phages, "
                f"{len(bacteria_df)} bacteria, {len(interactions_df)} interactions")

    # Prefix columns to avoid conflicts
    phage_df_pref = _ensure_prefixed(phage_df, "phage_", "phage_id")
    bacteria_df_pref = _ensure_prefixed(bacteria_df, "bacteria_", "bacteria_id")

    # Try direct ID matching first
    merged = interactions_df.merge(
        phage_df_pref, on="phage_id", how="inner"
    ).merge(
        bacteria_df_pref, on="bacteria_id", how="inner"
    )

    # If direct matching yields insufficient results, try species-level matching
    if len(merged) < 100 and "bacteria_species" in interactions_df.columns:
        logger.warning(
            f"Direct ID matching yielded only {len(merged)} samples. "
            f"Attempting species-level matching..."
        )

        # Strategy: Match by bacterial species and phage host genus
        # Interactions contain species info → match bacteria by species
        # Extract genus from species → match phages by host_genus

        interactions_df_copy = interactions_df.copy()

        # Normalize bacteria species names in interactions
        interactions_df_copy["bacteria_species_norm"] = (
            interactions_df_copy["bacteria_species"]
            .fillna("")
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        # Extract bacterial genus from species (first word)
        interactions_df_copy["bacteria_genus"] = (
            interactions_df_copy["bacteria_species"]
            .fillna("")
            .str.extract(r"^([A-Z][a-z]+)", expand=False)
            .fillna("")
        )

        # Normalize bacteria species in features
        bacteria_df_pref["bacteria_species_norm"] = (
            bacteria_df_pref["bacteria_species"]
            .fillna("")
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        # Ensure phage host_genus column exists for matching
        if "phage_host_genus" not in phage_df_pref.columns:
            phage_df_pref["phage_host_genus"] = ""

        # Get unique (bacteria_species, interaction_label) combinations
        # This preserves both positive and negative interactions
        # Note: interaction column has numeric values (1.0 = positive, 0.0 = negative)
        species_interaction_counts = interactions_df_copy.groupby(
            ["bacteria_species_norm", "interaction"]
        ).size().reset_index(name="count")

        logger.info(f"Found interactions for {len(species_interaction_counts)} species-label combinations")
        pos_species = species_interaction_counts[
            species_interaction_counts["interaction"] >= 0.5  # 1.0 = positive
        ]["bacteria_species_norm"].nunique()
        neg_species = species_interaction_counts[
            species_interaction_counts["interaction"] < 0.5  # 0.0 = negative
        ]["bacteria_species_norm"].nunique()
        logger.info(f"  Species with positive interactions: {pos_species}")
        logger.info(f"  Species with negative interactions: {neg_species}")

        # Create samples by matching:
        # 1. For each bacteria species + label combination
        # 2. Find bacteria features matching that species
        # 3. Find phages targeting that genus
        # 4. Create samples with the corresponding label
        # IMPROVED: Genus-balanced sampling to ensure all genera get sufficient representation

        samples = []
        genus_sample_counts = {}  # Track samples per genus for balancing

        # Target minimum samples per genus (positive interactions)
        TARGET_GENUS = ['acinetobacter', 'escherichia', 'klebsiella', 'pseudomonas', 'staphylococcus', 'enterobacter']
        MIN_POSITIVE_PER_GENUS = 50  # Minimum positive examples per genus
        # Staphylococcus needs even more due to Gram-positive differences
        MIN_POSITIVE_STAPH = 200

        for _, row in species_interaction_counts.iterrows():
            species = row["bacteria_species_norm"]
            label = row["interaction"]
            count = row["count"]

            if species == "":
                continue

            # Get genus from species
            genus_match = species.split()[0] if " " in species else species
            genus_lower = genus_match.lower()

            # Find matching bacteria
            matching_bacteria = bacteria_df_pref[
                bacteria_df_pref["bacteria_species_norm"] == species
            ]

            # Find matching phages (those that target this genus)
            matching_phages = phage_df_pref[
                phage_df_pref["phage_host_genus"].str.lower() == genus_lower
            ]

            if len(matching_bacteria) == 0:
                logger.debug(f"No bacteria features for species: {species}")
                continue

            if len(matching_phages) == 0:
                logger.debug(f"No phages targeting genus: {genus_match}")
                continue

            # Genus-balanced sampling strategy
            # Give higher representation to under-represented genera (especially positive interactions)
            genus_key = f"{genus_lower}_{int(label)}"
            current_count = genus_sample_counts.get(genus_key, 0)

            # For target genera with positive interactions, ensure minimum representation
            if label >= 0.5 and genus_lower in TARGET_GENUS:
                # Staphylococcus needs extra emphasis due to Gram-positive differences
                if genus_lower == 'staphylococcus':
                    min_target = MIN_POSITIVE_STAPH
                    if current_count < min_target:
                        max_samples = min(2000, max(min_target, count * 50))  # Very high multiplier
                    else:
                        max_samples = min(1000, max(100, count * 10))
                else:
                    # Other genera
                    min_target = MIN_POSITIVE_PER_GENUS
                    if current_count < min_target:
                        max_samples = min(1000, max(min_target, count * 20))
                    else:
                        max_samples = min(500, max(50, count * 5))
            else:
                # Normal sampling for negative or well-represented interactions
                max_samples = min(500, max(100, count * 10))

            # Sample bacteria and phages
            n_bacteria = min(len(matching_bacteria), 50 if label >= 0.5 else 30)
            n_phages_per_bacteria = max(1, max_samples // n_bacteria)

            bacteria_sample = matching_bacteria.sample(
                n=n_bacteria,
                random_state=42
            )
            phage_sample = matching_phages.sample(
                n=min(len(matching_phages), n_phages_per_bacteria),
                random_state=42
            )

            # Create cross-product for this species-label combination
            batch_samples = []
            for _, bact_row in bacteria_sample.iterrows():
                bact_dict = bact_row.to_dict()
                for _, phage_row in phage_sample.iterrows():
                    phage_dict = phage_row.to_dict()
                    sample = {**phage_dict, **bact_dict}
                    # Explicitly set these to avoid conflicts
                    sample["interaction"] = label
                    sample["phage_id"] = phage_dict.get("phage_phage_id", phage_dict.get("phage_accession", ""))
                    sample["bacteria_id"] = bact_dict.get("bacteria_bacteria_id", bact_dict.get("bacteria_accession", ""))
                    batch_samples.append(sample)

                    if len(batch_samples) >= max_samples:
                        break
                if len(batch_samples) >= max_samples:
                    break

            samples.extend(batch_samples)
            genus_sample_counts[genus_key] = genus_sample_counts.get(genus_key, 0) + len(batch_samples)

        # Log genus distribution
        logger.info(f"Genus-balanced sampling complete. Samples per genus:")
        for genus in TARGET_GENUS:
            pos = genus_sample_counts.get(f"{genus}_1", 0)
            neg = genus_sample_counts.get(f"{genus}_0", 0)
            logger.info(f"  {genus.capitalize()}: {pos} positive, {neg} negative")

        if len(samples) > 0:
            merged = pd.DataFrame(samples)
            num_species = len(species_interaction_counts["bacteria_species_norm"].unique())
            logger.info(f"Species-level matching created {len(merged)} samples "
                       f"from {num_species} unique species")

            # Balance classes if heavily skewed
            pos_count = (merged["interaction"] >= 0.5).sum()  # 1.0 = positive
            neg_count = (merged["interaction"] < 0.5).sum()   # 0.0 = negative
            logger.info(f"  Positive samples: {pos_count}")
            logger.info(f"  Negative samples: {neg_count}")
        else:
            logger.error("Species-level matching produced no samples")
            raise ValueError(
                "No matching phage-bacteria pairs found. "
                "Ensure bacteria species in interactions match bacteria features, "
                "and phages have host_genus information."
            )

    logger.info(f"Merged dataset has {len(merged)} samples")

    # ==========================================================================
    # Add derived features
    # ==========================================================================

    # GC compatibility
    if "phage_gc_content" in merged.columns and "bacteria_gc_content" in merged.columns:
        phage_gc = merged["phage_gc_content"].to_numpy(dtype=float, copy=False)
        bacteria_gc = merged["bacteria_gc_content"].to_numpy(dtype=float, copy=False)
        merged["gc_difference"] = np.abs(phage_gc - bacteria_gc)
        merged["gc_ratio"] = _safe_divide(phage_gc, bacteria_gc)

    # Genome size ratio
    if "phage_genome_length" in merged.columns and "bacteria_genome_length" in merged.columns:
        phage_len = merged["phage_genome_length"].to_numpy(dtype=float, copy=False)
        bacteria_len = merged["bacteria_genome_length"].to_numpy(dtype=float, copy=False)
        merged["genome_ratio"] = _safe_divide(phage_len, bacteria_len)

    # Gene density ratio
    if all(col in merged.columns for col in
           ["phage_num_genes", "phage_genome_length", "bacteria_num_genes", "bacteria_genome_length"]):
        phage_genes = merged["phage_num_genes"].to_numpy(dtype=float, copy=False)
        phage_len = merged["phage_genome_length"].to_numpy(dtype=float, copy=False)
        bacteria_genes = merged["bacteria_num_genes"].to_numpy(dtype=float, copy=False)
        bacteria_len = merged["bacteria_genome_length"].to_numpy(dtype=float, copy=False)
        phage_density = _safe_divide(phage_genes, phage_len) * 1000.0
        bacteria_density = _safe_divide(bacteria_genes, bacteria_len) * 1000.0
        merged["gene_density_ratio"] = _safe_divide(phage_density, bacteria_density)

    # ==========================================================================
    # Add genus features for host specificity
    # ==========================================================================

    # Extract bacterial genus if not already present
    if "bacteria_genus" not in merged.columns and "bacteria_species" in merged.columns:
        merged["bacteria_genus"] = merged["bacteria_species"].str.extract(
            r'^([A-Z][a-z]+)', expand=False
        ).fillna("unknown")

    # Ensure phage host genus exists
    if "phage_host_genus" not in merged.columns:
        merged["phage_host_genus"] = "unknown"

    # Create host-target match feature (binary indicator)
    if "bacteria_genus" in merged.columns and "phage_host_genus" in merged.columns:
        merged["host_target_match"] = (
            merged["phage_host_genus"].str.lower() == merged["bacteria_genus"].str.lower()
        ).astype(int)
        logger.info(f"Created host_target_match feature: {merged['host_target_match'].sum()} matches")

    # Add Gram-positive/negative indicator (critical for Staphylococcus)
    # Gram-positive genera: Staphylococcus, Streptococcus, Bacillus, etc.
    # Gram-negative genera: Escherichia, Klebsiella, Pseudomonas, Acinetobacter, Enterobacter, etc.
    GRAM_POSITIVE_GENERA = {'staphylococcus', 'streptococcus', 'bacillus', 'enterococcus', 'listeria'}

    if "bacteria_genus" in merged.columns:
        merged["bacteria_is_gram_positive"] = merged["bacteria_genus"].str.lower().isin(GRAM_POSITIVE_GENERA).astype(int)
        logger.info(f"Added Gram stain feature: {merged['bacteria_is_gram_positive'].sum()} Gram-positive bacteria")

    if "phage_host_genus" in merged.columns:
        merged["phage_targets_gram_positive"] = merged["phage_host_genus"].str.lower().isin(GRAM_POSITIVE_GENERA).astype(int)

        # Gram compatibility feature (phage and bacteria must match Gram stain)
        if "bacteria_is_gram_positive" in merged.columns:
            merged["gram_compatibility"] = (
                merged["phage_targets_gram_positive"] == merged["bacteria_is_gram_positive"]
            ).astype(int)
            logger.info(f"Created gram_compatibility feature: {merged['gram_compatibility'].sum()} compatible pairs")

    # ==========================================================================
    # Encode categorical variables
    # ==========================================================================

    if categorical_cols is None:
        categorical_cols = DEFAULT_CATEGORICAL_COLS

    # Add genus columns to categorical encoding
    categorical_cols_with_genus = list(categorical_cols) + ["phage_host_genus", "bacteria_genus"]

    encoders: dict[str, LabelEncoder] = {}
    for col in categorical_cols_with_genus:
        if col not in merged.columns:
            continue

        le = LabelEncoder()
        merged[f"{col}_encoded"] = le.fit_transform(
            merged[col].fillna("unknown").astype(str)
        )
        encoders[col] = le
        logger.debug(f"Encoded {col} with {len(le.classes_)} classes")

    # ==========================================================================
    # Select feature columns
    # ==========================================================================

    # Candidate numeric features
    candidate_features = [
        # Phage genomic features
        "phage_genome_length",
        "phage_gc_content",
        "phage_gene_density",
        "phage_coding_density",
        "phage_num_genes",
        "phage_num_cds",
        "phage_num_hypothetical",
        "phage_num_trna",

        # Phage structural features
        "phage_has_tail_fiber",
        "phage_num_tail_fibers",
        "phage_has_tail_spike",
        "phage_num_tail_spikes",
        "phage_has_receptor_binding",
        "phage_num_rbps",
        "phage_has_depolymerase",
        "phage_has_baseplate",
        "phage_has_capsid",
        "phage_has_portal",
        "phage_has_terminase",

        # Phage lysis machinery
        "phage_has_endolysin",
        "phage_num_endolysins",
        "phage_has_holin",
        "phage_has_spanin",
        "phage_has_complete_lysis_module",

        # Phage lifestyle markers
        "phage_has_integrase",
        "phage_has_repressor",
        "phage_has_excisionase",
        "phage_is_temperate",
        "phage_has_methyltransferase",
        "phage_has_recombinase",
        "phage_is_jumbophage",

        # Encoded phage categorical
        "phage_lifestyle_encoded",
        "phage_morphotype_encoded",
        "phage_family_encoded",
        "phage_host_genus_encoded",

        # Bacteria genomic features
        "bacteria_genome_length",
        "bacteria_gc_content",
        "bacteria_num_genes",
        "bacteria_num_cds",
        "bacteria_num_contigs",

        # Bacteria surface receptors
        "bacteria_has_ompA",
        "bacteria_has_ompC",
        "bacteria_has_ompF",
        "bacteria_has_ompK35",
        "bacteria_has_ompK36",
        "bacteria_has_lamB",
        "bacteria_has_fhuA",
        "bacteria_has_tonB",
        "bacteria_has_btuB",
        "bacteria_has_tsx",
        "bacteria_has_flagella",
        "bacteria_has_type4_pili",
        "bacteria_has_type1_fimbria",
        "bacteria_has_f_pilus",
        "bacteria_has_capsule",
        "bacteria_has_k_antigen",
        "bacteria_has_lps",

        # Bacteria defense systems
        "bacteria_has_crispr",
        "bacteria_num_crispr_arrays",
        "bacteria_has_restriction_mod",
        "bacteria_num_rm_systems",
        "bacteria_has_abortive_infection",
        "bacteria_num_prophages",

        # Bacteria AMR
        "bacteria_num_amr_genes",
        "bacteria_has_beta_lactam_resistance",
        "bacteria_has_aminoglycoside_resistance",
        "bacteria_has_fluoroquinolone_resistance",
        "bacteria_has_colistin_resistance",
        "bacteria_is_mdr",

        # Encoded bacteria categorical
        "bacteria_species_encoded",
        "bacteria_capsule_type_encoded",
        "bacteria_genus_encoded",

        # Derived compatibility features
        "gc_difference",
        "gc_ratio",
        "genome_ratio",
        "gene_density_ratio",
        "host_target_match",

        # Gram stain features (critical for Staphylococcus)
        "bacteria_is_gram_positive",
        "phage_targets_gram_positive",
        "gram_compatibility",
    ]

    # Filter to columns that actually exist
    feature_cols = [col for col in candidate_features if col in merged.columns]

    if len(feature_cols) == 0:
        raise ValueError("No valid feature columns found in merged dataset")

    logger.info(f"Selected {len(feature_cols)} feature columns")

    # ==========================================================================
    # Create feature matrix
    # ==========================================================================

    X = merged[feature_cols].fillna(0).astype(float)
    y = merged["interaction"]

    # Convert boolean columns to int
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)

    # ==========================================================================
    # Feature selection
    # ==========================================================================

    # Remove low-variance features
    if config.variance_threshold > 0:
        selector = VarianceThreshold(threshold=config.variance_threshold)
        X_var = selector.fit_transform(X)
        selected_mask = selector.get_support()
        feature_cols = [col for col, selected in zip(feature_cols, selected_mask) if selected]
        X = pd.DataFrame(X_var, columns=feature_cols)
        logger.info(f"After variance threshold: {len(feature_cols)} features")

    # Select K best features
    if config.select_k_best and config.select_k_best < len(feature_cols):
        if config.selection_method == "f_classif":
            selector = SelectKBest(f_classif, k=config.select_k_best)
        else:
            selector = SelectKBest(mutual_info_classif, k=config.select_k_best)

        X_selected = selector.fit_transform(X, y)
        selected_mask = selector.get_support()
        feature_cols = [col for col, selected in zip(feature_cols, selected_mask) if selected]
        X = pd.DataFrame(X_selected, columns=feature_cols)
        logger.info(f"After SelectKBest: {len(feature_cols)} features")

    # ==========================================================================
    # Scale features
    # ==========================================================================

    if config.scaler_type == "standard":
        scaler = StandardScaler()
    elif config.scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = RobustScaler()

    X_scaled = scaler.fit_transform(X)

    # ==========================================================================
    # Optional PCA
    # ==========================================================================

    pca = None
    if config.use_pca:
        pca = PCA(n_components=config.pca_components, random_state=config.random_state)
        X_scaled = pca.fit_transform(X_scaled)
        logger.info(f"PCA reduced to {X_scaled.shape[1]} components "
                    f"(explained variance: {sum(pca.explained_variance_ratio_):.2%})")

    # ==========================================================================
    # Compute genus-aware sample weights
    # ==========================================================================

    sample_weights = compute_genus_sample_weights(merged, y)

    return X_scaled, y, feature_cols, merged, encoders, scaler, pca, sample_weights


# =============================================================================
# Prediction Utilities
# =============================================================================

def _safe_encode(
    values: pd.Series,
    encoder: LabelEncoder,
    unknown_label: str = "unknown",
) -> np.ndarray:
    """Encode values with a fallback for unseen categories."""
    classes = set(encoder.classes_)
    if not classes:
        return np.zeros(len(values), dtype=int)

    if unknown_label in classes:
        fallback = unknown_label
    else:
        fallback = encoder.classes_[0]

    safe_values = values.fillna(fallback).astype(str)
    safe_values = safe_values.where(safe_values.isin(classes), fallback)
    return encoder.transform(safe_values)


def apply_encoders(
    df: pd.DataFrame,
    encoders: dict[str, LabelEncoder],
    categorical_cols: list[str] | None = None,
    unknown_label: str = "unknown",
) -> pd.DataFrame:
    """
    Apply saved label encoders to categorical columns.

    Unseen categories are mapped to a safe fallback (default: "unknown").
    """
    encoded = df.copy()
    categorical_cols = categorical_cols or list(encoders.keys()) or DEFAULT_CATEGORICAL_COLS

    for col in categorical_cols:
        if col not in encoders or col not in encoded.columns:
            continue
        encoded[f"{col}_encoded"] = _safe_encode(
            encoded[col],
            encoders[col],
            unknown_label=unknown_label,
        )

    return encoded


def align_feature_columns(
    df: pd.DataFrame,
    feature_names: list[str],
    fill_value: float = 0.0,
) -> pd.DataFrame:
    """Align a feature dataframe to the expected feature order."""
    aligned = df.copy()
    for name in feature_names:
        if name not in aligned.columns:
            aligned[name] = fill_value

    extra_cols = [col for col in aligned.columns if col not in feature_names]
    if extra_cols:
        aligned = aligned.drop(columns=extra_cols)

    return aligned[feature_names]


def build_prediction_matrix(
    phage_df: pd.DataFrame,
    bacteria_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    feature_names: list[str],
    encoders: dict[str, LabelEncoder] | None = None,
    scaler: object | None = None,
    pca: object | None = None,
    categorical_cols: list[str] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Build a scaled feature matrix for prediction using saved preprocessing.

    Args:
        phage_df: Phage features with phage_id column
        bacteria_df: Bacteria features with bacteria_id column
        pairs_df: DataFrame with phage_id and bacteria_id pairs
        feature_names: Expected feature columns (post-selection)
        encoders: Saved label encoders
        scaler: Saved scaler for numeric features
        pca: Optional PCA model used during training
        categorical_cols: Categorical columns to encode

    Returns:
        Tuple of (X_scaled, merged_df)
    """
    phage_df_pref = _ensure_prefixed(phage_df, "phage_", "phage_id")
    bacteria_df_pref = _ensure_prefixed(bacteria_df, "bacteria_", "bacteria_id")

    merged = pairs_df.merge(phage_df_pref, on="phage_id", how="left")
    merged = merged.merge(bacteria_df_pref, on="bacteria_id", how="left")

    # Derived features (match create_feature_matrix)
    if "phage_gc_content" in merged.columns and "bacteria_gc_content" in merged.columns:
        phage_gc = merged["phage_gc_content"].to_numpy(dtype=float, copy=False)
        bacteria_gc = merged["bacteria_gc_content"].to_numpy(dtype=float, copy=False)
        merged["gc_difference"] = np.abs(phage_gc - bacteria_gc)
        merged["gc_ratio"] = _safe_divide(phage_gc, bacteria_gc)

    if "phage_genome_length" in merged.columns and "bacteria_genome_length" in merged.columns:
        phage_len = merged["phage_genome_length"].to_numpy(dtype=float, copy=False)
        bacteria_len = merged["bacteria_genome_length"].to_numpy(dtype=float, copy=False)
        merged["genome_ratio"] = _safe_divide(phage_len, bacteria_len)

    if all(
        col in merged.columns
        for col in [
            "phage_num_genes",
            "phage_genome_length",
            "bacteria_num_genes",
            "bacteria_genome_length",
        ]
    ):
        phage_genes = merged["phage_num_genes"].to_numpy(dtype=float, copy=False)
        phage_len = merged["phage_genome_length"].to_numpy(dtype=float, copy=False)
        bacteria_genes = merged["bacteria_num_genes"].to_numpy(dtype=float, copy=False)
        bacteria_len = merged["bacteria_genome_length"].to_numpy(dtype=float, copy=False)
        phage_density = _safe_divide(phage_genes, phage_len) * 1000.0
        bacteria_density = _safe_divide(bacteria_genes, bacteria_len) * 1000.0
        merged["gene_density_ratio"] = _safe_divide(phage_density, bacteria_density)

    if encoders:
        merged = apply_encoders(
            merged,
            encoders,
            categorical_cols=categorical_cols,
        )

    X = align_feature_columns(merged, feature_names).fillna(0)

    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)

    X_numeric = X.astype(float)

    if scaler is not None:
        # Always use DataFrame with column names to avoid warnings
        X_values = scaler.transform(X_numeric)
    else:
        X_values = X_numeric.values

    if pca is not None:
        X_values = pca.transform(X_values)

    return X_values, merged


def save_preprocessing_bundle(
    output_dir: Path | str,
    scaler: object,
    encoders: dict[str, LabelEncoder],
    feature_names: list[str],
    pca: object | None = None,
) -> Path:
    """Save preprocessing artifacts for inference."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "scaler": scaler,
        "encoders": encoders,
        "feature_names": [str(name) for name in feature_names],
        "pca": pca,
    }

    import joblib

    bundle_path = output_dir / "preprocessing.joblib"
    joblib.dump(bundle, bundle_path)

    feature_names_path = output_dir / "feature_names.json"
    with open(feature_names_path, "w") as f:
        json.dump(feature_names, f, indent=2)

    return bundle_path


def load_preprocessing_bundle(
    preprocessing_path: Path | str,
    feature_names_path: Path | str | None = None,
) -> dict:
    """Load preprocessing artifacts for inference."""
    preprocessing_path = Path(preprocessing_path)
    base_dir = preprocessing_path if preprocessing_path.is_dir() else preprocessing_path.parent
    bundle_path = (
        preprocessing_path / "preprocessing.joblib"
        if preprocessing_path.is_dir()
        else preprocessing_path
    )

    import joblib

    bundle = {}
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)

    if "scaler" not in bundle:
        scaler_path = base_dir / "scaler.joblib"
        if scaler_path.exists():
            bundle["scaler"] = joblib.load(scaler_path)

    if "encoders" not in bundle:
        encoders_path = base_dir / "encoders.joblib"
        if encoders_path.exists():
            bundle["encoders"] = joblib.load(encoders_path)

    if "pca" not in bundle:
        pca_path = base_dir / "pca.joblib"
        if pca_path.exists():
            bundle["pca"] = joblib.load(pca_path)

    if "feature_names" not in bundle or bundle["feature_names"] is None:
        candidate_paths = []
        if feature_names_path:
            candidate_paths.append(Path(feature_names_path))
        candidate_paths.append(base_dir / "feature_names.json")
        candidate_paths.append(base_dir.parent / "ml_features.npz")
        candidate_paths.append(base_dir / "ml_features.npz")

        feature_names = None
        for candidate in candidate_paths:
            if not candidate.exists():
                continue
            if candidate.suffix == ".json":
                with open(candidate, "r") as f:
                    feature_names = json.load(f)
            elif candidate.suffix == ".npz":
                data = np.load(candidate, allow_pickle=True)
                if "feature_names" in data:
                    feature_names = data["feature_names"].tolist()
            if feature_names is not None:
                break

        if feature_names is not None:
            feature_names = [str(name) for name in feature_names]
        bundle["feature_names"] = feature_names

    missing = []
    if "scaler" not in bundle or bundle["scaler"] is None:
        missing.append("scaler")
    if "encoders" not in bundle:
        bundle["encoders"] = {}
    if bundle.get("feature_names") is None:
        missing.append("feature_names")

    if missing:
        raise FileNotFoundError(
            f"Missing preprocessing artifacts: {missing} in {base_dir}"
        )

    return bundle


# =============================================================================
# Train/Test Splitting
# =============================================================================

def create_train_test_split(
    X: np.ndarray,
    y: pd.Series | np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> tuple:
    """
    Create stratified train/test split.

    Args:
        X: Feature matrix
        y: Labels
        test_size: Fraction for test set
        random_state: Random seed
        stratify: Use stratified sampling

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    stratify_labels = y if stratify else None

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_labels,
    )


def create_cv_folds(
    X: np.ndarray,
    y: pd.Series | np.ndarray,
    n_folds: int = 5,
    random_state: int = 42,
) -> StratifiedKFold:
    """
    Create stratified cross-validation folds.

    Args:
        X: Feature matrix
        y: Labels
        n_folds: Number of CV folds
        random_state: Random seed

    Returns:
        StratifiedKFold object
    """
    return StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_state,
    )


# =============================================================================
# Feature Importance Analysis
# =============================================================================

def compute_feature_importance(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    method: Literal["f_classif", "mutual_info"] = "f_classif",
) -> pd.DataFrame:
    """
    Compute feature importance scores.

    Args:
        X: Feature matrix
        y: Labels
        feature_names: Feature column names
        method: Scoring method

    Returns:
        DataFrame with feature importance scores
    """
    if method == "f_classif":
        scores, pvalues = f_classif(X, y)
        return pd.DataFrame({
            "feature": feature_names,
            "f_score": scores,
            "p_value": pvalues,
        }).sort_values("f_score", ascending=False)

    else:
        scores = mutual_info_classif(X, y, random_state=42)
        return pd.DataFrame({
            "feature": feature_names,
            "mutual_info": scores,
        }).sort_values("mutual_info", ascending=False)


def get_top_features(
    importance_df: pd.DataFrame,
    n: int = 20,
) -> list[str]:
    """Get top N feature names by importance."""
    return importance_df.head(n)["feature"].tolist()


# =============================================================================
# Dataset Statistics
# =============================================================================

def compute_dataset_statistics(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
) -> dict:
    """
    Compute statistics about the ML dataset.

    Args:
        X: Feature matrix
        y: Labels
        feature_names: Feature names

    Returns:
        Dict with dataset statistics
    """
    n_samples, n_features = X.shape
    n_positive = int(np.sum(y))
    n_negative = n_samples - n_positive

    return {
        "n_samples": n_samples,
        "n_features": n_features,
        "n_positive": n_positive,
        "n_negative": n_negative,
        "class_balance": n_positive / n_samples,
        "imbalance_ratio": n_negative / n_positive if n_positive > 0 else float("inf"),
        "feature_names": feature_names,
        "feature_means": dict(zip(feature_names, np.mean(X, axis=0))),
        "feature_stds": dict(zip(feature_names, np.std(X, axis=0))),
    }


def print_dataset_summary(stats: dict) -> None:
    """Print human-readable dataset summary."""
    print("\n" + "=" * 60)
    print("ML Dataset Summary")
    print("=" * 60)

    print(f"\nSamples: {stats['n_samples']:,}")
    print(f"Features: {stats['n_features']}")
    print(f"\nClass distribution:")
    print(f"  Positive (infects): {stats['n_positive']:,} ({stats['class_balance']:.1%})")
    print(f"  Negative (no infection): {stats['n_negative']:,} ({1-stats['class_balance']:.1%})")
    print(f"  Imbalance ratio: {stats['imbalance_ratio']:.1f}:1")

    print(f"\nTop 10 features by variance:")
    stds = stats["feature_stds"]
    for i, (feat, std) in enumerate(sorted(stds.items(), key=lambda x: -x[1])[:10]):
        print(f"  {i+1}. {feat}: std={std:.3f}")

    print("\n" + "=" * 60)


# =============================================================================
# Convenience Functions
# =============================================================================

def prepare_ml_dataset(
    phage_features_path: Path | str,
    bacteria_features_path: Path | str,
    interactions_path: Path | str,
    output_dir: Path | str | None = None,
    config: FeatureConfig | None = None,
) -> dict:
    """
    Prepare complete ML dataset from feature files.

    Args:
        phage_features_path: Path to phage features CSV
        bacteria_features_path: Path to bacteria features CSV
        interactions_path: Path to interactions CSV
        output_dir: Directory to save outputs
        config: Feature engineering configuration

    Returns:
        Dict with paths to saved files and statistics
    """
    config = config or FeatureConfig()

    # Load data
    phage_df = pd.read_csv(phage_features_path)
    bacteria_df = pd.read_csv(bacteria_features_path)
    interactions_df = pd.read_csv(interactions_path)

    # Create feature matrix
    X_scaled, y, feature_cols, merged_df, encoders, scaler, pca, sample_weights = create_feature_matrix(
        phage_df, bacteria_df, interactions_df, config=config
    )

    # Compute statistics
    stats = compute_dataset_statistics(X_scaled, y.values, feature_cols)

    # Create train/test split
    X_train, X_test, y_train, y_test = create_train_test_split(
        X_scaled, y,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    # Feature importance
    importance = compute_feature_importance(X_scaled, y.values, feature_cols)

    # Save outputs
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save feature matrix
        np.savez(
            output_dir / "ml_features.npz",
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            feature_names=feature_cols,
        )

        # Save merged dataset
        merged_df.to_csv(output_dir / "ml_dataset_full.csv", index=False)

        # Save feature importance
        importance.to_csv(output_dir / "feature_importance.csv", index=False)

        # Save preprocessors
        save_preprocessing_bundle(
            output_dir,
            scaler=scaler,
            encoders=encoders,
            feature_names=feature_cols,
            pca=pca,
        )

        logger.info(f"Saved ML dataset to {output_dir}")

        return {
            "features_path": str(output_dir / "ml_features.npz"),
            "dataset_path": str(output_dir / "ml_dataset_full.csv"),
            "importance_path": str(output_dir / "feature_importance.csv"),
            "stats": stats,
        }

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_cols,
        "stats": stats,
        "importance": importance,
    }


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for feature engineering."""
    import argparse

    parser = argparse.ArgumentParser(
        description="PhaGenius Feature Engineering"
    )

    parser.add_argument(
        "--phage-features", type=Path, required=True,
        help="Path to phage features CSV"
    )
    parser.add_argument(
        "--bacteria-features", type=Path, required=True,
        help="Path to bacteria features CSV"
    )
    parser.add_argument(
        "--interactions", type=Path, required=True,
        help="Path to interactions CSV"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Output directory for ML dataset"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Test set fraction (default: 0.2)"
    )
    parser.add_argument(
        "--select-k-best", type=int, default=50,
        help="Number of top features to select (default: 50)"
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Print dataset summary"
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    config = FeatureConfig(
        test_size=args.test_size,
        select_k_best=args.select_k_best,
    )

    result = prepare_ml_dataset(
        args.phage_features,
        args.bacteria_features,
        args.interactions,
        output_dir=args.output_dir,
        config=config,
    )

    if args.summary:
        print_dataset_summary(result["stats"])

    if args.output_dir:
        print(f"\nSaved ML dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
