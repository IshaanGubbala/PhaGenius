"""
Phage feature extraction module for PhaGenius.

This module extracts genomic and functional features from phage genomes
for use in machine learning models predicting phage-bacteria interactions.

Features extracted:
1. Basic genomic metrics (length, GC, gene density)
2. Structural genes (tail fibers, RBPs, capsid)
3. Lysis genes (endolysins, holins, spanins)
4. Lifestyle markers (integrases, repressors)
5. Host-targeting proteins (receptor binding proteins)

Data sources:
- INPHARED GenBank files (annotated genomes)
- INPHARED metadata TSV (curated annotations)
- Custom Pharokka annotations (if available)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from .config import PHAGE_GENOME_DIR, PROCESSED_DIR
from .utils import calculate_gc, get_feature_sequence

logger = logging.getLogger(__name__)


# =============================================================================
# Keyword Definitions for Gene Detection
# =============================================================================

# Keywords for identifying phage genes by product annotation
GENE_KEYWORDS = {
    # Structural - Tail components
    "tail_fiber": [
        "tail fiber", "tail fibre", "tailfiber",
        "long tail fiber", "short tail fiber",
        "tail fiber protein", "gp37", "gp38",
    ],
    "tail_spike": [
        "tail spike", "tailspike", "tsp",
        "tail spike protein", "endosialidase",
    ],
    "receptor_binding": [
        "receptor binding", "rbp", "receptor-binding",
        "host recognition", "host specificity",
        "adhesin", "depolymerase",
    ],
    "baseplate": [
        "baseplate", "base plate", "wedge",
        "baseplate protein", "gp6", "gp7",
    ],
    "tail_tube": [
        "tail tube", "tail sheath", "tail protein",
        "major tail", "minor tail",
    ],

    # Structural - Capsid components
    "capsid": [
        "capsid", "major capsid", "head protein",
        "coat protein", "major head", "mcp",
        "prohead", "scaffold",
    ],
    "portal": [
        "portal", "portal protein", "connector",
        "head-tail connector",
    ],
    "terminase": [
        "terminase", "large terminase", "small terminase",
        "dna packaging", "terlarge", "tersmall",
    ],

    # Lysis components
    "endolysin": [
        "endolysin", "lysin", "lysozyme",
        "muramidase", "peptidoglycan hydrolase",
        "cell wall hydrolase", "lys", "r gene",
    ],
    "holin": [
        "holin", "hole-forming", "membrane protein",
        "lysis timing", "s gene", "antiholin",
    ],
    "spanin": [
        "spanin", "rz", "rz1", "outer membrane lysis",
        "i-spanin", "o-spanin",
    ],

    # Lysogeny/lifestyle markers
    "integrase": [
        "integrase", "site-specific recombinase",
        "tyrosine recombinase", "serine recombinase",
        "int gene", "phage integrase",
    ],
    "repressor": [
        "repressor", "ci repressor", "cro",
        "immunity repressor", "cl", "lysogeny",
    ],
    "excisionase": [
        "excisionase", "xis", "directionality factor",
    ],

    # DNA replication/modification
    "dna_polymerase": [
        "dna polymerase", "dnap", "replicase",
        "primase", "helicase",
    ],
    "recombinase": [
        "recombinase", "recombination", "bet",
        "reda", "redb", "recombination protein",
    ],
    "methyltransferase": [
        "methyltransferase", "mtase", "methylase",
        "dam", "dcm",
    ],
}

# Morphotype inference from family/annotations
MORPHOTYPE_FAMILIES = {
    "Myoviridae": "myovirus",
    "Siphoviridae": "siphovirus",
    "Podoviridae": "podovirus",
    "Autographiviridae": "podovirus",
    "Drexlerviridae": "siphovirus",
    "Demerecviridae": "myovirus",
    "Ackermannviridae": "myovirus",
    "Herelleviridae": "myovirus",
    "Peduoviridae": "myovirus",
    "Straboviridae": "myovirus",
    "Schitoviridae": "podovirus",
    "Chaseviridae": "siphovirus",
}


@dataclass
class PhageFeatures:
    """
    Complete feature set for a single phage genome.

    Contains all features needed for ML model training.
    """

    # Identifiers
    phage_id: str
    accession: str = ""
    description: str = ""

    # Basic genomic metrics
    genome_length: int = 0
    gc_content: float = 0.0
    gene_density: float = 0.0  # genes per kb
    coding_density: float = 0.0  # fraction coding

    # Gene counts
    num_genes: int = 0
    num_hypothetical: int = 0
    num_trna: int = 0

    # Structural features - Host recognition
    has_tail_fiber: bool = False
    num_tail_fibers: int = 0
    has_tail_spike: bool = False
    num_tail_spikes: int = 0
    has_receptor_binding: bool = False
    num_rbps: int = 0
    has_depolymerase: bool = False

    # Structural features - Tail/baseplate
    has_baseplate: bool = False
    has_tail_tube: bool = False

    # Structural features - Capsid
    has_capsid: bool = False
    has_portal: bool = False
    has_terminase: bool = False

    # Lysis machinery
    has_endolysin: bool = False
    num_endolysins: int = 0
    has_holin: bool = False
    has_spanin: bool = False
    has_complete_lysis_module: bool = False  # endolysin + holin

    # Lifestyle markers
    has_integrase: bool = False
    has_repressor: bool = False
    has_excisionase: bool = False
    is_temperate: bool = False  # inferred from markers
    lifestyle: str = "unknown"

    # DNA modification
    has_methyltransferase: bool = False
    has_recombinase: bool = False

    # Taxonomy (from INPHARED or annotations)
    baltimore_group: str = ""
    family: str = ""
    subfamily: str = ""
    genus: str = ""
    species: str = ""
    morphotype: str = ""  # myovirus, siphovirus, podovirus

    # Host information (from INPHARED)
    host_genus: str = ""
    host_species: str = ""
    is_target_host: bool = False
    host_priority: int = 99

    # Cluster information
    cluster: str = ""
    subcluster: str = ""

    # Quality indicators
    is_complete: bool = True
    is_jumbophage: bool = False  # >200kb

    # Sequences for downstream analysis
    tail_fiber_seqs: list[str] = field(default_factory=list)
    rbp_seqs: list[str] = field(default_factory=list)
    endolysin_seqs: list[str] = field(default_factory=list)

    def __post_init__(self):
        """Compute derived features."""
        # Infer lifestyle
        if self.has_integrase or self.has_repressor:
            self.is_temperate = True
            self.lifestyle = "temperate"
        else:
            self.is_temperate = False
            self.lifestyle = "lytic"

        # Check complete lysis module
        self.has_complete_lysis_module = self.has_endolysin and self.has_holin

        # Check jumbophage
        self.is_jumbophage = self.genome_length >= 200000

        # Infer morphotype from family if not set
        if not self.morphotype and self.family:
            self.morphotype = MORPHOTYPE_FAMILIES.get(self.family, "unknown")

    def to_dict(self) -> dict:
        """Convert to dictionary (excluding sequence lists)."""
        return {
            "phage_id": self.phage_id,
            "accession": self.accession,
            "description": self.description,
            "genome_length": self.genome_length,
            "gc_content": self.gc_content,
            "gene_density": self.gene_density,
            "coding_density": self.coding_density,
            "num_genes": self.num_genes,
            "num_hypothetical": self.num_hypothetical,
            "num_trna": self.num_trna,
            "has_tail_fiber": self.has_tail_fiber,
            "num_tail_fibers": self.num_tail_fibers,
            "has_tail_spike": self.has_tail_spike,
            "num_tail_spikes": self.num_tail_spikes,
            "has_receptor_binding": self.has_receptor_binding,
            "num_rbps": self.num_rbps,
            "has_depolymerase": self.has_depolymerase,
            "has_baseplate": self.has_baseplate,
            "has_tail_tube": self.has_tail_tube,
            "has_capsid": self.has_capsid,
            "has_portal": self.has_portal,
            "has_terminase": self.has_terminase,
            "has_endolysin": self.has_endolysin,
            "num_endolysins": self.num_endolysins,
            "has_holin": self.has_holin,
            "has_spanin": self.has_spanin,
            "has_complete_lysis_module": self.has_complete_lysis_module,
            "has_integrase": self.has_integrase,
            "has_repressor": self.has_repressor,
            "has_excisionase": self.has_excisionase,
            "is_temperate": self.is_temperate,
            "lifestyle": self.lifestyle,
            "has_methyltransferase": self.has_methyltransferase,
            "has_recombinase": self.has_recombinase,
            "baltimore_group": self.baltimore_group,
            "family": self.family,
            "subfamily": self.subfamily,
            "genus": self.genus,
            "species": self.species,
            "morphotype": self.morphotype,
            "host_genus": self.host_genus,
            "host_species": self.host_species,
            "is_target_host": self.is_target_host,
            "host_priority": self.host_priority,
            "cluster": self.cluster,
            "subcluster": self.subcluster,
            "is_complete": self.is_complete,
            "is_jumbophage": self.is_jumbophage,
        }

    def to_ml_features(self) -> dict:
        """
        Convert to ML-ready feature dict.

        Returns only numerical/boolean features suitable for model input.
        """
        return {
            "genome_length": self.genome_length,
            "gc_content": self.gc_content,
            "gene_density": self.gene_density,
            "coding_density": self.coding_density,
            "num_genes": self.num_genes,
            "num_hypothetical": self.num_hypothetical,
            "num_trna": self.num_trna,
            "has_tail_fiber": int(self.has_tail_fiber),
            "num_tail_fibers": self.num_tail_fibers,
            "has_tail_spike": int(self.has_tail_spike),
            "num_tail_spikes": self.num_tail_spikes,
            "has_receptor_binding": int(self.has_receptor_binding),
            "num_rbps": self.num_rbps,
            "has_depolymerase": int(self.has_depolymerase),
            "has_baseplate": int(self.has_baseplate),
            "has_tail_tube": int(self.has_tail_tube),
            "has_capsid": int(self.has_capsid),
            "has_portal": int(self.has_portal),
            "has_terminase": int(self.has_terminase),
            "has_endolysin": int(self.has_endolysin),
            "num_endolysins": self.num_endolysins,
            "has_holin": int(self.has_holin),
            "has_spanin": int(self.has_spanin),
            "has_complete_lysis_module": int(self.has_complete_lysis_module),
            "has_integrase": int(self.has_integrase),
            "has_repressor": int(self.has_repressor),
            "has_excisionase": int(self.has_excisionase),
            "is_temperate": int(self.is_temperate),
            "has_methyltransferase": int(self.has_methyltransferase),
            "has_recombinase": int(self.has_recombinase),
            "is_jumbophage": int(self.is_jumbophage),
        }


def _product_matches(product: str, keywords: list[str]) -> bool:
    """Check if product annotation matches any keywords."""
    product_lower = product.lower()
    return any(k in product_lower for k in keywords)


def _detect_gene_categories(product: str) -> set[str]:
    """
    Detect all gene categories a product annotation matches.

    Args:
        product: Gene product annotation string

    Returns:
        Set of matched category names
    """
    matches = set()
    product_lower = product.lower()

    for category, keywords in GENE_KEYWORDS.items():
        if any(k in product_lower for k in keywords):
            matches.add(category)

    return matches


def extract_features_from_genbank(
    genbank_file: str | Path,
) -> list[PhageFeatures]:
    """
    Extract phage features from a GenBank file.

    Handles multi-record GenBank files (like INPHARED combined file).

    Args:
        genbank_file: Path to GenBank format file

    Returns:
        List of PhageFeatures objects, one per record
    """
    genbank_file = Path(genbank_file)

    if not genbank_file.exists():
        raise FileNotFoundError(f"GenBank file not found: {genbank_file}")

    logger.info(f"Extracting features from {genbank_file}")

    features_list = []
    count = 0

    for record in SeqIO.parse(genbank_file, "genbank"):
        features = _extract_from_record(record)
        features_list.append(features)
        count += 1

        if count % 1000 == 0:
            logger.info(f"Processed {count} records...")

    logger.info(f"Extracted features from {count} phage genomes")

    return features_list


def _extract_from_record(record: SeqRecord) -> PhageFeatures:
    """
    Extract features from a single SeqRecord.

    Args:
        record: BioPython SeqRecord object

    Returns:
        PhageFeatures object
    """
    # Initialize features
    features = PhageFeatures(
        phage_id=record.id,
        accession=record.id.split(".")[0],
        description=record.description,
        genome_length=len(record.seq),
        gc_content=calculate_gc(record.seq),
    )

    # Parse taxonomy from annotations
    if "taxonomy" in record.annotations:
        taxonomy = record.annotations["taxonomy"]
        for taxon in taxonomy:
            if taxon in MORPHOTYPE_FAMILIES:
                features.family = taxon
                features.morphotype = MORPHOTYPE_FAMILIES[taxon]
                break

    # Track coding sequence statistics
    cds_total_length = 0
    gene_products = []

    for feature in record.features:
        # Count tRNA genes
        if feature.type == "tRNA":
            features.num_trna += 1
            continue

        # Only process CDS features for gene analysis
        if feature.type != "CDS":
            continue

        features.num_genes += 1

        # Calculate coding density
        if feature.location:
            try:
                cds_total_length += abs(
                    int(feature.location.end) - int(feature.location.start)
                )
            except Exception:
                pass

        # Get product annotation
        product = feature.qualifiers.get("product", [""])[0]
        gene_products.append(product)

        # Check for hypothetical proteins
        if "hypothetical" in product.lower():
            features.num_hypothetical += 1

        # Detect gene categories
        categories = _detect_gene_categories(product)

        for category in categories:
            # Host recognition proteins
            if category == "tail_fiber":
                features.has_tail_fiber = True
                features.num_tail_fibers += 1
                seq = get_feature_sequence(feature, record)
                if seq:
                    features.tail_fiber_seqs.append(seq)

            elif category == "tail_spike":
                features.has_tail_spike = True
                features.num_tail_spikes += 1
                # Check for depolymerase activity
                if "depolymerase" in product.lower():
                    features.has_depolymerase = True

            elif category == "receptor_binding":
                features.has_receptor_binding = True
                features.num_rbps += 1
                seq = get_feature_sequence(feature, record)
                if seq:
                    features.rbp_seqs.append(seq)

            # Structural proteins
            elif category == "baseplate":
                features.has_baseplate = True
            elif category == "tail_tube":
                features.has_tail_tube = True
            elif category == "capsid":
                features.has_capsid = True
            elif category == "portal":
                features.has_portal = True
            elif category == "terminase":
                features.has_terminase = True

            # Lysis proteins
            elif category == "endolysin":
                features.has_endolysin = True
                features.num_endolysins += 1
                seq = get_feature_sequence(feature, record)
                if seq:
                    features.endolysin_seqs.append(seq)

            elif category == "holin":
                features.has_holin = True
            elif category == "spanin":
                features.has_spanin = True

            # Lifestyle markers
            elif category == "integrase":
                features.has_integrase = True
            elif category == "repressor":
                features.has_repressor = True
            elif category == "excisionase":
                features.has_excisionase = True

            # DNA modification
            elif category == "methyltransferase":
                features.has_methyltransferase = True
            elif category == "recombinase":
                features.has_recombinase = True

    # Calculate derived metrics
    if features.genome_length > 0:
        features.gene_density = features.num_genes / (features.genome_length / 1000)
        features.coding_density = cds_total_length / features.genome_length

    return features


def extract_phage_features(genbank_file: str | Path) -> pd.DataFrame:
    """
    Extract phage features from GenBank file and return as DataFrame.

    This is the main entry point for phage feature extraction.
    Compatible with the CLI script interface.

    Args:
        genbank_file: Path to GenBank file

    Returns:
        DataFrame with phage features
    """
    features_list = extract_features_from_genbank(genbank_file)
    return pd.DataFrame([f.to_dict() for f in features_list])


def enrich_with_inphared_metadata(
    features_df: pd.DataFrame,
    inphared_metadata: pd.DataFrame,
    accession_column: str = "accession",
) -> pd.DataFrame:
    """
    Enrich extracted features with INPHARED metadata.

    Adds taxonomy, host information, and cluster data from INPHARED.

    Args:
        features_df: DataFrame from extract_phage_features
        inphared_metadata: DataFrame from INPHAREDParser
        accession_column: Column name for accession in features_df

    Returns:
        Enriched DataFrame
    """
    # Normalize accession columns for matching
    features_df["_acc_norm"] = features_df[accession_column].str.split(".").str[0]

    if "accession" in inphared_metadata.columns:
        inphared_metadata = inphared_metadata.copy()
        inphared_metadata["_acc_norm"] = (
            inphared_metadata["accession"].str.split(".").str[0]
        )
    else:
        logger.warning("No accession column in INPHARED metadata")
        return features_df

    # Columns to merge from INPHARED
    merge_columns = [
        "_acc_norm",
        "host_genus", "host_species", "host_raw",
        "baltimore_group", "family", "subfamily", "genus", "species",
        "cluster", "subcluster",
        "is_target_host", "host_priority",
    ]

    # Filter to existing columns
    available_columns = [
        col for col in merge_columns
        if col in inphared_metadata.columns
    ]

    if len(available_columns) <= 1:
        logger.warning("No useful columns to merge from INPHARED")
        return features_df

    # Merge
    enriched = features_df.merge(
        inphared_metadata[available_columns],
        on="_acc_norm",
        how="left",
        suffixes=("", "_inphared"),
    )

    # Clean up
    enriched = enriched.drop(columns=["_acc_norm"], errors="ignore")

    # Fill in taxonomy from INPHARED where missing
    for col in ["family", "subfamily", "genus", "species", "host_genus", "host_species"]:
        inphared_col = f"{col}_inphared"
        if inphared_col in enriched.columns:
            enriched[col] = enriched[col].fillna(enriched[inphared_col])
            enriched = enriched.drop(columns=[inphared_col])

    logger.info(f"Enriched {len(enriched)} phages with INPHARED metadata")

    return enriched


def filter_phages_for_ml(
    features_df: pd.DataFrame,
    min_genome_length: int = 5000,
    max_genome_length: int = 500000,
    require_lysis_genes: bool = False,
    lytic_only: bool = False,
) -> pd.DataFrame:
    """
    Filter phages to those suitable for ML analysis.

    Args:
        features_df: DataFrame with phage features
        min_genome_length: Minimum genome size
        max_genome_length: Maximum genome size
        require_lysis_genes: Only keep phages with endolysin/holin
        lytic_only: Only keep lytic (non-temperate) phages

    Returns:
        Filtered DataFrame
    """
    filtered = features_df.copy()
    initial_count = len(filtered)

    # Genome size filter
    filtered = filtered[
        (filtered["genome_length"] >= min_genome_length) &
        (filtered["genome_length"] <= max_genome_length)
    ]
    logger.info(
        f"After size filter ({min_genome_length}-{max_genome_length}): "
        f"{len(filtered)}/{initial_count}"
    )

    # Lysis genes filter
    if require_lysis_genes:
        filtered = filtered[
            filtered["has_endolysin"] | filtered["has_holin"]
        ]
        logger.info(f"After lysis gene filter: {len(filtered)}")

    # Lifestyle filter
    if lytic_only:
        filtered = filtered[filtered["lifestyle"] == "lytic"]
        logger.info(f"After lytic-only filter: {len(filtered)}")

    return filtered


def export_sequences(
    features_list: list[PhageFeatures],
    output_dir: Path | str,
) -> dict[str, Path]:
    """
    Export extracted sequences to FASTA files.

    Args:
        features_list: List of PhageFeatures objects
        output_dir: Directory for output files

    Returns:
        Dict mapping sequence type to output path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {}

    # Export tail fiber sequences
    tail_fiber_records = []
    for features in features_list:
        for i, seq in enumerate(features.tail_fiber_seqs):
            tail_fiber_records.append(
                f">{features.phage_id}|tail_fiber_{i+1}\n{seq}\n"
            )

    if tail_fiber_records:
        tf_path = output_dir / "tail_fibers.fasta"
        with open(tf_path, "w") as f:
            f.writelines(tail_fiber_records)
        outputs["tail_fibers"] = tf_path
        logger.info(f"Exported {len(tail_fiber_records)} tail fiber sequences")

    # Export RBP sequences
    rbp_records = []
    for features in features_list:
        for i, seq in enumerate(features.rbp_seqs):
            rbp_records.append(
                f">{features.phage_id}|rbp_{i+1}\n{seq}\n"
            )

    if rbp_records:
        rbp_path = output_dir / "rbps.fasta"
        with open(rbp_path, "w") as f:
            f.writelines(rbp_records)
        outputs["rbps"] = rbp_path
        logger.info(f"Exported {len(rbp_records)} RBP sequences")

    # Export endolysin sequences
    endolysin_records = []
    for features in features_list:
        for i, seq in enumerate(features.endolysin_seqs):
            endolysin_records.append(
                f">{features.phage_id}|endolysin_{i+1}\n{seq}\n"
            )

    if endolysin_records:
        endo_path = output_dir / "endolysins.fasta"
        with open(endo_path, "w") as f:
            f.writelines(endolysin_records)
        outputs["endolysins"] = endo_path
        logger.info(f"Exported {len(endolysin_records)} endolysin sequences")

    return outputs


def compute_phage_statistics(features_df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for phage feature dataset.

    Args:
        features_df: DataFrame with phage features

    Returns:
        Dict with various statistics
    """
    stats = {
        "total_phages": len(features_df),
        "genome_length": {
            "min": features_df["genome_length"].min(),
            "max": features_df["genome_length"].max(),
            "mean": features_df["genome_length"].mean(),
            "median": features_df["genome_length"].median(),
        },
        "gc_content": {
            "min": features_df["gc_content"].min(),
            "max": features_df["gc_content"].max(),
            "mean": features_df["gc_content"].mean(),
        },
        "gene_counts": {
            "min": features_df["num_genes"].min(),
            "max": features_df["num_genes"].max(),
            "mean": features_df["num_genes"].mean(),
        },
        "lifestyle": features_df["lifestyle"].value_counts().to_dict(),
        "feature_prevalence": {},
    }

    # Calculate feature prevalence
    bool_columns = [
        "has_tail_fiber", "has_tail_spike", "has_receptor_binding",
        "has_endolysin", "has_holin", "has_spanin",
        "has_integrase", "has_repressor",
        "has_capsid", "has_portal", "has_terminase",
    ]

    for col in bool_columns:
        if col in features_df.columns:
            stats["feature_prevalence"][col] = (
                features_df[col].sum() / len(features_df) * 100
            )

    # Family distribution
    if "family" in features_df.columns:
        stats["by_family"] = features_df["family"].value_counts().head(10).to_dict()

    # Host distribution
    if "host_genus" in features_df.columns:
        stats["by_host"] = features_df["host_genus"].value_counts().head(10).to_dict()

    return stats


def print_phage_summary(features_df: pd.DataFrame) -> None:
    """Print human-readable summary of phage features."""
    stats = compute_phage_statistics(features_df)

    print("\n" + "=" * 60)
    print("Phage Feature Summary")
    print("=" * 60)

    print(f"\nTotal phages: {stats['total_phages']:,}")

    print("\nGenome length (bp):")
    for stat, value in stats["genome_length"].items():
        print(f"  {stat}: {value:,.0f}")

    print("\nGC content (%):")
    for stat, value in stats["gc_content"].items():
        print(f"  {stat}: {value:.1f}")

    print("\nLifestyle distribution:")
    for lifestyle, count in stats["lifestyle"].items():
        print(f"  {lifestyle}: {count:,}")

    print("\nFeature prevalence:")
    for feature, pct in sorted(
        stats["feature_prevalence"].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        feature_name = feature.replace("has_", "").replace("_", " ").title()
        print(f"  {feature_name}: {pct:.1f}%")

    if "by_family" in stats:
        print("\nTop viral families:")
        for family, count in list(stats["by_family"].items())[:5]:
            print(f"  {family}: {count:,}")

    if "by_host" in stats:
        print("\nTop host genera:")
        for host, count in list(stats["by_host"].items())[:5]:
            print(f"  {host}: {count:,}")

    print("\n" + "=" * 60)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for phage feature extraction."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract features from phage genomes"
    )

    parser.add_argument(
        "genbank", type=Path,
        help="GenBank file(s) to process"
    )
    parser.add_argument(
        "--output", "-o", type=Path,
        help="Output CSV path"
    )
    parser.add_argument(
        "--inphared-metadata", type=Path,
        help="INPHARED metadata TSV for enrichment"
    )
    parser.add_argument(
        "--sequences-dir", type=Path,
        help="Directory to export sequences (tail fibers, RBPs, etc.)"
    )
    parser.add_argument(
        "--lytic-only", action="store_true",
        help="Filter to lytic phages only"
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Print summary statistics"
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Extract features
    features_list = extract_features_from_genbank(args.genbank)
    df = pd.DataFrame([f.to_dict() for f in features_list])

    # Enrich with INPHARED if provided
    if args.inphared_metadata:
        inphared_df = pd.read_csv(args.inphared_metadata, sep="\t")
        df = enrich_with_inphared_metadata(df, inphared_df)

    # Filter if requested
    if args.lytic_only:
        df = df[df["lifestyle"] == "lytic"]

    # Export sequences if requested
    if args.sequences_dir:
        export_sequences(features_list, args.sequences_dir)

    # Print summary
    if args.summary:
        print_phage_summary(df)

    # Save output
    if args.output:
        df.to_csv(args.output, index=False)
        logger.info(f"Saved {len(df)} phage features to {args.output}")
    else:
        # Print basic info
        print(f"\nExtracted features from {len(df)} phages")
        if not args.summary:
            print("Use --output to save or --summary for details")


if __name__ == "__main__":
    main()
