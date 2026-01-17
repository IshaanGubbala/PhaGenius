"""
INPHARED metadata parser and enricher for PhaGenius.

This module handles:
- Parsing INPHARED TSV metadata files
- Extracting and normalizing host information
- Enriching phage records with taxonomy data
- Filtering phages by host relevance
- Mapping phage IDs to GenBank records

INPHARED provides curated metadata including:
- Accession numbers
- Host genus/species
- Taxonomy (Baltimore, family, subfamily, genus)
- Genome statistics (length, GC%, gene count)
- Quality metrics
- Lifestyle predictions (virulent/temperate)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd
from Bio import SeqIO

from .config import RAW_DIR

logger = logging.getLogger(__name__)


# =============================================================================
# INPHARED Column Mappings
# =============================================================================

# Expected columns in INPHARED metadata TSV
# Note: Column names may vary slightly between releases
INPHARED_COLUMNS = {
    "accession": ["Accession", "accession", "Genbank"],
    "description": ["Description", "description"],
    "classification": ["Classification", "classification"],
    "genome_length": ["Genome_Length", "genome_length", "Length"],
    "moltype": ["molGC", "Mol_type"],
    "gc_content": ["GC", "gc", "GC%"],
    "host": ["Host", "host"],
    "host_genus": ["Host_genus", "host_genus"],
    "host_species": ["Host_species", "host_species"],
    "lowest_taxa": ["Lowest_taxa", "lowest_taxa"],
    "baltimore": ["Baltimore_Group", "baltimore_group", "Baltimore"],
    "family": ["Family", "family"],
    "subfamily": ["Sub-family", "subfamily", "Subfamily"],
    "genus": ["Genus", "genus"],
    "species": ["Species", "species"],
    "jumbophage": ["Jumbophage", "jumbophage"],
    "lifestyle": ["Temperate", "temperate", "Lifestyle"],
    "cluster": ["Cluster", "cluster"],
    "subcluster": ["Subcluster", "subcluster"],
}

# Target bacterial hosts for LMIC-relevant pathogens
TARGET_HOST_GENERA = {
    "Klebsiella": {
        "priority": 1,
        "species": ["pneumoniae", "oxytoca", "aerogenes"],
        "relevance": "Carbapenem-resistant K. pneumoniae - WHO critical priority",
    },
    "Acinetobacter": {
        "priority": 1,
        "species": ["baumannii", "calcoaceticus"],
        "relevance": "Carbapenem-resistant A. baumannii - WHO critical priority",
    },
    "Pseudomonas": {
        "priority": 1,
        "species": ["aeruginosa"],
        "relevance": "Carbapenem-resistant P. aeruginosa - WHO critical priority",
    },
    "Escherichia": {
        "priority": 1,
        "species": ["coli"],
        "relevance": "ESBL/Carbapenem-resistant E. coli - WHO critical priority",
    },
    "Enterobacter": {
        "priority": 2,
        "species": ["cloacae", "hormaechei", "asburiae"],
        "relevance": "Carbapenem-resistant Enterobacter - WHO high priority",
    },
    "Salmonella": {
        "priority": 2,
        "species": ["enterica", "typhimurium", "typhi"],
        "relevance": "Fluoroquinolone-resistant Salmonella - WHO high priority",
    },
    "Staphylococcus": {
        "priority": 2,
        "species": ["aureus"],
        "relevance": "MRSA/VRSA - WHO high priority",
    },
    "Enterococcus": {
        "priority": 2,
        "species": ["faecium", "faecalis"],
        "relevance": "Vancomycin-resistant Enterococcus - WHO high priority",
    },
    "Vibrio": {
        "priority": 3,
        "species": ["cholerae"],
        "relevance": "Cholera - major LMIC burden",
    },
    "Shigella": {
        "priority": 3,
        "species": ["flexneri", "sonnei", "dysenteriae"],
        "relevance": "Dysentery - major LMIC burden",
    },
}


@dataclass
class PhageRecord:
    """
    Structured representation of a phage from INPHARED.

    Contains both raw metadata and normalized/computed fields.
    """

    accession: str
    description: str = ""

    # Genome properties
    genome_length: int = 0
    gc_content: float = 0.0
    mol_type: str = "dsDNA"

    # Host information
    host_raw: str = ""
    host_genus: str = ""
    host_species: str = ""

    # Taxonomy
    baltimore_group: str = ""
    family: str = ""
    subfamily: str = ""
    genus: str = ""
    species: str = ""

    # Additional annotations
    is_jumbophage: bool = False
    is_temperate: bool = False
    cluster: str = ""
    subcluster: str = ""

    # Computed fields
    is_target_host: bool = False
    host_priority: int = 99
    lifestyle: str = "unknown"

    # Quality metrics
    completeness: str = ""
    quality_score: float = 0.0

    def __post_init__(self):
        """Compute derived fields after initialization."""
        # Normalize lifestyle
        if self.is_temperate:
            self.lifestyle = "temperate"
        else:
            self.lifestyle = "lytic"

        # Check if host is a target pathogen
        if self.host_genus in TARGET_HOST_GENERA:
            self.is_target_host = True
            self.host_priority = TARGET_HOST_GENERA[self.host_genus]["priority"]

    def to_dict(self) -> dict:
        """Convert to dictionary for DataFrame creation."""
        return {
            "accession": self.accession,
            "description": self.description,
            "genome_length": self.genome_length,
            "gc_content": self.gc_content,
            "mol_type": self.mol_type,
            "host_raw": self.host_raw,
            "host_genus": self.host_genus,
            "host_species": self.host_species,
            "baltimore_group": self.baltimore_group,
            "family": self.family,
            "subfamily": self.subfamily,
            "genus": self.genus,
            "species": self.species,
            "is_jumbophage": self.is_jumbophage,
            "is_temperate": self.is_temperate,
            "lifestyle": self.lifestyle,
            "cluster": self.cluster,
            "subcluster": self.subcluster,
            "is_target_host": self.is_target_host,
            "host_priority": self.host_priority,
        }


@dataclass
class INPHAREDStats:
    """Statistics about the INPHARED dataset."""

    total_phages: int = 0
    target_host_phages: int = 0
    by_host_genus: dict = field(default_factory=dict)
    by_family: dict = field(default_factory=dict)
    by_lifestyle: dict = field(default_factory=dict)
    genome_length_stats: dict = field(default_factory=dict)
    gc_content_stats: dict = field(default_factory=dict)


class INPHAREDParser:
    """
    Parser for INPHARED metadata files.

    Handles:
    - Reading and normalizing INPHARED TSV files
    - Extracting host information
    - Filtering by target pathogens
    - Computing summary statistics
    """

    def __init__(
        self,
        metadata_path: Path | str | None = None,
        genbank_path: Path | str | None = None,
    ):
        """
        Initialize INPHARED parser.

        Args:
            metadata_path: Path to INPHARED TSV metadata file
            genbank_path: Path to INPHARED GenBank file (optional)
        """
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.genbank_path = Path(genbank_path) if genbank_path else None

        self._raw_df: pd.DataFrame | None = None
        self._parsed_records: list[PhageRecord] = []
        self._accession_to_record: dict[str, PhageRecord] = {}

    def _find_column(self, df: pd.DataFrame, column_key: str) -> str | None:
        """
        Find the actual column name in DataFrame for a given key.

        INPHARED column names can vary between releases.
        """
        possible_names = INPHARED_COLUMNS.get(column_key, [column_key])

        for name in possible_names:
            if name in df.columns:
                return name

        # Try case-insensitive match
        df_cols_lower = {col.lower(): col for col in df.columns}
        for name in possible_names:
            if name.lower() in df_cols_lower:
                return df_cols_lower[name.lower()]

        return None

    def _get_value(self, row: pd.Series, column_key: str, default="") -> str:
        """Safely get a value from a row using column key mapping."""
        col = self._find_column(self._raw_df, column_key)
        if col is None:
            return default

        value = row.get(col, default)
        if pd.isna(value):
            return default

        return str(value).strip()

    def _parse_host_info(self, host_string: str) -> tuple[str, str]:
        """
        Parse host string to extract genus and species.

        INPHARED host strings can be in various formats:
        - "Escherichia coli"
        - "Escherichia coli K-12"
        - "Pseudomonas phage host: P. aeruginosa"
        - "Unknown host"
        """
        if not host_string or host_string.lower() in ("unknown", "n/a", "na", ""):
            return "", ""

        # Clean up the string
        host = host_string.strip()

        # Remove common prefixes
        prefixes = ["host:", "Host:", "bacterium:", "Bacterium:"]
        for prefix in prefixes:
            if host.startswith(prefix):
                host = host[len(prefix):].strip()

        # Split into parts
        parts = host.split()

        if len(parts) == 0:
            return "", ""

        # First word is typically the genus
        genus = parts[0]

        # Handle abbreviated genus (e.g., "E. coli")
        if len(genus) <= 2 and genus.endswith("."):
            # Can't resolve abbreviated genus without context
            genus = genus.rstrip(".")

        # Second word (if present) is typically species
        species = ""
        if len(parts) > 1:
            species = parts[1].lower()
            # Remove strain designations
            if species in ("sp.", "sp", "spp.", "spp"):
                species = ""

        return genus, species

    def _parse_gc_content(self, gc_value) -> float:
        """Parse GC content, handling various formats."""
        if pd.isna(gc_value):
            return 0.0

        try:
            # Handle percentage strings like "45.6%"
            gc_str = str(gc_value).strip().rstrip("%")
            gc = float(gc_str)

            # If value is >1, assume it's a percentage
            if gc > 1:
                return gc
            else:
                # Convert fraction to percentage
                return gc * 100

        except (ValueError, TypeError):
            return 0.0

    def _parse_genome_length(self, length_value) -> int:
        """Parse genome length, handling various formats."""
        if pd.isna(length_value):
            return 0

        try:
            # Remove commas and other formatting
            length_str = str(length_value).replace(",", "").strip()
            return int(float(length_str))
        except (ValueError, TypeError):
            return 0

    def _parse_boolean(self, value, true_values=None) -> bool:
        """Parse boolean values from various formats."""
        if pd.isna(value):
            return False

        if true_values is None:
            true_values = ["yes", "true", "1", "y", "t"]

        return str(value).lower().strip() in true_values

    def load_metadata(self, path: Path | str | None = None) -> pd.DataFrame:
        """
        Load INPHARED metadata from TSV file.

        Args:
            path: Path to TSV file (uses instance path if not provided)

        Returns:
            Raw DataFrame with INPHARED metadata
        """
        if path:
            self.metadata_path = Path(path)

        if self.metadata_path is None:
            raise ValueError("No metadata path provided")

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        logger.info(f"Loading INPHARED metadata from {self.metadata_path}")

        self._raw_df = pd.read_csv(self.metadata_path, sep="\t", low_memory=False)

        logger.info(f"Loaded {len(self._raw_df)} phage records")
        logger.info(f"Columns: {list(self._raw_df.columns)}")

        return self._raw_df

    def parse_all(self) -> list[PhageRecord]:
        """
        Parse all records from loaded metadata.

        Returns:
            List of PhageRecord objects
        """
        if self._raw_df is None:
            self.load_metadata()

        self._parsed_records = []
        self._accession_to_record = {}

        for _, row in self._raw_df.iterrows():
            record = self._parse_row(row)
            self._parsed_records.append(record)
            self._accession_to_record[record.accession] = record

        logger.info(f"Parsed {len(self._parsed_records)} phage records")

        return self._parsed_records

    def _parse_row(self, row: pd.Series) -> PhageRecord:
        """Parse a single row from the metadata DataFrame."""
        # Get raw host and parse it
        host_raw = self._get_value(row, "host")
        host_genus_raw = self._get_value(row, "host_genus")
        host_species_raw = self._get_value(row, "host_species")

        # Use dedicated columns if available, otherwise parse from raw
        if host_genus_raw:
            host_genus = host_genus_raw
            host_species = host_species_raw
        else:
            host_genus, host_species = self._parse_host_info(host_raw)

        # Parse temperate/lifestyle
        temperate_val = self._get_value(row, "lifestyle")
        is_temperate = self._parse_boolean(temperate_val, ["yes", "true", "1", "temperate"])

        return PhageRecord(
            accession=self._get_value(row, "accession"),
            description=self._get_value(row, "description"),
            genome_length=self._parse_genome_length(
                row.get(self._find_column(self._raw_df, "genome_length"), 0)
            ),
            gc_content=self._parse_gc_content(
                row.get(self._find_column(self._raw_df, "gc_content"), 0)
            ),
            host_raw=host_raw,
            host_genus=host_genus,
            host_species=host_species,
            baltimore_group=self._get_value(row, "baltimore"),
            family=self._get_value(row, "family"),
            subfamily=self._get_value(row, "subfamily"),
            genus=self._get_value(row, "genus"),
            species=self._get_value(row, "species"),
            is_jumbophage=self._parse_boolean(
                row.get(self._find_column(self._raw_df, "jumbophage"), "no")
            ),
            is_temperate=is_temperate,
            cluster=self._get_value(row, "cluster"),
            subcluster=self._get_value(row, "subcluster"),
        )

    def filter_by_target_hosts(
        self,
        priority_threshold: int = 99,
    ) -> list[PhageRecord]:
        """
        Filter phages to those infecting target pathogens.

        Args:
            priority_threshold: Include phages with host priority <= threshold
                              (1 = critical, 2 = high, 3 = medium)

        Returns:
            Filtered list of PhageRecord objects
        """
        if not self._parsed_records:
            self.parse_all()

        filtered = [
            record for record in self._parsed_records
            if record.is_target_host and record.host_priority <= priority_threshold
        ]

        logger.info(
            f"Filtered to {len(filtered)} phages targeting priority {priority_threshold} hosts"
        )

        return filtered

    def filter_by_host_genus(self, genus: str) -> list[PhageRecord]:
        """
        Filter phages by host genus.

        Args:
            genus: Host genus name (case-insensitive)

        Returns:
            List of phages infecting the specified genus
        """
        if not self._parsed_records:
            self.parse_all()

        genus_lower = genus.lower()
        filtered = [
            record for record in self._parsed_records
            if record.host_genus.lower() == genus_lower
        ]

        logger.info(f"Found {len(filtered)} phages infecting {genus}")

        return filtered

    def filter_lytic_only(self) -> list[PhageRecord]:
        """
        Filter to lytic (virulent) phages only.

        Lytic phages are preferred for therapy as they don't integrate
        into the bacterial genome.
        """
        if not self._parsed_records:
            self.parse_all()

        lytic = [
            record for record in self._parsed_records
            if record.lifestyle == "lytic"
        ]

        logger.info(f"Found {len(lytic)} lytic phages")

        return lytic

    def get_record_by_accession(self, accession: str) -> PhageRecord | None:
        """Get a phage record by its accession number."""
        if not self._accession_to_record:
            self.parse_all()

        return self._accession_to_record.get(accession)

    def to_dataframe(
        self,
        records: list[PhageRecord] | None = None,
    ) -> pd.DataFrame:
        """
        Convert phage records to DataFrame.

        Args:
            records: List of records (uses all parsed if not provided)

        Returns:
            DataFrame with phage metadata
        """
        if records is None:
            if not self._parsed_records:
                self.parse_all()
            records = self._parsed_records

        return pd.DataFrame([r.to_dict() for r in records])

    def compute_statistics(self) -> INPHAREDStats:
        """
        Compute summary statistics about the dataset.

        Returns:
            INPHAREDStats object with dataset summary
        """
        if not self._parsed_records:
            self.parse_all()

        stats = INPHAREDStats(
            total_phages=len(self._parsed_records),
            target_host_phages=sum(
                1 for r in self._parsed_records if r.is_target_host
            ),
        )

        # Count by host genus
        for record in self._parsed_records:
            genus = record.host_genus or "Unknown"
            stats.by_host_genus[genus] = stats.by_host_genus.get(genus, 0) + 1

        # Count by family
        for record in self._parsed_records:
            family = record.family or "Unknown"
            stats.by_family[family] = stats.by_family.get(family, 0) + 1

        # Count by lifestyle
        for record in self._parsed_records:
            lifestyle = record.lifestyle
            stats.by_lifestyle[lifestyle] = stats.by_lifestyle.get(lifestyle, 0) + 1

        # Genome length statistics
        lengths = [r.genome_length for r in self._parsed_records if r.genome_length > 0]
        if lengths:
            stats.genome_length_stats = {
                "min": min(lengths),
                "max": max(lengths),
                "mean": sum(lengths) / len(lengths),
                "median": sorted(lengths)[len(lengths) // 2],
            }

        # GC content statistics
        gcs = [r.gc_content for r in self._parsed_records if r.gc_content > 0]
        if gcs:
            stats.gc_content_stats = {
                "min": min(gcs),
                "max": max(gcs),
                "mean": sum(gcs) / len(gcs),
                "median": sorted(gcs)[len(gcs) // 2],
            }

        return stats

    def print_summary(self) -> None:
        """Print a human-readable summary of the dataset."""
        stats = self.compute_statistics()

        print("\n" + "=" * 60)
        print("INPHARED Dataset Summary")
        print("=" * 60)

        print(f"\nTotal phages: {stats.total_phages:,}")
        print(f"Target host phages: {stats.target_host_phages:,}")

        print("\nPhages by host genus (top 15):")
        sorted_hosts = sorted(
            stats.by_host_genus.items(),
            key=lambda x: x[1],
            reverse=True
        )[:15]
        for genus, count in sorted_hosts:
            marker = "*" if genus in TARGET_HOST_GENERA else " "
            print(f"  {marker} {genus}: {count:,}")

        print("\nPhages by viral family (top 10):")
        sorted_families = sorted(
            stats.by_family.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        for family, count in sorted_families:
            print(f"    {family}: {count:,}")

        print("\nLifestyle distribution:")
        for lifestyle, count in stats.by_lifestyle.items():
            print(f"    {lifestyle}: {count:,}")

        print("\nGenome length (bp):")
        for stat, value in stats.genome_length_stats.items():
            print(f"    {stat}: {value:,.0f}")

        print("\nGC content (%):")
        for stat, value in stats.gc_content_stats.items():
            print(f"    {stat}: {value:.1f}")

        print("\n" + "=" * 60)


class GenBankEnricher:
    """
    Enrich phage records with data from GenBank files.

    Extracts additional features from the GenBank annotations
    that aren't in the INPHARED metadata TSV.
    """

    def __init__(self, genbank_path: Path | str):
        """
        Initialize GenBank enricher.

        Args:
            genbank_path: Path to INPHARED GenBank file
        """
        self.genbank_path = Path(genbank_path)
        self._records_by_accession: dict = {}

    def load_genbank(self) -> int:
        """
        Load GenBank records into memory.

        Returns:
            Number of records loaded
        """
        if not self.genbank_path.exists():
            raise FileNotFoundError(f"GenBank file not found: {self.genbank_path}")

        logger.info(f"Loading GenBank records from {self.genbank_path}")

        count = 0
        for record in SeqIO.parse(self.genbank_path, "genbank"):
            accession = record.id.split(".")[0]  # Remove version
            self._records_by_accession[accession] = record
            count += 1

            if count % 5000 == 0:
                logger.info(f"Loaded {count} GenBank records...")

        logger.info(f"Loaded {count} total GenBank records")

        return count

    def get_record(self, accession: str) -> object | None:
        """Get a GenBank record by accession."""
        # Try with and without version
        accession_base = accession.split(".")[0]

        return (
            self._records_by_accession.get(accession)
            or self._records_by_accession.get(accession_base)
        )

    def iter_records(self) -> Iterator[tuple[str, object]]:
        """Iterate over all loaded GenBank records."""
        for accession, record in self._records_by_accession.items():
            yield accession, record

    def extract_features(self, accession: str) -> dict | None:
        """
        Extract detailed features from a GenBank record.

        Returns:
            Dict with extracted features or None if not found
        """
        record = self.get_record(accession)
        if record is None:
            return None

        features = {
            "accession": accession,
            "genbank_description": record.description,
            "genbank_length": len(record.seq),
            "num_cds": 0,
            "num_trna": 0,
            "num_hypothetical": 0,
            "has_integrase": False,
            "has_tail_fiber": False,
            "has_rbp": False,
            "has_endolysin": False,
            "has_holin": False,
            "has_terminase": False,
            "has_portal": False,
            "has_capsid": False,
            "gene_products": [],
        }

        for feature in record.features:
            if feature.type == "CDS":
                features["num_cds"] += 1

                product = feature.qualifiers.get("product", [""])[0].lower()
                features["gene_products"].append(product)

                if "hypothetical" in product:
                    features["num_hypothetical"] += 1
                if "integrase" in product:
                    features["has_integrase"] = True
                if "tail fiber" in product or "tail fibre" in product:
                    features["has_tail_fiber"] = True
                if "receptor binding" in product or "rbp" in product:
                    features["has_rbp"] = True
                if "endolysin" in product or "lysin" in product:
                    features["has_endolysin"] = True
                if "holin" in product:
                    features["has_holin"] = True
                if "terminase" in product:
                    features["has_terminase"] = True
                if "portal" in product:
                    features["has_portal"] = True
                if "capsid" in product or "major head" in product:
                    features["has_capsid"] = True

            elif feature.type == "tRNA":
                features["num_trna"] += 1

        return features


def create_phage_feature_dataset(
    metadata_path: Path | str,
    genbank_path: Path | str | None = None,
    target_hosts_only: bool = False,
    lytic_only: bool = False,
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Create a comprehensive phage feature dataset from INPHARED data.

    This is the main entry point for creating ML-ready phage features.

    Args:
        metadata_path: Path to INPHARED metadata TSV
        genbank_path: Path to INPHARED GenBank file (optional, for enrichment)
        target_hosts_only: Filter to phages infecting target pathogens
        lytic_only: Filter to lytic phages only
        output_path: Path to save output CSV

    Returns:
        DataFrame with phage features
    """
    # Parse metadata
    parser = INPHAREDParser(metadata_path)
    parser.load_metadata()

    # Apply filters
    if target_hosts_only:
        records = parser.filter_by_target_hosts(priority_threshold=3)
    else:
        records = parser.parse_all()

    if lytic_only:
        records = [r for r in records if r.lifestyle == "lytic"]

    # Convert to DataFrame
    df = parser.to_dataframe(records)

    # Enrich with GenBank data if available
    if genbank_path:
        enricher = GenBankEnricher(genbank_path)

        try:
            enricher.load_genbank()

            enrichment_data = []
            for record in records:
                features = enricher.extract_features(record.accession)
                if features:
                    enrichment_data.append(features)

            if enrichment_data:
                enrich_df = pd.DataFrame(enrichment_data)
                # Merge on accession
                df = df.merge(
                    enrich_df.drop(columns=["gene_products"], errors="ignore"),
                    on="accession",
                    how="left",
                )

        except Exception as e:
            logger.warning(f"Could not enrich with GenBank data: {e}")

    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Saved phage features to {output_path}")

    return df


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for INPHARED parser."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Parse and analyze INPHARED phage database"
    )

    parser.add_argument(
        "metadata", type=Path,
        help="Path to INPHARED metadata TSV file"
    )
    parser.add_argument(
        "--genbank", type=Path,
        help="Path to INPHARED GenBank file for enrichment"
    )
    parser.add_argument(
        "--output", "-o", type=Path,
        help="Output CSV path"
    )
    parser.add_argument(
        "--target-hosts", action="store_true",
        help="Filter to target pathogen hosts only"
    )
    parser.add_argument(
        "--lytic-only", action="store_true",
        help="Filter to lytic phages only"
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Print dataset summary"
    )
    parser.add_argument(
        "--host-genus",
        help="Filter to specific host genus"
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Parse metadata
    inphared_parser = INPHAREDParser(args.metadata, args.genbank)
    inphared_parser.load_metadata()

    if args.summary:
        inphared_parser.parse_all()
        inphared_parser.print_summary()
        return

    if args.host_genus:
        records = inphared_parser.filter_by_host_genus(args.host_genus)
    elif args.target_hosts:
        records = inphared_parser.filter_by_target_hosts()
    else:
        records = inphared_parser.parse_all()

    if args.lytic_only:
        records = [r for r in records if r.lifestyle == "lytic"]

    print(f"\nFiltered to {len(records)} phages")

    if args.output:
        df = inphared_parser.to_dataframe(records)
        df.to_csv(args.output, index=False)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
