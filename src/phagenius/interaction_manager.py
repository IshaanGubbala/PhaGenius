"""
Interaction data management system for PhaGenius.

This module handles:
- Loading phage-bacteria interaction data from multiple sources
- Validating and standardizing interaction records
- Managing literature-extracted host range data
- Linking interactions to genomic data
- Quality control and deduplication
- Export to ML-ready formats

Interaction data comes from:
1. Published host range studies (manually extracted)
2. PhageScope computational predictions
3. Curated databases (e.g., PhagesDB)

The module ensures data quality through:
- Schema validation
- Accession verification
- Duplicate detection
- Confidence scoring
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

from .config import RAW_DIR, INTERACTIONS_DIR

logger = logging.getLogger(__name__)


# =============================================================================
# Enums and Constants
# =============================================================================

class InteractionType(Enum):
    """Type of phage-bacteria interaction."""
    LYSIS = "lysis"             # Clear lysis / productive infection
    NO_LYSIS = "no_lysis"       # No infection
    TURBID = "turbid"           # Turbid plaques (possible lysogeny)
    WEAK = "weak"               # Weak/small plaques
    UNKNOWN = "unknown"         # Unknown/not tested


class DataSource(Enum):
    """Source type for interaction data."""
    LITERATURE = "literature"           # Extracted from published papers
    PHAGESCOPE = "phagescope"           # PhageScope predictions
    PHAGESDB = "phagesdb"               # PhagesDB curated data
    EXPERIMENTAL = "experimental"        # Original experimental data
    COMPUTED = "computed"               # Computationally predicted


class ConfidenceLevel(Enum):
    """Confidence level for interaction data."""
    HIGH = "high"           # Multiple sources confirm, clear result
    MEDIUM = "medium"       # Single source, clear result
    LOW = "low"             # Ambiguous result or questionable source
    COMPUTED = "computed"   # Computationally predicted, needs validation


# Mapping from various notation systems to InteractionType
INTERACTION_VALUE_MAP = {
    # Positive (lysis)
    "+": InteractionType.LYSIS,
    "++": InteractionType.LYSIS,
    "+++": InteractionType.LYSIS,
    "++++": InteractionType.LYSIS,
    "positive": InteractionType.LYSIS,
    "lysis": InteractionType.LYSIS,
    "clear": InteractionType.LYSIS,
    "productive": InteractionType.LYSIS,
    "1": InteractionType.LYSIS,
    "1.0": InteractionType.LYSIS,
    "yes": InteractionType.LYSIS,
    "y": InteractionType.LYSIS,
    "s": InteractionType.LYSIS,  # Sensitive
    "cl": InteractionType.LYSIS,  # Clear lysis

    # Negative (no lysis)
    "-": InteractionType.NO_LYSIS,
    "negative": InteractionType.NO_LYSIS,
    "no lysis": InteractionType.NO_LYSIS,
    "resistant": InteractionType.NO_LYSIS,
    "no": InteractionType.NO_LYSIS,
    "n": InteractionType.NO_LYSIS,
    "r": InteractionType.NO_LYSIS,  # Resistant
    "0": InteractionType.NO_LYSIS,
    "0.0": InteractionType.NO_LYSIS,

    # Turbid/weak
    "turbid": InteractionType.TURBID,
    "t": InteractionType.TURBID,
    "weak": InteractionType.WEAK,
    "w": InteractionType.WEAK,
    "+/-": InteractionType.WEAK,
    "0.5": InteractionType.WEAK,

    # Unknown
    "?": InteractionType.UNKNOWN,
    "nd": InteractionType.UNKNOWN,
    "nt": InteractionType.UNKNOWN,  # Not tested
    "na": InteractionType.UNKNOWN,
    "": InteractionType.UNKNOWN,
}


# Required columns in interaction data
REQUIRED_COLUMNS = ["phage_id", "bacteria_id", "interaction"]
RECOMMENDED_COLUMNS = [
    "phage_accession",
    "bacteria_accession",
    "source_paper",
    "source_doi",
    "source_year",
    "confidence",
    "notes",
]


@dataclass
class InteractionRecord:
    """
    A single phage-bacteria interaction record.

    Represents one data point: whether a specific phage can
    infect a specific bacterial strain.
    """

    # Core identifiers
    phage_id: str
    bacteria_id: str

    # Interaction result
    interaction_type: InteractionType
    interaction_value: float  # 0.0-1.0 scale for ML

    # Optional accessions (for linking to genomes)
    phage_accession: str = ""
    bacteria_accession: str = ""

    # Taxonomic information (for species-level matching)
    bacteria_species: str = ""  # e.g., "Klebsiella pneumoniae"
    phage_family: str = ""  # e.g., "Myoviridae"
    phage_genus: str = ""  # e.g., "Tequatrovirus"

    # Source information
    source: DataSource = DataSource.LITERATURE
    source_paper: str = ""
    source_doi: str = ""
    source_year: int | None = None
    source_table: str = ""  # e.g., "Table S2", "Figure 3A"

    # Quality metrics
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    replicate_count: int = 1
    notes: str = ""

    # Computed fields
    record_hash: str = ""
    created_at: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        """Compute derived fields."""
        # Generate unique hash for deduplication
        hash_input = f"{self.phage_id}|{self.bacteria_id}|{self.source_paper}"
        self.record_hash = hashlib.md5(hash_input.encode()).hexdigest()[:12]

        # Set interaction value based on type
        if self.interaction_value == 0 and self.interaction_type != InteractionType.NO_LYSIS:
            type_to_value = {
                InteractionType.LYSIS: 1.0,
                InteractionType.NO_LYSIS: 0.0,
                InteractionType.TURBID: 0.5,
                InteractionType.WEAK: 0.3,
                InteractionType.UNKNOWN: -1.0,
            }
            self.interaction_value = type_to_value.get(
                self.interaction_type, -1.0
            )

    @property
    def is_positive(self) -> bool:
        """Check if this is a positive (killing) interaction."""
        return self.interaction_type == InteractionType.LYSIS

    @property
    def is_negative(self) -> bool:
        """Check if this is a negative (no killing) interaction."""
        return self.interaction_type == InteractionType.NO_LYSIS

    @property
    def is_binary(self) -> bool:
        """Check if interaction is clearly positive or negative."""
        return self.interaction_type in (
            InteractionType.LYSIS,
            InteractionType.NO_LYSIS,
        )

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "phage_id": self.phage_id,
            "bacteria_id": self.bacteria_id,
            "interaction_type": self.interaction_type.value,
            "interaction": self.interaction_value,
            "phage_accession": self.phage_accession,
            "bacteria_accession": self.bacteria_accession,
            "bacteria_species": self.bacteria_species,
            "phage_family": self.phage_family,
            "phage_genus": self.phage_genus,
            "source": self.source.value,
            "source_paper": self.source_paper,
            "source_doi": self.source_doi,
            "source_year": self.source_year,
            "source_table": self.source_table,
            "confidence": self.confidence.value,
            "replicate_count": self.replicate_count,
            "notes": self.notes,
            "record_hash": self.record_hash,
        }


@dataclass
class InteractionDataset:
    """
    A collection of interaction records from a single source.

    Represents all host range data from one paper or database.
    """

    name: str
    source: DataSource
    records: list[InteractionRecord] = field(default_factory=list)

    # Metadata
    paper_title: str = ""
    paper_doi: str = ""
    paper_year: int | None = None
    authors: list[str] = field(default_factory=list)
    pathogen: str = ""  # Target pathogen species

    # Quality metrics
    n_phages: int = 0
    n_strains: int = 0
    n_positive: int = 0
    n_negative: int = 0

    def __post_init__(self):
        """Compute statistics."""
        self._compute_stats()

    def _compute_stats(self):
        """Compute dataset statistics."""
        if not self.records:
            return

        phages = set(r.phage_id for r in self.records)
        strains = set(r.bacteria_id for r in self.records)

        self.n_phages = len(phages)
        self.n_strains = len(strains)
        self.n_positive = sum(1 for r in self.records if r.is_positive)
        self.n_negative = sum(1 for r in self.records if r.is_negative)

    def add_record(self, record: InteractionRecord) -> None:
        """Add a record to the dataset."""
        self.records.append(record)
        self._compute_stats()

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame."""
        return pd.DataFrame([r.to_dict() for r in self.records])


@dataclass
class LiteratureSource:
    """
    Metadata about a published paper for interaction extraction.

    Used to track which papers have been processed and their quality.
    """

    paper_id: str  # Short identifier (e.g., "Philipson2018")
    title: str
    doi: str
    year: int
    authors: list[str]

    # Target information
    pathogen: str  # e.g., "Klebsiella pneumoniae"
    n_phages: int = 0
    n_strains: int = 0

    # Extraction status
    extracted: bool = False
    extraction_date: datetime | None = None
    extracted_by: str = ""
    notes: str = ""

    # Quality indicators
    has_genbank_accessions: bool = False
    has_strain_metadata: bool = False
    data_location: str = ""  # e.g., "Table S2", "Supplementary Data"

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "doi": self.doi,
            "year": self.year,
            "authors": self.authors,
            "pathogen": self.pathogen,
            "n_phages": self.n_phages,
            "n_strains": self.n_strains,
            "extracted": self.extracted,
            "extraction_date": self.extraction_date.isoformat() if self.extraction_date else None,
            "extracted_by": self.extracted_by,
            "notes": self.notes,
            "has_genbank_accessions": self.has_genbank_accessions,
            "has_strain_metadata": self.has_strain_metadata,
            "data_location": self.data_location,
        }


# =============================================================================
# Tier 1 Literature Sources (High-Value Papers)
# =============================================================================

TIER1_PAPERS = [
    LiteratureSource(
        paper_id="Philipson2018",
        title="Characterizing Phage Genomes for Therapeutic Applications",
        doi="10.3390/v10040188",
        year=2018,
        authors=["Philipson", "C.W.", "et al."],
        pathogen="Klebsiella pneumoniae",
        n_phages=30,
        n_strains=77,
        data_location="Supplementary Table S2",
        has_genbank_accessions=True,
    ),
    LiteratureSource(
        paper_id="GordilloAltamirano2021",
        title="Phage Therapy in the Post-Antibiotic Era",
        doi="10.1128/CMR.00066-21",
        year=2021,
        authors=["Gordillo Altamirano", "F.", "et al."],
        pathogen="Acinetobacter baumannii",
        n_phages=80,
        n_strains=100,
        data_location="Supplementary Data",
        has_genbank_accessions=True,
    ),
    LiteratureSource(
        paper_id="Townsend2021",
        title="Isolation and Characterization of Klebsiella Phages",
        doi="10.3389/fmicb.2021.658428",
        year=2021,
        authors=["Townsend", "E.M.", "et al."],
        pathogen="Klebsiella pneumoniae",
        n_phages=67,
        n_strains=138,
        data_location="Supplementary Table 1",
        has_genbank_accessions=True,
    ),
    LiteratureSource(
        paper_id="Hua2022",
        title="Pseudomonas Phages for Clinical Applications",
        doi="10.3390/v14020196",
        year=2022,
        authors=["Hua", "Y.", "et al."],
        pathogen="Pseudomonas aeruginosa",
        n_phages=60,
        n_strains=90,
        data_location="Table 2",
        has_genbank_accessions=True,
    ),
    LiteratureSource(
        paper_id="Manohar2019",
        title="E. coli Phage Host Range Characterization",
        doi="10.3389/fmicb.2019.00114",
        year=2019,
        authors=["Manohar", "P.", "et al."],
        pathogen="Escherichia coli",
        n_phages=34,
        n_strains=50,
        data_location="Supplementary Table S1",
        has_genbank_accessions=True,
    ),
    LiteratureSource(
        paper_id="Lood2020",
        title="Genomic Characterization of Klebsiella Phages",
        doi="10.1128/AAC.00542-20",
        year=2020,
        authors=["Lood", "C.", "et al."],
        pathogen="Klebsiella pneumoniae",
        n_phages=24,
        n_strains=66,
        data_location="Table S3",
        has_genbank_accessions=True,
    ),
    LiteratureSource(
        paper_id="Hesse2020",
        title="Klebsiella Phage Cocktail Development",
        doi="10.1073/pnas.2004901117",
        year=2020,
        authors=["Hesse", "S.", "et al."],
        pathogen="Klebsiella pneumoniae",
        n_phages=12,
        n_strains=48,
        data_location="SI Appendix",
        has_genbank_accessions=True,
    ),
]


# =============================================================================
# Interaction Manager
# =============================================================================

class InteractionManager:
    """
    Central manager for all phage-bacteria interaction data.

    Handles:
    - Loading from multiple sources
    - Validation and quality control
    - Deduplication
    - Export to ML-ready formats
    """

    def __init__(
        self,
        data_dir: Path | None = None,
    ):
        """
        Initialize interaction manager.

        Args:
            data_dir: Directory for interaction data files
        """
        self.data_dir = data_dir or INTERACTIONS_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self._datasets: dict[str, InteractionDataset] = {}
        self._all_records: list[InteractionRecord] = []
        self._deduped: bool = False

        # Literature tracking
        self._sources: dict[str, LiteratureSource] = {}
        for paper in TIER1_PAPERS:
            self._sources[paper.paper_id] = paper

    def add_dataset(self, dataset: InteractionDataset) -> None:
        """Add a dataset to the manager."""
        self._datasets[dataset.name] = dataset
        self._all_records.extend(dataset.records)
        self._deduped = False

    def load_csv(
        self,
        filepath: Path | str,
        source_name: str | None = None,
        source_paper: str | None = None,
    ) -> InteractionDataset:
        """
        Load interaction data from CSV file.

        Expected columns:
        - phage_id: Phage identifier
        - bacteria_id: Bacterial strain identifier
        - interaction: Interaction result (+, -, 1, 0, etc.)

        Optional columns:
        - phage_accession: GenBank accession
        - bacteria_accession: GenBank/assembly accession
        - source_paper: Paper identifier
        - notes: Any notes

        Args:
            filepath: Path to CSV file
            source_name: Name for this dataset
            source_paper: Paper ID for all records

        Returns:
            Loaded InteractionDataset
        """
        filepath = Path(filepath)
        source_name = source_name or filepath.stem

        logger.info(f"Loading interactions from {filepath}")

        df = pd.read_csv(filepath)
        df = self._normalize_interaction_columns(df)

        # Validate required columns
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Parse records
        records = []
        for _, row in df.iterrows():
            record = self._parse_row(row, source_paper)
            if record:
                records.append(record)

        # Create dataset
        dataset = InteractionDataset(
            name=source_name,
            source=DataSource.LITERATURE,
            records=records,
            paper_title=source_paper or "",
        )

        self.add_dataset(dataset)

        logger.info(
            f"Loaded {len(records)} interactions "
            f"({dataset.n_phages} phages x {dataset.n_strains} strains)"
        )

        return dataset

    def load_dataframe(
        self,
        df: pd.DataFrame,
        source_name: str,
        source_paper: str | None = None,
    ) -> InteractionDataset:
        """
        Load interaction data from a DataFrame.

        Expected columns:
        - phage_id
        - bacteria_id
        - interaction
        """
        df = self._normalize_interaction_columns(df)
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        records = []
        for _, row in df.iterrows():
            record = self._parse_row(row, source_paper)
            if record:
                records.append(record)

        dataset = InteractionDataset(
            name=source_name,
            source=DataSource.LITERATURE,
            records=records,
            paper_title=source_paper or source_name,
        )

        self.add_dataset(dataset)
        logger.info(
            "Loaded %d interactions from dataframe (%d phages x %d strains)",
            len(records),
            dataset.n_phages,
            dataset.n_strains,
        )

        return dataset

    def _parse_row(
        self,
        row: pd.Series,
        default_source: str | None = None,
    ) -> InteractionRecord | None:
        """Parse a row from CSV into an InteractionRecord."""
        phage_id = str(row.get("phage_id", "")).strip()
        bacteria_id = str(row.get("bacteria_id", "")).strip()

        if not phage_id or not bacteria_id:
            logger.warning(f"Skipping row with missing IDs: {row}")
            return None

        # Parse interaction value
        interaction_raw = str(
            row.get(
                "interaction",
                row.get("interaction_result", row.get("interaction_type", "")),
            )
        ).strip().lower()
        interaction_type = INTERACTION_VALUE_MAP.get(
            interaction_raw, InteractionType.UNKNOWN
        )

        if interaction_type == InteractionType.UNKNOWN and interaction_raw:
            logger.warning(f"Unknown interaction value: {interaction_raw}")

        # Get optional fields
        source_paper = str(row.get("source_paper", default_source or "")).strip()

        return InteractionRecord(
            phage_id=phage_id,
            bacteria_id=bacteria_id,
            interaction_type=interaction_type,
            interaction_value=0,  # Will be computed in __post_init__
            phage_accession=str(row.get("phage_accession", "")).strip(),
            bacteria_accession=str(row.get("bacteria_accession", "")).strip(),
            bacteria_species=str(row.get("bacteria_species", "")).strip(),
            phage_family=str(row.get("phage_family", "")).strip(),
            phage_genus=str(row.get("phage_genus", "")).strip(),
            source_paper=source_paper,
            source_doi=str(row.get("source_doi", "")).strip(),
            notes=str(row.get("notes", "")).strip(),
        )

    @staticmethod
    def _normalize_interaction_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize interaction column naming across sources."""
        if "interaction" in df.columns:
            return df

        for alt in ("interaction_result", "interaction_type", "result", "outcome"):
            if alt in df.columns:
                df = df.copy()
                df["interaction"] = df[alt]
                return df

        return df

    def load_host_range_matrix(
        self,
        filepath: Path | str,
        source_paper: str,
        phage_axis: str = "rows",  # "rows" or "columns"
    ) -> InteractionDataset:
        """
        Load host range data from a matrix format.

        Many papers present host range as a matrix with:
        - Phages as rows (or columns)
        - Bacterial strains as columns (or rows)
        - +/- or 1/0 in cells

        Args:
            filepath: Path to CSV/Excel file with matrix
            source_paper: Paper identifier
            phage_axis: Whether phages are rows or columns

        Returns:
            Loaded InteractionDataset
        """
        filepath = Path(filepath)

        # Load based on file type
        if filepath.suffix in (".xlsx", ".xls"):
            df = pd.read_excel(filepath, index_col=0)
        else:
            df = pd.read_csv(filepath, index_col=0)

        # Transpose if needed
        if phage_axis == "columns":
            df = df.T

        # Now phages are rows, strains are columns
        records = []

        for phage_id in df.index:
            for bacteria_id in df.columns:
                value = df.loc[phage_id, bacteria_id]

                # Skip empty cells
                if pd.isna(value):
                    continue

                # Parse value
                value_str = str(value).strip().lower()
                interaction_type = INTERACTION_VALUE_MAP.get(
                    value_str, InteractionType.UNKNOWN
                )

                if interaction_type == InteractionType.UNKNOWN:
                    continue

                records.append(InteractionRecord(
                    phage_id=str(phage_id).strip(),
                    bacteria_id=str(bacteria_id).strip(),
                    interaction_type=interaction_type,
                    interaction_value=0,
                    source_paper=source_paper,
                ))

        dataset = InteractionDataset(
            name=f"{source_paper}_matrix",
            source=DataSource.LITERATURE,
            records=records,
            paper_title=source_paper,
        )

        self.add_dataset(dataset)

        logger.info(
            f"Loaded {len(records)} interactions from matrix "
            f"({dataset.n_phages} phages x {dataset.n_strains} strains)"
        )

        return dataset

    def load_all_from_directory(
        self,
        directory: Path | str | None = None,
    ) -> list[InteractionDataset]:
        """
        Load all CSV files from a directory (including subdirectories).

        Args:
            directory: Directory containing CSV files

        Returns:
            List of loaded datasets
        """
        directory = Path(directory) if directory else self.data_dir

        datasets = []
        # Search recursively in subdirectories too
        for csv_file in directory.glob("**/*.csv"):
            if csv_file.name.startswith("_"):
                continue  # Skip internal files

            try:
                dataset = self.load_csv(csv_file)
                datasets.append(dataset)
                logger.info(f"Loaded {len(dataset.records)} interactions from {csv_file.name}")
            except Exception as e:
                logger.error(f"Failed to load {csv_file}: {e}")

        if not datasets:
            logger.warning(f"No CSV files found in {directory} or subdirectories")

        return datasets

    def deduplicate(self) -> int:
        """
        Remove duplicate interaction records.

        Duplicates are identified by:
        1. Same phage_id + bacteria_id + source_paper (exact duplicate)
        2. Same phage_id + bacteria_id from different sources (merge)

        For conflicts, higher confidence records take precedence.

        Returns:
            Number of duplicates removed
        """
        if self._deduped:
            return 0

        original_count = len(self._all_records)

        # Group by phage-bacteria pair
        pair_groups: dict[tuple, list[InteractionRecord]] = {}
        for record in self._all_records:
            key = (record.phage_id, record.bacteria_id)
            if key not in pair_groups:
                pair_groups[key] = []
            pair_groups[key].append(record)

        # Merge duplicates
        deduped_records = []
        conflicts = 0

        for (phage_id, bacteria_id), group in pair_groups.items():
            if len(group) == 1:
                deduped_records.append(group[0])
                continue

            # Multiple records for same pair
            # Check for conflicting results
            positive = [r for r in group if r.is_positive]
            negative = [r for r in group if r.is_negative]

            if positive and negative:
                # Conflict! Log and take higher confidence
                conflicts += 1
                logger.warning(
                    f"Conflicting results for {phage_id}/{bacteria_id}: "
                    f"{len(positive)} positive, {len(negative)} negative"
                )

                # Prefer high confidence, then more recent
                all_records = positive + negative
                best = max(
                    all_records,
                    key=lambda r: (
                        r.confidence == ConfidenceLevel.HIGH,
                        r.source_year or 0,
                        r.replicate_count,
                    )
                )
                best.notes += f" [CONFLICT: {len(group)} records]"
                deduped_records.append(best)
            else:
                # No conflict, merge metadata from multiple sources
                representative = group[0]
                representative.replicate_count = len(group)
                representative.notes += f" [CONFIRMED: {len(group)} sources]"
                if len(group) > 1:
                    representative.confidence = ConfidenceLevel.HIGH
                deduped_records.append(representative)

        self._all_records = deduped_records
        self._deduped = True

        removed = original_count - len(deduped_records)
        logger.info(
            f"Deduplication: {original_count} -> {len(deduped_records)} "
            f"({removed} removed, {conflicts} conflicts)"
        )

        return removed

    def filter_binary_only(self) -> list[InteractionRecord]:
        """
        Get only clearly positive or negative interactions.

        Removes turbid, weak, and unknown interactions.
        """
        return [r for r in self._all_records if r.is_binary]

    def filter_by_confidence(
        self,
        min_confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM,
    ) -> list[InteractionRecord]:
        """Filter records by minimum confidence level."""
        confidence_order = [
            ConfidenceLevel.HIGH,
            ConfidenceLevel.MEDIUM,
            ConfidenceLevel.LOW,
            ConfidenceLevel.COMPUTED,
        ]

        min_idx = confidence_order.index(min_confidence)
        allowed = confidence_order[:min_idx + 1]

        return [r for r in self._all_records if r.confidence in allowed]

    def filter_by_pathogen(
        self,
        pathogen: str,
    ) -> list[InteractionRecord]:
        """
        Filter records by target pathogen.

        Args:
            pathogen: Pathogen name or keyword (e.g., "Klebsiella")
        """
        pathogen_lower = pathogen.lower()

        matching_papers = [
            source.paper_id
            for source in self._sources.values()
            if pathogen_lower in source.pathogen.lower()
        ]

        return [
            r for r in self._all_records
            if r.source_paper in matching_papers
        ]

    def get_statistics(self) -> dict:
        """
        Get comprehensive statistics about the interaction data.

        Returns:
            Dict with various statistics
        """
        if not self._deduped:
            self.deduplicate()

        total = len(self._all_records)
        binary = self.filter_binary_only()
        positive = sum(1 for r in self._all_records if r.is_positive)
        negative = sum(1 for r in self._all_records if r.is_negative)

        phages = set(r.phage_id for r in self._all_records)
        strains = set(r.bacteria_id for r in self._all_records)

        by_source = {}
        for r in self._all_records:
            by_source[r.source_paper] = by_source.get(r.source_paper, 0) + 1

        by_confidence = {}
        for r in self._all_records:
            key = r.confidence.value
            by_confidence[key] = by_confidence.get(key, 0) + 1

        return {
            "total_interactions": total,
            "binary_interactions": len(binary),
            "positive_interactions": positive,
            "negative_interactions": negative,
            "positive_ratio": positive / total if total > 0 else 0,
            "unique_phages": len(phages),
            "unique_strains": len(strains),
            "by_source": by_source,
            "by_confidence": by_confidence,
            "datasets_loaded": len(self._datasets),
        }

    def to_dataframe(
        self,
        binary_only: bool = True,
        include_metadata: bool = True,
    ) -> pd.DataFrame:
        """
        Export all interactions as a DataFrame.

        Args:
            binary_only: Include only positive/negative interactions
            include_metadata: Include source and confidence columns

        Returns:
            DataFrame with interaction data
        """
        if not self._deduped:
            self.deduplicate()

        records = self.filter_binary_only() if binary_only else self._all_records

        df = pd.DataFrame([r.to_dict() for r in records])

        if not include_metadata:
            df = df[[
                "phage_id",
                "bacteria_id",
                "interaction",
                "phage_accession",
                "bacteria_accession",
            ]]

        return df

    def save(
        self,
        output_path: Path | str | None = None,
        binary_only: bool = True,
    ) -> Path:
        """
        Save interaction data to CSV.

        Args:
            output_path: Output file path
            binary_only: Save only binary interactions

        Returns:
            Path to saved file
        """
        if output_path is None:
            output_path = self.data_dir / "interactions_combined.csv"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        df = self.to_dataframe(binary_only=binary_only)

        if df.empty:
            columns = REQUIRED_COLUMNS + [
                col for col in RECOMMENDED_COLUMNS if col not in REQUIRED_COLUMNS
            ]
            df = pd.DataFrame(columns=columns)

        df.to_csv(output_path, index=False)

        logger.info(f"Saved {len(df)} interactions to {output_path}")

        return output_path

    def save_manifest(self, output_path: Path | str | None = None) -> Path:
        """
        Save a manifest of all loaded datasets.

        Args:
            output_path: Output file path

        Returns:
            Path to saved manifest
        """
        if output_path is None:
            output_path = self.data_dir / "datasets_manifest.json"
        else:
            output_path = Path(output_path)

        manifest = {
            "generated_at": datetime.now().isoformat(),
            "statistics": self.get_statistics(),
            "sources": {
                paper_id: source.to_dict()
                for paper_id, source in self._sources.items()
            },
            "datasets": [
                {
                    "name": ds.name,
                    "source": ds.source.value,
                    "n_records": len(ds.records),
                    "n_phages": ds.n_phages,
                    "n_strains": ds.n_strains,
                    "n_positive": ds.n_positive,
                    "n_negative": ds.n_negative,
                }
                for ds in self._datasets.values()
            ],
        }

        with open(output_path, "w") as f:
            json.dump(manifest, f, indent=2)

        return output_path

    def print_summary(self) -> None:
        """Print a human-readable summary."""
        stats = self.get_statistics()

        print("\n" + "=" * 60)
        print("Interaction Data Summary")
        print("=" * 60)

        print(f"\nTotal interactions: {stats['total_interactions']:,}")
        print(f"Binary interactions: {stats['binary_interactions']:,}")
        print(f"  - Positive: {stats['positive_interactions']:,}")
        print(f"  - Negative: {stats['negative_interactions']:,}")
        print(f"  - Positive ratio: {stats['positive_ratio']:.1%}")

        print(f"\nUnique phages: {stats['unique_phages']:,}")
        print(f"Unique strains: {stats['unique_strains']:,}")

        print("\nBy source:")
        for source, count in sorted(
            stats['by_source'].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            print(f"  {source}: {count:,}")

        print("\nBy confidence:")
        for conf, count in stats['by_confidence'].items():
            print(f"  {conf}: {count:,}")

        print("\n" + "=" * 60)

    def get_literature_sources(self) -> list[LiteratureSource]:
        """Get list of known literature sources."""
        return list(self._sources.values())

    def mark_source_extracted(
        self,
        paper_id: str,
        extracted_by: str = "",
    ) -> None:
        """Mark a literature source as extracted."""
        if paper_id in self._sources:
            self._sources[paper_id].extracted = True
            self._sources[paper_id].extraction_date = datetime.now()
            self._sources[paper_id].extracted_by = extracted_by


# =============================================================================
# Data Extraction Helpers
# =============================================================================

def create_extraction_template(
    paper_id: str,
    output_path: Path | str | None = None,
) -> Path:
    """
    Create a CSV template for extracting interaction data from a paper.

    Args:
        paper_id: Paper identifier
        output_path: Output path for template

    Returns:
        Path to created template
    """
    if output_path is None:
        output_path = INTERACTIONS_DIR / f"{paper_id}_interactions.csv"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create template with example row
    template_df = pd.DataFrame([
        {
            "phage_id": "Example_Phage_1",
            "phage_accession": "MK123456",
            "bacteria_id": "Example_Strain_1",
            "bacteria_accession": "GCA_001234567.1",
            "interaction": "+",
            "source_paper": paper_id,
            "notes": "Example row - delete this",
        }
    ])

    template_df.to_csv(output_path, index=False)

    logger.info(f"Created extraction template: {output_path}")

    return output_path


def validate_interaction_file(filepath: Path | str) -> tuple[bool, list[str]]:
    """
    Validate an interaction data file.

    Checks:
    - Required columns present
    - No empty IDs
    - Valid interaction values
    - Consistent accession formats

    Args:
        filepath: Path to CSV file

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    filepath = Path(filepath)
    errors = []

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return False, [f"Failed to read file: {e}"]

    # Check required columns
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")

    if errors:
        return False, errors

    # Check for empty IDs
    empty_phage = df["phage_id"].isna().sum()
    empty_bacteria = df["bacteria_id"].isna().sum()
    if empty_phage > 0:
        errors.append(f"{empty_phage} rows have empty phage_id")
    if empty_bacteria > 0:
        errors.append(f"{empty_bacteria} rows have empty bacteria_id")

    # Check interaction values
    invalid_interactions = []
    for idx, value in df["interaction"].items():
        value_str = str(value).strip().lower()
        if value_str not in INTERACTION_VALUE_MAP:
            invalid_interactions.append(f"Row {idx}: '{value}'")

    if invalid_interactions:
        errors.append(
            f"Invalid interaction values: {', '.join(invalid_interactions[:5])}"
            + (f" (+{len(invalid_interactions) - 5} more)" if len(invalid_interactions) > 5 else "")
        )

    # Check accession formats
    if "phage_accession" in df.columns:
        invalid_phage_acc = df[
            df["phage_accession"].notna() &
            ~df["phage_accession"].astype(str).str.match(r"^[A-Z]{1,2}\d{5,6}(\.\d+)?$")
        ]
        if len(invalid_phage_acc) > 0:
            # This is a warning, not an error
            logger.warning(f"{len(invalid_phage_acc)} rows have non-standard phage accessions")

    is_valid = len(errors) == 0
    return is_valid, errors


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for interaction management."""
    import argparse

    parser = argparse.ArgumentParser(
        description="PhaGenius Interaction Data Manager"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command")

    # Load command
    load_parser = subparsers.add_parser("load", help="Load interaction data")
    load_parser.add_argument("files", nargs="+", type=Path, help="CSV files to load")
    load_parser.add_argument("--output", "-o", type=Path, help="Output combined CSV")

    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate data file")
    validate_parser.add_argument("file", type=Path, help="File to validate")

    # Template command
    template_parser = subparsers.add_parser("template", help="Create extraction template")
    template_parser.add_argument("paper_id", help="Paper identifier")
    template_parser.add_argument("--output", "-o", type=Path, help="Output path")

    # Summary command
    summary_parser = subparsers.add_parser("summary", help="Show data summary")
    summary_parser.add_argument(
        "--dir", type=Path,
        help="Directory containing interaction files"
    )

    # Sources command
    subparsers.add_parser("sources", help="List literature sources")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.command == "load":
        manager = InteractionManager()
        for filepath in args.files:
            manager.load_csv(filepath)
        manager.deduplicate()
        manager.print_summary()

        if args.output:
            manager.save(args.output)

    elif args.command == "validate":
        is_valid, errors = validate_interaction_file(args.file)
        if is_valid:
            print(f"OK: {args.file} is valid")
        else:
            print(f"ERRORS in {args.file}:")
            for error in errors:
                print(f"  - {error}")

    elif args.command == "template":
        path = create_extraction_template(args.paper_id, args.output)
        print(f"Created template: {path}")

    elif args.command == "summary":
        manager = InteractionManager()
        manager.load_all_from_directory(args.dir)
        manager.print_summary()

    elif args.command == "sources":
        print("\nTier 1 Literature Sources (High-Value Papers):")
        print("=" * 60)
        for paper in TIER1_PAPERS:
            print(f"\n{paper.paper_id}")
            print(f"  Title: {paper.title[:50]}...")
            print(f"  DOI: {paper.doi}")
            print(f"  Pathogen: {paper.pathogen}")
            print(f"  Expected: ~{paper.n_phages} phages x {paper.n_strains} strains")
            print(f"  Data location: {paper.data_location}")
            status = "Extracted" if paper.extracted else "NOT EXTRACTED"
            print(f"  Status: {status}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
