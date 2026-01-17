"""
Bacterial feature extraction module for PhaGenius.

This module extracts features from bacterial genomes that are relevant
to phage susceptibility and resistance, including:

1. Surface receptors (phage entry points)
   - Outer membrane proteins (OmpA, OmpC, OmpF)
   - Porins and transporters
   - LPS and capsule components
   - Flagella and pili

2. Defense systems (phage resistance)
   - CRISPR-Cas arrays
   - Restriction-modification systems
   - Abortive infection systems
   - Superinfection exclusion

3. Mobile genetic elements
   - Prophages
   - Plasmids
   - Insertion sequences

4. Antimicrobial resistance markers
   - Beta-lactamases
   - Aminoglycoside resistance
   - Fluoroquinolone resistance
   - Colistin resistance

Data sources:
- NCBI RefSeq/GenBank annotations
- Prokka/Bakta annotations
- Specialized tools (Kleborate, AMRFinderPlus)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

from .config import BACTERIA_GENOME_DIR, PROCESSED_DIR
from .utils import calculate_gc

logger = logging.getLogger(__name__)


# =============================================================================
# Keyword Definitions for Gene Detection
# =============================================================================

# Surface receptors - phage entry points
RECEPTOR_KEYWORDS = {
    # Outer membrane proteins
    "ompA": ["ompa", "outer membrane protein a"],
    "ompC": ["ompc", "outer membrane protein c", "porin c"],
    "ompF": ["ompf", "outer membrane protein f", "porin f"],
    "ompK35": ["ompk35", "outer membrane protein k35"],
    "ompK36": ["ompk36", "outer membrane protein k36"],

    # Porins and transporters
    "lamB": ["lamb", "maltoporin", "maltose transporter"],
    "fhuA": ["fhua", "ferrichrome receptor", "tonb-dependent"],
    "tonB": ["tonb", "tonb-dependent", "transport protein"],
    "btuB": ["btub", "vitamin b12", "cobalamin"],
    "tsx": ["tsx", "nucleoside channel"],

    # Flagella
    "flagella": ["flagellin", "flagellar", "flic", "flgh", "flin"],

    # Pili
    "type4_pili": ["type iv pil", "type 4 pil", "pila", "pilb", "pilc"],
    "type1_fimbria": ["fima", "fimb", "type 1 fimbri", "fim operon"],
    "f_pilus": [
        "f pilus",
        "sex pilus",
        "conjugative pilus",
        "conjugal pilus",
        "traa",
        "traa pilin",
        "conjugal transfer pilin",
    ],

    # Capsule
    "capsule": ["capsule", "capsular", "cps", "kps", "k antigen"],

    # LPS
    "lps": ["lipopolysaccharide", "lps", "waa", "wab", "wzy", "wzx", "o antigen"],

    # Other surface structures
    "efflux": ["efflux pump", "acrab", "tolc", "multidrug efflux"],
}

K_ANTIGEN_KEYWORDS = [
    "k antigen",
    "k-antigen",
    "capsular polysaccharide k",
]
K_ANTIGEN_REGEX = re.compile(r"\bkps[a-z0-9]*\b|\bkfi[a-z0-9]*\b")

# Defense systems - phage resistance mechanisms
DEFENSE_KEYWORDS = {
    # CRISPR-Cas
    "crispr": ["crispr", "cas1", "cas2", "cas3", "cas9", "cas12", "cas13"],

    # Restriction-modification
    "restriction_mod": [
        "restriction", "methyltransferase", "mtase", "methylase",
        "restriction enzyme", "hsd", "type i restriction", "type ii restriction",
    ],

    # Abortive infection
    "abi": [
        "abortive infection", "abi", "toxin-antitoxin",
        "retron", "defense island",
    ],

    # Superinfection exclusion
    "sie": ["superinfection exclusion", "sie", "immunity protein"],

    # Other defense
    "argonaute": ["argonaute", "pago", "ago"],
    "dpd": ["dpd", "defense", "cyclic oligonucleotide"],
}

# Antimicrobial resistance markers
AMR_KEYWORDS = {
    "beta_lactam": [
        "beta-lactamase", "carbapenemase", "esbl",
        "tem", "shv", "ctx-m", "kpc", "ndm", "oxa", "vim", "imp",
    ],
    "aminoglycoside": [
        "aminoglycoside", "aac", "aph", "ant", "rmtb", "armA",
    ],
    "fluoroquinolone": [
        "gyra", "gyrb", "parc", "pare", "qnr",
        "fluoroquinolone", "quinolone",
    ],
    "tetracycline": [
        "tetracycline", "tet(", "tetm", "teta", "tetb",
    ],
    "macrolide": [
        "macrolide", "erm", "mef", "mph",
    ],
    "colistin": [
        "mcr-", "mcr1", "mcr2", "colistin", "polymyxin",
    ],
    "sulfonamide": [
        "sulfonamide", "sul1", "sul2", "dhps",
    ],
    "trimethoprim": [
        "trimethoprim", "dfr", "dhfr",
    ],
}

# Prophage markers
PROPHAGE_KEYWORDS = [
    "prophage", "phage integrase", "phage repressor",
    "phage tail", "phage capsid", "cryptic phage",
    "defective phage", "satellite phage",
]

# Virulence factors
VIRULENCE_KEYWORDS = {
    "siderophore": ["siderophore", "enterobactin", "aerobactin", "yersiniabactin"],
    "toxin": ["toxin", "hemolysin", "cytolysin", "colibactin"],
    "adhesin": ["adhesin", "fimbri", "pili"],
    "invasin": ["invasin", "invasion"],
    "iron_acquisition": ["iron", "fur", "siderophore", "tonb"],
}


@dataclass
class BacterialFeatures:
    """
    Complete feature set for a bacterial genome.

    Contains features relevant to phage susceptibility.
    """

    # Identifiers
    bacteria_id: str
    accession: str = ""
    description: str = ""
    species: str = ""
    strain: str = ""

    # Basic genomic metrics
    genome_length: int = 0
    gc_content: float = 0.0
    num_genes: int = 0
    num_contigs: int = 1

    # Surface receptors
    has_ompA: bool = False
    has_ompC: bool = False
    has_ompF: bool = False
    has_ompK35: bool = False
    has_ompK36: bool = False
    has_lamB: bool = False
    has_fhuA: bool = False
    has_tonB: bool = False
    has_btuB: bool = False
    has_tsx: bool = False

    # Motility structures
    has_flagella: bool = False
    num_flagellar_genes: int = 0
    has_type4_pili: bool = False
    has_type1_fimbria: bool = False
    has_f_pilus: bool = False

    # Surface polysaccharides
    has_capsule: bool = False
    capsule_type: str = ""
    has_k_antigen: bool = False
    has_lps: bool = False
    lps_type: str = ""

    # Defense systems
    num_crispr_arrays: int = 0
    crispr_types: list[str] = field(default_factory=list)
    num_rm_systems: int = 0
    has_abi_system: bool = False
    has_sie_system: bool = False
    has_argonaute: bool = False
    total_defense_systems: int = 0

    # Mobile elements
    num_prophages: int = 0
    num_plasmids: int = 0
    num_insertion_sequences: int = 0

    # Antimicrobial resistance
    num_amr_genes: int = 0
    amr_classes: list[str] = field(default_factory=list)
    has_esbl: bool = False
    has_carbapenemase: bool = False
    has_colistin_resistance: bool = False
    is_mdr: bool = False  # Multi-drug resistant

    # Virulence factors
    has_siderophore: bool = False
    has_toxin: bool = False
    num_virulence_factors: int = 0

    # Efflux pumps (can affect phage susceptibility)
    has_efflux: bool = False
    num_efflux_pumps: int = 0

    # Epidemiological metadata (from NCBI/external)
    mlst: str = ""
    sequence_type: str = ""
    geographic_origin: str = ""
    isolation_source: str = ""
    collection_date: str = ""
    host: str = ""

    # Quality metrics
    is_complete: bool = False
    assembly_level: str = ""

    def __post_init__(self):
        """Compute derived features."""
        # Total defense systems
        self.total_defense_systems = (
            self.num_crispr_arrays +
            self.num_rm_systems +
            int(self.has_abi_system) +
            int(self.has_sie_system) +
            int(self.has_argonaute)
        )

        # MDR classification (>=3 AMR classes)
        if len(self.amr_classes) >= 3:
            self.is_mdr = True

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "bacteria_id": self.bacteria_id,
            "accession": self.accession,
            "description": self.description,
            "species": self.species,
            "strain": self.strain,
            "genome_length": self.genome_length,
            "gc_content": self.gc_content,
            "num_genes": self.num_genes,
            "num_contigs": self.num_contigs,
            "has_ompA": self.has_ompA,
            "has_ompC": self.has_ompC,
            "has_ompF": self.has_ompF,
            "has_ompK35": self.has_ompK35,
            "has_ompK36": self.has_ompK36,
            "has_lamB": self.has_lamB,
            "has_fhuA": self.has_fhuA,
            "has_tonB": self.has_tonB,
            "has_btuB": self.has_btuB,
            "has_tsx": self.has_tsx,
            "has_flagella": self.has_flagella,
            "num_flagellar_genes": self.num_flagellar_genes,
            "has_type4_pili": self.has_type4_pili,
            "has_type1_fimbria": self.has_type1_fimbria,
            "has_f_pilus": self.has_f_pilus,
            "has_capsule": self.has_capsule,
            "capsule_type": self.capsule_type,
            "has_k_antigen": self.has_k_antigen,
            "has_lps": self.has_lps,
            "lps_type": self.lps_type,
            "num_crispr_arrays": self.num_crispr_arrays,
            "num_rm_systems": self.num_rm_systems,
            "has_abi_system": self.has_abi_system,
            "has_sie_system": self.has_sie_system,
            "has_argonaute": self.has_argonaute,
            "total_defense_systems": self.total_defense_systems,
            "num_prophages": self.num_prophages,
            "num_plasmids": self.num_plasmids,
            "num_insertion_sequences": self.num_insertion_sequences,
            "num_amr_genes": self.num_amr_genes,
            "amr_classes": self.amr_classes,
            "has_esbl": self.has_esbl,
            "has_carbapenemase": self.has_carbapenemase,
            "has_colistin_resistance": self.has_colistin_resistance,
            "is_mdr": self.is_mdr,
            "has_siderophore": self.has_siderophore,
            "has_toxin": self.has_toxin,
            "num_virulence_factors": self.num_virulence_factors,
            "has_efflux": self.has_efflux,
            "num_efflux_pumps": self.num_efflux_pumps,
            "mlst": self.mlst,
            "sequence_type": self.sequence_type,
            "geographic_origin": self.geographic_origin,
            "isolation_source": self.isolation_source,
            "is_complete": self.is_complete,
        }

    def to_ml_features(self) -> dict:
        """
        Convert to ML-ready feature dict.

        Returns only numerical/boolean features.
        """
        return {
            "genome_length": self.genome_length,
            "gc_content": self.gc_content,
            "num_genes": self.num_genes,
            "num_contigs": self.num_contigs,
            "has_ompA": int(self.has_ompA),
            "has_ompC": int(self.has_ompC),
            "has_ompF": int(self.has_ompF),
            "has_ompK35": int(self.has_ompK35),
            "has_ompK36": int(self.has_ompK36),
            "has_lamB": int(self.has_lamB),
            "has_fhuA": int(self.has_fhuA),
            "has_tonB": int(self.has_tonB),
            "has_btuB": int(self.has_btuB),
            "has_tsx": int(self.has_tsx),
            "has_flagella": int(self.has_flagella),
            "num_flagellar_genes": self.num_flagellar_genes,
            "has_type4_pili": int(self.has_type4_pili),
            "has_type1_fimbria": int(self.has_type1_fimbria),
            "has_f_pilus": int(self.has_f_pilus),
            "has_capsule": int(self.has_capsule),
            "has_k_antigen": int(self.has_k_antigen),
            "has_lps": int(self.has_lps),
            "num_crispr_arrays": self.num_crispr_arrays,
            "num_rm_systems": self.num_rm_systems,
            "has_abi_system": int(self.has_abi_system),
            "has_sie_system": int(self.has_sie_system),
            "has_argonaute": int(self.has_argonaute),
            "total_defense_systems": self.total_defense_systems,
            "num_prophages": self.num_prophages,
            "num_plasmids": self.num_plasmids,
            "num_insertion_sequences": self.num_insertion_sequences,
            "num_amr_genes": self.num_amr_genes,
            "has_esbl": int(self.has_esbl),
            "has_carbapenemase": int(self.has_carbapenemase),
            "has_colistin_resistance": int(self.has_colistin_resistance),
            "is_mdr": int(self.is_mdr),
            "has_siderophore": int(self.has_siderophore),
            "has_toxin": int(self.has_toxin),
            "num_virulence_factors": self.num_virulence_factors,
            "has_efflux": int(self.has_efflux),
            "num_efflux_pumps": self.num_efflux_pumps,
        }


def _product_matches(product: str, keywords: list[str]) -> bool:
    """Check if product annotation matches any keywords."""
    product_lower = product.lower()
    return any(k in product_lower for k in keywords)


def _collect_feature_text(feature) -> str:
    """Collect searchable text from a SeqFeature."""
    fields = []
    for key in ("product", "gene", "note", "function", "label", "locus_tag"):
        values = feature.qualifiers.get(key, [])
        if isinstance(values, list):
            fields.extend([str(v) for v in values if v])
        elif values:
            fields.append(str(values))
    return " ".join(fields).lower()


def _detect_receptor(text: str) -> set[str]:
    """Detect which receptors are present based on annotation text."""
    matches = set()
    text_lower = text.lower()

    for receptor, keywords in RECEPTOR_KEYWORDS.items():
        if any(k in text_lower for k in keywords):
            matches.add(receptor)

    return matches


def _detect_defense(text: str) -> set[str]:
    """Detect defense systems from annotation text."""
    matches = set()
    text_lower = text.lower()

    for system, keywords in DEFENSE_KEYWORDS.items():
        if any(k in text_lower for k in keywords):
            matches.add(system)

    return matches


def _detect_amr(text: str) -> set[str]:
    """Detect AMR markers from annotation text."""
    matches = set()
    text_lower = text.lower()

    for amr_class, keywords in AMR_KEYWORDS.items():
        if any(k in text_lower for k in keywords):
            matches.add(amr_class)

    return matches


def _detect_virulence(text: str) -> set[str]:
    """Detect virulence factors from annotation text."""
    matches = set()
    text_lower = text.lower()

    for factor, keywords in VIRULENCE_KEYWORDS.items():
        if any(k in text_lower for k in keywords):
            matches.add(factor)

    return matches


def _detect_k_antigen(text: str) -> bool:
    """Detect K-antigen capsule markers from annotation text."""
    text_lower = text.lower()
    if any(k in text_lower for k in K_ANTIGEN_KEYWORDS):
        return True
    return bool(K_ANTIGEN_REGEX.search(text_lower))


def extract_features_from_genbank(
    genbank_file: str | Path,
) -> list[BacterialFeatures]:
    """
    Extract bacterial features from a GenBank file.

    Handles multi-record files (multiple contigs/chromosomes).

    Args:
        genbank_file: Path to GenBank format file

    Returns:
        List of BacterialFeatures objects (usually one per genome)
    """
    genbank_file = Path(genbank_file)

    if not genbank_file.exists():
        raise FileNotFoundError(f"GenBank file not found: {genbank_file}")

    logger.info(f"Extracting features from {genbank_file}")

    # Collect all records (may be multiple contigs)
    records = list(SeqIO.parse(genbank_file, "genbank"))

    if not records:
        logger.warning(f"No records found in {genbank_file}")
        return []

    # For single-contig genomes, return one feature set
    # For multi-contig, aggregate across all
    genome_id = genbank_file.stem
    if genome_id.lower() in {"genomic", "sequence"} and genbank_file.parent.name:
        genome_id = genbank_file.parent.name
    features = _extract_from_records(records, genome_id)

    logger.info(
        f"Extracted features from {features.bacteria_id}: "
        f"{features.num_genes} genes, {features.num_contigs} contig(s)"
    )

    return [features]


def _extract_from_records(
    records: list[SeqRecord],
    genome_id: str,
) -> BacterialFeatures:
    """
    Extract features from a list of SeqRecords (possibly multiple contigs).

    Args:
        records: List of BioPython SeqRecord objects
        genome_id: Identifier for this genome

    Returns:
        BacterialFeatures object
    """
    # Use first record for metadata
    first_record = records[0]

    # Calculate total genome length and GC
    total_length = sum(len(r.seq) for r in records)
    total_gc = sum(
        str(r.seq).upper().count("G") + str(r.seq).upper().count("C")
        for r in records
    )
    gc_content = (total_gc / total_length * 100) if total_length > 0 else 0

    features = BacterialFeatures(
        bacteria_id=genome_id,
        accession=first_record.id.split(".")[0],
        description=first_record.description,
        genome_length=total_length,
        gc_content=gc_content,
        num_contigs=len(records),
    )

    # Parse species from annotations
    if "organism" in first_record.annotations:
        features.species = first_record.annotations["organism"]
    elif "source" in first_record.annotations:
        features.species = first_record.annotations.get("source", "")

    # Track detected features
    amr_classes = set()
    crispr_types = set()
    virulence_factors = set()

    # Process all records
    for record in records:
        for feature in record.features:
            # Handle CRISPR repeat regions
            if feature.type == "repeat_region":
                rpt_type = "".join(feature.qualifiers.get("rpt_type", []))
                note = "".join(feature.qualifiers.get("note", []))
                if "crispr" in rpt_type.lower() or "crispr" in note.lower():
                    features.num_crispr_arrays += 1
                    # Try to extract CRISPR type
                    if "type i" in note.lower():
                        crispr_types.add("Type I")
                    elif "type ii" in note.lower():
                        crispr_types.add("Type II")
                    elif "type iii" in note.lower():
                        crispr_types.add("Type III")

            # Handle mobile elements
            if feature.type == "mobile_element":
                element_type = "".join(feature.qualifiers.get("mobile_element_type", []))
                if "insertion" in element_type.lower():
                    features.num_insertion_sequences += 1

            # Only process CDS for gene annotations
            if feature.type != "CDS":
                continue

            features.num_genes += 1
            feature_text = _collect_feature_text(feature)

            # Detect receptors
            receptors = _detect_receptor(feature_text)
            for receptor in receptors:
                if receptor == "ompA":
                    features.has_ompA = True
                elif receptor == "ompC":
                    features.has_ompC = True
                elif receptor == "ompF":
                    features.has_ompF = True
                elif receptor == "ompK35":
                    features.has_ompK35 = True
                elif receptor == "ompK36":
                    features.has_ompK36 = True
                elif receptor == "lamB":
                    features.has_lamB = True
                elif receptor == "fhuA":
                    features.has_fhuA = True
                elif receptor == "tonB":
                    features.has_tonB = True
                elif receptor == "btuB":
                    features.has_btuB = True
                elif receptor == "tsx":
                    features.has_tsx = True
                elif receptor == "flagella":
                    features.has_flagella = True
                    features.num_flagellar_genes += 1
                elif receptor == "type4_pili":
                    features.has_type4_pili = True
                elif receptor == "type1_fimbria":
                    features.has_type1_fimbria = True
                elif receptor == "f_pilus":
                    features.has_f_pilus = True
                elif receptor == "capsule":
                    features.has_capsule = True
                elif receptor == "lps":
                    features.has_lps = True
                elif receptor == "efflux":
                    features.has_efflux = True
                    features.num_efflux_pumps += 1

            if _detect_k_antigen(feature_text):
                features.has_k_antigen = True

            # Detect defense systems
            defense = _detect_defense(feature_text)
            for system in defense:
                if system == "crispr":
                    # CRISPR-associated proteins
                    pass  # Already counted via repeat_region
                elif system == "restriction_mod":
                    features.num_rm_systems += 1
                elif system == "abi":
                    features.has_abi_system = True
                elif system == "sie":
                    features.has_sie_system = True
                elif system == "argonaute":
                    features.has_argonaute = True

            # Detect AMR markers
            amr = _detect_amr(feature_text)
            for amr_class in amr:
                features.num_amr_genes += 1
                amr_classes.add(amr_class)

                if amr_class == "beta_lactam":
                    product_lower = feature_text
                    if any(x in product_lower for x in ["esbl", "ctx-m", "tem", "shv"]):
                        features.has_esbl = True
                    if any(x in product_lower for x in ["kpc", "ndm", "vim", "imp", "oxa-48"]):
                        features.has_carbapenemase = True
                elif amr_class == "colistin":
                    features.has_colistin_resistance = True

            # Detect prophages
            if any(k in feature_text for k in PROPHAGE_KEYWORDS):
                features.num_prophages += 1

            # Detect virulence factors
            virulence = _detect_virulence(feature_text)
            for factor in virulence:
                virulence_factors.add(factor)
                if factor == "siderophore":
                    features.has_siderophore = True
                elif factor == "toxin":
                    features.has_toxin = True

    # Finalize aggregated fields
    features.amr_classes = sorted(amr_classes)
    features.crispr_types = sorted(crispr_types)
    features.num_virulence_factors = len(virulence_factors)

    # Check assembly completeness
    features.is_complete = features.num_contigs == 1

    return features


def extract_bacterial_features(genbank_file: str | Path) -> pd.DataFrame:
    """
    Extract bacterial features from GenBank file and return as DataFrame.

    Main entry point for bacterial feature extraction.

    Args:
        genbank_file: Path to GenBank file

    Returns:
        DataFrame with bacterial features
    """
    features_list = extract_features_from_genbank(genbank_file)
    return pd.DataFrame([f.to_dict() for f in features_list])


def extract_from_directory(
    genome_dir: str | Path,
    pattern: str = "*.gbff",
) -> list[BacterialFeatures]:
    """
    Extract features from all genomes in a directory.

    Args:
        genome_dir: Directory containing genome files
        pattern: Glob pattern for genome files

    Returns:
        List of BacterialFeatures objects
    """
    genome_dir = Path(genome_dir)

    if not genome_dir.exists():
        raise FileNotFoundError(f"Directory not found: {genome_dir}")

    all_features = []
    files = list(genome_dir.glob(pattern))

    if not files:
        # Try alternate extensions
        for alt_pattern in ["*.gb", "*.genbank", "*.gbk"]:
            files = list(genome_dir.glob(alt_pattern))
            if files:
                break

    logger.info(f"Found {len(files)} genome files in {genome_dir}")

    for i, filepath in enumerate(files):
        try:
            features = extract_features_from_genbank(filepath)
            all_features.extend(features)
        except Exception as e:
            logger.warning(f"Failed to process {filepath}: {e}")

        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(files)} genomes")

    logger.info(f"Extracted features from {len(all_features)} genomes total")

    return all_features


def enrich_with_ncbi_metadata(
    features_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    accession_column: str = "accession",
) -> pd.DataFrame:
    """
    Enrich bacterial features with NCBI metadata.

    Args:
        features_df: DataFrame from extract_bacterial_features
        metadata_df: DataFrame with NCBI assembly metadata
        accession_column: Column for matching

    Returns:
        Enriched DataFrame
    """
    # Common metadata fields from NCBI
    metadata_columns = [
        "organism", "infraspecificName", "geoLocation",
        "collectionDate", "isolationSource", "hostTaxId",
        "assemblyLevel", "biosampleAccession",
    ]

    available = [c for c in metadata_columns if c in metadata_df.columns]

    if not available:
        logger.warning("No recognized metadata columns found")
        return features_df

    # Merge on accession
    enriched = features_df.merge(
        metadata_df[available + [accession_column]],
        on=accession_column,
        how="left",
    )

    # Map to our schema
    column_map = {
        "geoLocation": "geographic_origin",
        "collectionDate": "collection_date",
        "isolationSource": "isolation_source",
        "assemblyLevel": "assembly_level",
        "infraspecificName": "strain",
    }

    for old_col, new_col in column_map.items():
        if old_col in enriched.columns:
            if new_col not in enriched.columns:
                enriched[new_col] = enriched[old_col]
            else:
                enriched[new_col] = enriched[new_col].fillna(enriched[old_col])
            enriched = enriched.drop(columns=[old_col])

    return enriched


def filter_bacteria_for_ml(
    features_df: pd.DataFrame,
    min_genome_length: int = 1_000_000,
    max_genome_length: int = 10_000_000,
    complete_only: bool = False,
    mdr_only: bool = False,
) -> pd.DataFrame:
    """
    Filter bacteria to those suitable for ML analysis.

    Args:
        features_df: DataFrame with bacterial features
        min_genome_length: Minimum genome size
        max_genome_length: Maximum genome size
        complete_only: Only include complete genomes
        mdr_only: Only include MDR strains

    Returns:
        Filtered DataFrame
    """
    filtered = features_df.copy()
    initial = len(filtered)

    # Size filter
    filtered = filtered[
        (filtered["genome_length"] >= min_genome_length) &
        (filtered["genome_length"] <= max_genome_length)
    ]
    logger.info(f"After size filter: {len(filtered)}/{initial}")

    # Completeness filter
    if complete_only:
        filtered = filtered[filtered["is_complete"]]
        logger.info(f"After completeness filter: {len(filtered)}")

    # MDR filter
    if mdr_only:
        filtered = filtered[filtered["is_mdr"]]
        logger.info(f"After MDR filter: {len(filtered)}")

    return filtered


def compute_bacteria_statistics(features_df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for bacterial feature dataset.

    Args:
        features_df: DataFrame with bacterial features

    Returns:
        Dict with statistics
    """
    stats = {
        "total_bacteria": len(features_df),
        "genome_length": {
            "min": features_df["genome_length"].min(),
            "max": features_df["genome_length"].max(),
            "mean": features_df["genome_length"].mean(),
        },
        "gc_content": {
            "min": features_df["gc_content"].min(),
            "max": features_df["gc_content"].max(),
            "mean": features_df["gc_content"].mean(),
        },
        "defense_systems": {
            "with_crispr": (features_df["num_crispr_arrays"] > 0).sum(),
            "with_rm": (features_df["num_rm_systems"] > 0).sum(),
            "mean_defense_count": features_df["total_defense_systems"].mean(),
        },
        "amr": {
            "mdr_count": features_df["is_mdr"].sum(),
            "mdr_percent": features_df["is_mdr"].mean() * 100,
            "with_esbl": features_df["has_esbl"].sum(),
            "with_carbapenemase": features_df["has_carbapenemase"].sum(),
        },
        "receptor_prevalence": {},
    }

    # Calculate receptor prevalence
    receptor_columns = [
        "has_ompA", "has_ompC", "has_ompF",
        "has_lamB", "has_fhuA", "has_tonB",
        "has_flagella", "has_type4_pili", "has_type1_fimbria",
        "has_f_pilus", "has_capsule", "has_k_antigen",
    ]

    for col in receptor_columns:
        if col in features_df.columns:
            stats["receptor_prevalence"][col] = (
                features_df[col].sum() / len(features_df) * 100
            )

    # Species distribution
    if "species" in features_df.columns:
        stats["by_species"] = features_df["species"].value_counts().head(10).to_dict()

    return stats


def print_bacteria_summary(features_df: pd.DataFrame) -> None:
    """Print human-readable summary of bacterial features."""
    stats = compute_bacteria_statistics(features_df)

    print("\n" + "=" * 60)
    print("Bacterial Feature Summary")
    print("=" * 60)

    print(f"\nTotal bacteria: {stats['total_bacteria']:,}")

    print("\nGenome size (bp):")
    for stat, value in stats["genome_length"].items():
        print(f"  {stat}: {value:,.0f}")

    print("\nGC content (%):")
    for stat, value in stats["gc_content"].items():
        print(f"  {stat}: {value:.1f}")

    print("\nDefense systems:")
    for stat, value in stats["defense_systems"].items():
        if isinstance(value, float):
            print(f"  {stat}: {value:.2f}")
        else:
            print(f"  {stat}: {value:,}")

    print("\nAntimicrobial resistance:")
    for stat, value in stats["amr"].items():
        if "percent" in stat:
            print(f"  {stat}: {value:.1f}%")
        else:
            print(f"  {stat}: {value:,}")

    print("\nReceptor prevalence:")
    for receptor, pct in sorted(
        stats["receptor_prevalence"].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        receptor_name = receptor.replace("has_", "").replace("_", " ").upper()
        print(f"  {receptor_name}: {pct:.1f}%")

    if "by_species" in stats:
        print("\nTop species:")
        for species, count in list(stats["by_species"].items())[:5]:
            print(f"  {species}: {count:,}")

    print("\n" + "=" * 60)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for bacterial feature extraction."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract features from bacterial genomes"
    )

    parser.add_argument(
        "input", type=Path,
        help="GenBank file or directory of genomes"
    )
    parser.add_argument(
        "--output", "-o", type=Path,
        help="Output CSV path"
    )
    parser.add_argument(
        "--metadata", type=Path,
        help="NCBI metadata JSON/CSV for enrichment"
    )
    parser.add_argument(
        "--complete-only", action="store_true",
        help="Only include complete genomes"
    )
    parser.add_argument(
        "--mdr-only", action="store_true",
        help="Only include MDR strains"
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Print summary statistics"
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Extract features
    if args.input.is_dir():
        features_list = extract_from_directory(args.input)
    else:
        features_list = extract_features_from_genbank(args.input)

    df = pd.DataFrame([f.to_dict() for f in features_list])

    # Enrich with metadata if provided
    if args.metadata:
        if args.metadata.suffix == ".json":
            metadata_df = pd.read_json(args.metadata, lines=True)
        else:
            metadata_df = pd.read_csv(args.metadata)
        df = enrich_with_ncbi_metadata(df, metadata_df)

    # Apply filters
    if args.complete_only or args.mdr_only:
        df = filter_bacteria_for_ml(
            df,
            complete_only=args.complete_only,
            mdr_only=args.mdr_only,
        )

    # Print summary
    if args.summary:
        print_bacteria_summary(df)

    # Save output
    if args.output:
        df.to_csv(args.output, index=False)
        logger.info(f"Saved {len(df)} bacterial features to {args.output}")
    else:
        print(f"\nExtracted features from {len(df)} bacteria")
        if not args.summary:
            print("Use --output to save or --summary for details")


if __name__ == "__main__":
    main()
