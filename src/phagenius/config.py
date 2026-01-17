"""
Configuration module for PhaGenius.

Defines project paths, default settings, and constants used
throughout the pipeline.
"""

from pathlib import Path

# =============================================================================
# Project Paths
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Main data directory
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Raw data subdirectories
PHAGE_GENOME_DIR = RAW_DIR / "phages"
BACTERIA_GENOME_DIR = RAW_DIR / "bacteria"
INTERACTIONS_DIR = RAW_DIR / "interactions"

# Processed data subdirectories
PHAGE_FEATURES_DIR = PROCESSED_DIR / "phages"
BACTERIA_FEATURES_DIR = PROCESSED_DIR / "bacteria"
ML_DATA_DIR = PROCESSED_DIR / "ml_ready"
PREPROCESSING_DIR = PROCESSED_DIR / "preprocessing"


# =============================================================================
# Default Settings
# =============================================================================

# INPHARED settings (hosted on S3 since late 2024)
DEFAULT_INPHARED_DATE = "6Nov2024"  # Known working date, update as needed

# Target pathogen priorities for LMIC focus
# Priority 1: WHO Critical Priority
# Priority 2: WHO High Priority
# Priority 3: Regional importance
PATHOGEN_PRIORITIES = {
    1: ["klebsiella_pneumoniae", "acinetobacter_baumannii", "pseudomonas_aeruginosa", "escherichia_coli"],
    2: ["enterobacter_cloacae", "staphylococcus_aureus", "enterococcus_faecium"],
    3: ["vibrio_cholerae", "shigella_flexneri", "salmonella_enterica"],
}

# Feature extraction settings
DEFAULT_MIN_PHAGE_LENGTH = 5000
DEFAULT_MAX_PHAGE_LENGTH = 500000
DEFAULT_MIN_BACTERIA_LENGTH = 1_000_000
DEFAULT_MAX_BACTERIA_LENGTH = 10_000_000

# ML settings
DEFAULT_TRAIN_SPLIT = 0.8
DEFAULT_RANDOM_SEED = 42
DEFAULT_CV_FOLDS = 5


# =============================================================================
# Initialize Directories
# =============================================================================

def ensure_directories() -> None:
    """Create all required directories if they don't exist."""
    directories = [
        DATA_DIR,
        RAW_DIR,
        PROCESSED_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        PHAGE_GENOME_DIR,
        BACTERIA_GENOME_DIR,
        INTERACTIONS_DIR,
        PHAGE_FEATURES_DIR,
        BACTERIA_FEATURES_DIR,
        ML_DATA_DIR,
        PREPROCESSING_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# Create directories on import
ensure_directories()
