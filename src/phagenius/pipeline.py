"""
Data processing pipeline orchestrator for PhaGenius.

This module provides a complete end-to-end pipeline for:
1. Downloading genomic data (INPHARED phages, NCBI bacteria)
2. Processing and extracting features
3. Managing interaction data
4. Creating ML-ready feature matrices
5. Quality control and validation

The pipeline can be run in full or step-by-step, with checkpointing
to resume from any point. All outputs are saved to standardized
locations for reproducibility.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable

import pandas as pd

from .config import DATA_DIR, RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, ML_DATA_DIR
from .data_acquisition import (
    DataAcquisitionManager,
    INPHAREDDownloader,
    NCBIDownloader,
)
from .inphared_parser import INPHAREDParser, create_phage_feature_dataset
from .interaction_manager import InteractionManager
from .phage_features import (
    extract_features_from_genbank,
    enrich_with_inphared_metadata,
    filter_phages_for_ml,
    export_sequences,
)
from .bacteria_features import (
    extract_from_directory as extract_bacteria_from_directory,
    enrich_with_ncbi_metadata,
    filter_bacteria_for_ml,
)
from .feature_engineering import create_feature_matrix

logger = logging.getLogger(__name__)


class PipelineStage(Enum):
    """Pipeline execution stages."""

    DOWNLOAD_PHAGES = "download_phages"
    DOWNLOAD_BACTERIA = "download_bacteria"
    PARSE_INPHARED = "parse_inphared"
    EXTRACT_PHAGE_FEATURES = "extract_phage_features"
    EXTRACT_BACTERIA_FEATURES = "extract_bacteria_features"
    LOAD_INTERACTIONS = "load_interactions"
    CREATE_FEATURE_MATRIX = "create_feature_matrix"
    VALIDATE_DATA = "validate_data"
    EXPORT_ML_DATASET = "export_ml_dataset"


@dataclass
class PipelineConfig:
    """Configuration for the data processing pipeline."""

    # Data directories
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    raw_dir: Path = field(default_factory=lambda: RAW_DIR)
    processed_dir: Path = field(default_factory=lambda: PROCESSED_DIR)
    output_dir: Path = field(default_factory=lambda: OUTPUTS_DIR)

    # INPHARED settings
    inphared_date: str | None = None
    download_phage_proteins: bool = False

    # NCBI settings
    target_pathogens: list[str] | None = None
    bacteria_limit_per_pathogen: int | None = None
    bacteria_assembly_level: str = "complete"

    # Feature extraction settings
    lytic_phages_only: bool = True
    complete_bacteria_only: bool = False
    mdr_bacteria_only: bool = False

    # Interaction data settings
    interaction_files: list[Path] | None = None
    balance_interactions: bool = True
    interaction_balance_ratio: int = 2

    # ML dataset settings
    train_test_split: float = 0.2
    random_seed: int = 42

    def __post_init__(self):
        """Ensure directories exist."""
        for dir_path in [self.data_dir, self.raw_dir, self.processed_dir, self.output_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class PipelineState:
    """Track pipeline execution state for checkpointing."""

    started_at: datetime = field(default_factory=datetime.now)
    completed_stages: list[str] = field(default_factory=list)
    current_stage: str | None = None
    stage_outputs: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def mark_complete(self, stage: PipelineStage, output: dict | None = None) -> None:
        """Mark a stage as complete."""
        self.completed_stages.append(stage.value)
        if output:
            self.stage_outputs[stage.value] = output
        self.current_stage = None

    def is_complete(self, stage: PipelineStage) -> bool:
        """Check if a stage is complete."""
        return stage.value in self.completed_stages

    def save(self, filepath: Path) -> None:
        """Save state to file."""
        state_dict = {
            "started_at": self.started_at.isoformat(),
            "completed_stages": self.completed_stages,
            "current_stage": self.current_stage,
            "stage_outputs": {
                k: {kk: str(vv) if isinstance(vv, Path) else vv for kk, vv in v.items()}
                for k, v in self.stage_outputs.items()
            },
            "errors": self.errors,
        }
        with open(filepath, "w") as f:
            json.dump(state_dict, f, indent=2)

    @classmethod
    def load(cls, filepath: Path) -> "PipelineState":
        """Load state from file."""
        with open(filepath) as f:
            data = json.load(f)

        state = cls()
        state.started_at = datetime.fromisoformat(data["started_at"])
        state.completed_stages = data["completed_stages"]
        state.current_stage = data["current_stage"]
        state.stage_outputs = data["stage_outputs"]
        state.errors = data["errors"]
        return state


class DataPipeline:
    """
    End-to-end data processing pipeline for PhaGenius.

    Orchestrates downloading, processing, and feature extraction
    to produce ML-ready datasets.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        resume: bool = False,
    ):
        """
        Initialize the pipeline.

        Args:
            config: Pipeline configuration
            resume: Resume from checkpoint if available
        """
        self.config = config or PipelineConfig()
        self.state_file = self.config.processed_dir / "pipeline_state.json"

        # Initialize or load state
        if resume and self.state_file.exists():
            logger.info("Resuming from checkpoint")
            self.state = PipelineState.load(self.state_file)
        else:
            self.state = PipelineState()

        # Initialize components
        self.acquisition = DataAcquisitionManager(self.config.data_dir)
        self.interactions = InteractionManager(
            self.config.raw_dir / "interactions"
        )

        # Progress callback
        self._progress_callback: Callable[[str, float], None] | None = None

    def set_progress_callback(
        self,
        callback: Callable[[str, float], None]
    ) -> None:
        """Set callback for progress updates."""
        self._progress_callback = callback

    def _log_progress(self, message: str, progress: float = 0.0) -> None:
        """Log progress and call callback."""
        logger.info(message)
        if self._progress_callback:
            self._progress_callback(message, progress)

    def _save_state(self) -> None:
        """Save current state to checkpoint file."""
        self.state.save(self.state_file)

    # =========================================================================
    # Stage 1: Download Phage Data
    # =========================================================================

    def download_phage_data(self, force: bool = False) -> dict:
        """
        Download INPHARED phage database.

        Args:
            force: Re-download even if already complete

        Returns:
            Dict with download results
        """
        stage = PipelineStage.DOWNLOAD_PHAGES

        if self.state.is_complete(stage) and not force:
            logger.info("Phage download already complete, skipping")
            return self.state.stage_outputs.get(stage.value, {})

        self.state.current_stage = stage.value
        self._log_progress("Downloading INPHARED phage database...", 0.0)

        downloader = INPHAREDDownloader(
            output_dir=self.config.raw_dir / "phages",
            date=self.config.inphared_date,
        )

        results = {}

        # Download metadata
        result = downloader.download_metadata()
        results["metadata"] = {
            "success": result.success,
            "path": str(result.filepath) if result.filepath else None,
        }
        self._log_progress("Downloaded metadata", 0.3)

        # Download genomes (FASTA format - GenBank no longer available from INPHARED)
        result = downloader.download_genomes_fasta()
        results["genomes"] = {
            "success": result.success,
            "path": str(result.filepath) if result.filepath else None,
        }
        self._log_progress("Downloaded genomes", 0.8)

        # Optionally download proteins
        if self.config.download_phage_proteins:
            result = downloader.download_proteins()
            results["proteins"] = {
                "success": result.success,
                "path": str(result.filepath) if result.filepath else None,
            }

        self._log_progress("Phage download complete", 1.0)
        self.state.mark_complete(stage, results)
        self._save_state()

        return results

    # =========================================================================
    # Stage 2: Download Bacterial Data
    # =========================================================================

    def download_bacteria_data(self, force: bool = False) -> dict:
        """
        Download NCBI bacterial genomes for target pathogens.

        Args:
            force: Re-download even if already complete

        Returns:
            Dict with download results by pathogen
        """
        stage = PipelineStage.DOWNLOAD_BACTERIA

        if self.state.is_complete(stage) and not force:
            logger.info("Bacteria download already complete, skipping")
            return self.state.stage_outputs.get(stage.value, {})

        self.state.current_stage = stage.value
        self._log_progress("Downloading bacterial genomes...", 0.0)

        downloader = NCBIDownloader(
            output_dir=self.config.raw_dir / "bacteria" / "ncbi"
        )

        # Determine target pathogens
        from .data_acquisition import TARGET_PATHOGENS

        pathogens = self.config.target_pathogens or list(TARGET_PATHOGENS.keys())

        results = {}
        for i, pathogen in enumerate(pathogens):
            progress = i / len(pathogens)
            self._log_progress(f"Downloading {pathogen}...", progress)

            result = downloader.download_pathogen_genomes(
                pathogen,
                assembly_level=self.config.bacteria_assembly_level,
                limit=self.config.bacteria_limit_per_pathogen,
            )

            results[pathogen] = {
                "success": result.success,
                "path": str(result.filepath) if result.filepath else None,
                "message": result.message,
            }

        self._log_progress("Bacteria download complete", 1.0)
        self.state.mark_complete(stage, results)
        self._save_state()

        return results

    # =========================================================================
    # Stage 3: Parse INPHARED Metadata
    # =========================================================================

    def parse_inphared_metadata(self, force: bool = False) -> dict:
        """
        Parse INPHARED metadata and create phage catalog.

        Args:
            force: Re-parse even if already complete

        Returns:
            Dict with parsing results
        """
        stage = PipelineStage.PARSE_INPHARED

        if self.state.is_complete(stage) and not force:
            logger.info("INPHARED parsing already complete, skipping")
            return self.state.stage_outputs.get(stage.value, {})

        self.state.current_stage = stage.value
        self._log_progress("Parsing INPHARED metadata...", 0.0)

        # Find metadata file
        phages_dir = self.config.raw_dir / "phages"
        metadata_files = list(phages_dir.glob("*_data.tsv"))

        if not metadata_files:
            error = "No INPHARED metadata file found. Run download_phage_data first."
            self.state.errors.append(error)
            raise FileNotFoundError(error)

        metadata_path = metadata_files[0]

        # Parse metadata
        parser = INPHAREDParser(metadata_path)
        parser.load_metadata()
        parser.parse_all()

        self._log_progress("Computing statistics...", 0.5)

        # Get statistics
        stats = parser.compute_statistics()

        # Filter to target hosts
        target_phages = parser.filter_by_target_hosts(priority_threshold=3)

        # Save parsed data
        output_path = self.config.processed_dir / "inphared_parsed.csv"
        df = parser.to_dataframe()
        df.to_csv(output_path, index=False)

        target_output = self.config.processed_dir / "inphared_target_hosts.csv"
        target_df = parser.to_dataframe(target_phages)
        target_df.to_csv(target_output, index=False)

        results = {
            "total_phages": stats.total_phages,
            "target_host_phages": stats.target_host_phages,
            "parsed_path": str(output_path),
            "target_hosts_path": str(target_output),
        }

        self._log_progress("INPHARED parsing complete", 1.0)
        self.state.mark_complete(stage, results)
        self._save_state()

        return results

    # =========================================================================
    # Stage 4: Extract Phage Features
    # =========================================================================

    def extract_phage_features(self, force: bool = False) -> dict:
        """
        Extract features from phage genomes.

        Args:
            force: Re-extract even if already complete

        Returns:
            Dict with extraction results
        """
        stage = PipelineStage.EXTRACT_PHAGE_FEATURES

        if self.state.is_complete(stage) and not force:
            logger.info("Phage feature extraction already complete, skipping")
            return self.state.stage_outputs.get(stage.value, {})

        self.state.current_stage = stage.value
        self._log_progress("Extracting phage features from INPHARED metadata...", 0.0)

        # Use parsed INPHARED metadata as primary feature source
        # Note: INPHARED no longer provides GenBank files, only FASTA + metadata
        parsed_path = self.config.processed_dir / "inphared_parsed.csv"

        if not parsed_path.exists():
            error = "No parsed INPHARED data found. Run parse_inphared first."
            self.state.errors.append(error)
            raise FileNotFoundError(error)

        self._log_progress("Loading parsed INPHARED metadata...", 0.1)
        df = pd.read_csv(parsed_path)

        self._log_progress(f"Loaded features for {len(df)} phages", 0.4)

        # Create ML-ready feature columns from metadata
        # INPHARED provides: genome_length, gc_content, num_cds, host info, taxonomy
        if "phage_id" not in df.columns:
            if "accession" in df.columns:
                df["phage_id"] = df["accession"]
            else:
                df["phage_id"] = df.index.astype(str)

        feature_cols = [
            'genome_length', 'gc_content', 'num_cds', 'num_trna',
            'coding_capacity', 'is_jumbophage',
        ]

        # Ensure numeric columns exist
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0

        # Infer lifestyle from taxonomy/temperate markers
        if 'lifestyle' not in df.columns:
            df['lifestyle'] = 'unknown'

        # Apply filters
        if self.config.lytic_phages_only and 'lifestyle' in df.columns:
            before = len(df)
            df = df[df['lifestyle'] != 'temperate']
            logger.info(f"Filtered from {before} to {len(df)} (lytic only)")

        # Save features
        output_path = self.config.processed_dir / "phage_features.csv"
        df.to_csv(output_path, index=False)

        results = {
            "total_phages": len(pd.read_csv(parsed_path)),
            "filtered_phages": len(df),
            "features_path": str(output_path),
            "note": "Features extracted from INPHARED metadata (GenBank no longer available)",
        }

        self._log_progress("Phage feature extraction complete", 1.0)
        self.state.mark_complete(stage, results)
        self._save_state()

        return results

    # =========================================================================
    # Stage 5: Extract Bacterial Features
    # =========================================================================

    def extract_bacteria_features(self, force: bool = False) -> dict:
        """
        Extract features from bacterial genomes.

        Args:
            force: Re-extract even if already complete

        Returns:
            Dict with extraction results
        """
        stage = PipelineStage.EXTRACT_BACTERIA_FEATURES

        if self.state.is_complete(stage) and not force:
            logger.info("Bacteria feature extraction already complete, skipping")
            return self.state.stage_outputs.get(stage.value, {})

        self.state.current_stage = stage.value
        self._log_progress("Extracting bacterial features...", 0.0)

        bacteria_dir = self.config.raw_dir / "bacteria" / "ncbi"

        all_features = []
        pathogen_dirs = [d for d in bacteria_dir.iterdir() if d.is_dir()]

        for i, pathogen_dir in enumerate(pathogen_dirs):
            progress = i / len(pathogen_dirs)
            self._log_progress(f"Processing {pathogen_dir.name}...", progress)

            # Look for genome files in the NCBI structure
            genome_dir = pathogen_dir / "ncbi_dataset" / "data"
            if not genome_dir.exists():
                genome_dir = pathogen_dir

            try:
                features = extract_bacteria_from_directory(
                    genome_dir,
                    pattern="**/*.gbff"
                )
                all_features.extend(features)
            except Exception as e:
                logger.warning(f"Failed to process {pathogen_dir}: {e}")

        if not all_features:
            logger.warning("No bacterial features extracted")
            results = {
                "total_bacteria": 0,
                "filtered_bacteria": 0,
                "features_path": None,
            }
        else:
            # Convert to DataFrame
            df = pd.DataFrame([f.to_dict() for f in all_features])

            # Apply filters
            df = filter_bacteria_for_ml(
                df,
                complete_only=self.config.complete_bacteria_only,
                mdr_only=self.config.mdr_bacteria_only,
            )

            # Save features
            output_path = self.config.processed_dir / "bacteria_features.csv"
            df.to_csv(output_path, index=False)

            results = {
                "total_bacteria": len(all_features),
                "filtered_bacteria": len(df),
                "features_path": str(output_path),
            }

        self._log_progress("Bacteria feature extraction complete", 1.0)
        self.state.mark_complete(stage, results)
        self._save_state()

        return results

    # =========================================================================
    # Stage 6: Load Interaction Data
    # =========================================================================

    def load_interaction_data(self, force: bool = False) -> dict:
        """
        Load and process interaction data from CSV files.

        Args:
            force: Re-process even if already complete

        Returns:
            Dict with interaction loading results
        """
        stage = PipelineStage.LOAD_INTERACTIONS

        if self.state.is_complete(stage) and not force:
            logger.info("Interaction loading already complete, skipping")
            return self.state.stage_outputs.get(stage.value, {})

        self.state.current_stage = stage.value
        self._log_progress("Loading interaction data...", 0.0)

        # Load from configured files or directory
        if self.config.interaction_files:
            for filepath in self.config.interaction_files:
                if filepath.exists():
                    self.interactions.load_csv(filepath)
        else:
            # Load from default directory
            interaction_dir = self.config.raw_dir / "interactions"
            self.interactions.load_all_from_directory(interaction_dir)

        # Deduplicate
        self._log_progress("Deduplicating interactions...", 0.5)
        self.interactions.deduplicate()

        # Get statistics
        stats = self.interactions.get_statistics()

        # Check if any interactions were loaded
        if stats["total_interactions"] == 0:
            interaction_dir = self.config.raw_dir / "interactions"
            raise ValueError(
                f"No interactions loaded. Add interaction CSVs to {interaction_dir} "
                f"or configure interaction_files."
            )

        # Balance if configured
        if self.config.balance_interactions:
            df = self.interactions.to_dataframe(binary_only=True)
            # Additional balancing logic if needed
        else:
            df = self.interactions.to_dataframe(binary_only=True)

        # Save processed interactions
        output_path = self.config.processed_dir / "interactions_processed.csv"
        self.interactions.save(output_path)

        results = {
            "total_interactions": stats["total_interactions"],
            "binary_interactions": stats["binary_interactions"],
            "positive": stats["positive_interactions"],
            "negative": stats["negative_interactions"],
            "unique_phages": stats["unique_phages"],
            "unique_strains": stats["unique_strains"],
            "output_path": str(output_path),
        }

        logger.info(
            f"Loaded {stats['total_interactions']} interactions "
            f"({stats['positive_interactions']} positive, {stats['negative_interactions']} negative)"
        )

        self._log_progress("Interaction loading complete", 1.0)
        self.state.mark_complete(stage, results)
        self._save_state()

        return results

    # =========================================================================
    # Stage 7: Create Feature Matrix
    # =========================================================================

    def create_ml_feature_matrix(self, force: bool = False) -> dict:
        """
        Create ML-ready feature matrix by combining phage, bacteria,
        and interaction data.

        Args:
            force: Recreate even if already complete

        Returns:
            Dict with feature matrix info
        """
        stage = PipelineStage.CREATE_FEATURE_MATRIX

        if self.state.is_complete(stage) and not force:
            logger.info("Feature matrix creation already complete, skipping")
            return self.state.stage_outputs.get(stage.value, {})

        self.state.current_stage = stage.value
        self._log_progress("Creating ML feature matrix...", 0.0)

        # Load feature files
        phage_path = self.config.processed_dir / "phage_features.csv"
        bacteria_path = self.config.processed_dir / "bacteria_features.csv"
        interactions_path = self.config.processed_dir / "interactions_processed.csv"

        missing = []
        if not phage_path.exists():
            missing.append("phage_features.csv")
        if not bacteria_path.exists():
            missing.append("bacteria_features.csv")
        if not interactions_path.exists():
            missing.append("interactions_processed.csv")

        if missing:
            error = f"Missing required files: {missing}. Run earlier pipeline stages first."
            self.state.errors.append(error)
            raise FileNotFoundError(error)

        phage_df = pd.read_csv(phage_path)
        bacteria_df = pd.read_csv(bacteria_path)
        interactions_df = pd.read_csv(interactions_path)

        if interactions_df.empty:
            error = (
                "No interactions loaded. Add interaction CSVs to "
                "data/raw/interactions or configure interaction_files."
            )
            self.state.errors.append(error)
            raise ValueError(error)

        self._log_progress("Merging feature sets...", 0.3)

        # Create feature matrix
        X_scaled, y, feature_cols, merged_df, encoders, scaler, pca, sample_weights = create_feature_matrix(
            phage_df,
            bacteria_df,
            interactions_df,
        )

        self._log_progress("Saving feature matrix...", 0.7)

        # Save outputs
        import numpy as np
        import joblib

        # Save scaled features
        features_output = self.config.processed_dir / "ml_features.npz"
        np.savez(
            features_output,
            X=X_scaled,
            y=y.values,
            feature_names=feature_cols,
            sample_weights=sample_weights,
        )

        # Save merged dataframe (for reference)
        merged_output = self.config.processed_dir / "ml_dataset_merged.csv"
        merged_df.to_csv(merged_output, index=False)

        # Save ML-ready CSV for training/validation commands
        ml_ready_dir = ML_DATA_DIR
        ml_ready_dir.mkdir(parents=True, exist_ok=True)
        ml_dataset = pd.DataFrame(X_scaled, columns=feature_cols)
        ml_dataset["label"] = y.values
        ml_dataset.to_csv(ml_ready_dir / "feature_matrix.csv", index=False)
        pd.DataFrame({"label": y.values}).to_csv(ml_ready_dir / "labels.csv", index=False)

        # Save encoders and scaler
        models_dir = self.config.processed_dir / "preprocessing"
        models_dir.mkdir(exist_ok=True)
        joblib.dump(scaler, models_dir / "scaler.joblib")
        joblib.dump(encoders, models_dir / "encoders.joblib")
        if pca is not None:
            joblib.dump(pca, models_dir / "pca.joblib")

        from .feature_engineering import save_preprocessing_bundle

        save_preprocessing_bundle(
            models_dir,
            scaler=scaler,
            encoders=encoders,
            feature_names=feature_cols,
            pca=pca,
        )

        results = {
            "n_samples": len(y),
            "n_features": len(feature_cols),
            "feature_names": feature_cols,
            "positive_samples": int(y.sum()),
            "negative_samples": int(len(y) - y.sum()),
            "features_path": str(features_output),
            "merged_path": str(merged_output),
        }

        self._log_progress("Feature matrix creation complete", 1.0)
        self.state.mark_complete(stage, results)
        self._save_state()

        return results

    # =========================================================================
    # Full Pipeline Execution
    # =========================================================================

    def run_full_pipeline(
        self,
        skip_download: bool = False,
        force_all: bool = False,
    ) -> dict:
        """
        Run the complete data processing pipeline.

        Args:
            skip_download: Skip download stages (use existing data)
            force_all: Force re-run all stages

        Returns:
            Dict with results from all stages
        """
        results = {}

        try:
            # Stage 1: Download phages
            if not skip_download:
                self._log_progress("=== Stage 1: Download Phage Data ===", 0.0)
                results["download_phages"] = self.download_phage_data(force=force_all)

            # Stage 2: Download bacteria
            if not skip_download:
                self._log_progress("=== Stage 2: Download Bacteria Data ===", 0.15)
                results["download_bacteria"] = self.download_bacteria_data(force=force_all)

            # Stage 3: Parse INPHARED
            self._log_progress("=== Stage 3: Parse INPHARED Metadata ===", 0.3)
            results["parse_inphared"] = self.parse_inphared_metadata(force=force_all)

            # Stage 4: Extract phage features
            self._log_progress("=== Stage 4: Extract Phage Features ===", 0.45)
            results["extract_phages"] = self.extract_phage_features(force=force_all)

            # Stage 5: Extract bacteria features
            self._log_progress("=== Stage 5: Extract Bacteria Features ===", 0.6)
            results["extract_bacteria"] = self.extract_bacteria_features(force=force_all)

            # Stage 6: Load interactions
            self._log_progress("=== Stage 6: Load Interaction Data ===", 0.75)
            results["load_interactions"] = self.load_interaction_data(force=force_all)

            # Stage 7: Create feature matrix
            self._log_progress("=== Stage 7: Create Feature Matrix ===", 0.9)
            results["feature_matrix"] = self.create_ml_feature_matrix(force=force_all)

            self._log_progress("=== Pipeline Complete ===", 1.0)

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            self.state.errors.append(str(e))
            self._save_state()
            raise

        return results

    def get_summary(self) -> dict:
        """Get summary of pipeline state and outputs."""
        return {
            "started_at": self.state.started_at.isoformat(),
            "completed_stages": self.state.completed_stages,
            "current_stage": self.state.current_stage,
            "errors": self.state.errors,
            "stage_outputs": self.state.stage_outputs,
        }

    def print_summary(self) -> None:
        """Print human-readable pipeline summary."""
        summary = self.get_summary()

        print("\n" + "=" * 60)
        print("PhaGenius Data Pipeline Summary")
        print("=" * 60)

        print(f"\nStarted: {summary['started_at']}")
        print(f"Current stage: {summary['current_stage'] or 'None'}")

        print(f"\nCompleted stages ({len(summary['completed_stages'])}):")
        for stage in summary["completed_stages"]:
            print(f"  + {stage}")

        if summary["errors"]:
            print(f"\nErrors ({len(summary['errors'])}):")
            for error in summary["errors"]:
                print(f"  ! {error}")

        print("\nStage outputs:")
        for stage, outputs in summary["stage_outputs"].items():
            print(f"\n  {stage}:")
            for key, value in outputs.items():
                if isinstance(value, (int, float)):
                    print(f"    {key}: {value:,}")
                elif isinstance(value, list) and len(value) > 5:
                    print(f"    {key}: [{len(value)} items]")
                else:
                    print(f"    {key}: {value}")

        print("\n" + "=" * 60)


# =============================================================================
# Convenience Functions
# =============================================================================

def run_quick_pipeline(
    interaction_file: Path | str,
    output_dir: Path | str | None = None,
) -> Path:
    """
    Run a quick pipeline with just interaction data.

    For when you already have genomic data and just want to
    create a feature matrix from interaction data.

    Args:
        interaction_file: Path to interaction CSV
        output_dir: Output directory

    Returns:
        Path to output feature matrix
    """
    output_dir = Path(output_dir) if output_dir else OUTPUTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    config = PipelineConfig(output_dir=output_dir)
    config.interaction_files = [Path(interaction_file)]

    pipeline = DataPipeline(config)

    # Run just the feature matrix stage
    pipeline.load_interaction_data()
    result = pipeline.create_ml_feature_matrix()

    return Path(result["features_path"])


def validate_pipeline_outputs(processed_dir: Path | str | None = None) -> dict:
    """
    Validate that all pipeline outputs exist and are valid.

    Args:
        processed_dir: Directory containing processed data

    Returns:
        Dict with validation results
    """
    processed_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR

    expected_files = [
        "inphared_parsed.csv",
        "phage_features.csv",
        "bacteria_features.csv",
        "interactions_processed.csv",
        "ml_features.npz",
    ]

    results = {
        "valid": True,
        "files": {},
        "issues": [],
    }

    for filename in expected_files:
        filepath = processed_dir / filename
        if filepath.exists():
            results["files"][filename] = {
                "exists": True,
                "size_bytes": filepath.stat().st_size,
            }
        else:
            results["files"][filename] = {"exists": False}
            results["issues"].append(f"Missing: {filename}")
            results["valid"] = False

    return results


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for pipeline execution."""
    import argparse

    parser = argparse.ArgumentParser(
        description="PhaGenius Data Processing Pipeline"
    )

    subparsers = parser.add_subparsers(dest="command", help="Pipeline command")

    # Run full pipeline
    run_parser = subparsers.add_parser("run", help="Run full pipeline")
    run_parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip download stages"
    )
    run_parser.add_argument(
        "--force", action="store_true",
        help="Force re-run all stages"
    )
    run_parser.add_argument(
        "--resume", action="store_true",
        help="Resume from checkpoint"
    )

    # Run single stage
    stage_parser = subparsers.add_parser("stage", help="Run single stage")
    stage_parser.add_argument(
        "stage_name",
        choices=[s.value for s in PipelineStage],
        help="Stage to run"
    )
    stage_parser.add_argument(
        "--force", action="store_true",
        help="Force re-run"
    )

    # Show status
    subparsers.add_parser("status", help="Show pipeline status")

    # Validate outputs
    subparsers.add_parser("validate", help="Validate pipeline outputs")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if args.command == "run":
        pipeline = DataPipeline(resume=args.resume)
        pipeline.run_full_pipeline(
            skip_download=args.skip_download,
            force_all=args.force,
        )
        pipeline.print_summary()

    elif args.command == "stage":
        pipeline = DataPipeline(resume=True)

        stage_methods = {
            "download_phages": pipeline.download_phage_data,
            "download_bacteria": pipeline.download_bacteria_data,
            "parse_inphared": pipeline.parse_inphared_metadata,
            "extract_phage_features": pipeline.extract_phage_features,
            "extract_bacteria_features": pipeline.extract_bacteria_features,
            "load_interactions": pipeline.load_interaction_data,
            "create_feature_matrix": pipeline.create_ml_feature_matrix,
        }

        if args.stage_name in stage_methods:
            result = stage_methods[args.stage_name](force=args.force)
            print(f"\nStage {args.stage_name} complete:")
            for key, value in result.items():
                print(f"  {key}: {value}")

    elif args.command == "status":
        pipeline = DataPipeline(resume=True)
        pipeline.print_summary()

    elif args.command == "validate":
        results = validate_pipeline_outputs()
        print("\nPipeline Output Validation:")
        print(f"  Valid: {results['valid']}")
        print("\nFiles:")
        for filename, info in results["files"].items():
            status = "OK" if info.get("exists") else "MISSING"
            print(f"  {filename}: {status}")
        if results["issues"]:
            print("\nIssues:")
            for issue in results["issues"]:
                print(f"  ! {issue}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
