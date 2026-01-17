"""
Command-line interface for PhaGenius pipeline.

Provides subcommands for:
- download: Download phage and bacteria genomic data
- parse: Parse INPHARED metadata
- extract: Extract features from genomes
- interactions: Manage interaction data
- pipeline: Run full or partial pipeline
- qc: Run quality control checks
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import Optional

from . import config
from .data_acquisition import DataAcquisitionManager, INPHAREDDownloader, NCBIDownloader
from .inphared_parser import INPHAREDParser, GenBankEnricher
from .phage_features import extract_phage_features, extract_features_from_genbank
from .bacteria_features import extract_bacterial_features, extract_from_directory
from .interaction_manager import InteractionManager
from .pipeline import DataPipeline, PipelineConfig
from .quality_control import (
    run_comprehensive_qc,
    qc_phage_features,
    qc_bacteria_features,
    qc_interactions,
    qc_ml_dataset,
)
from .models import ModelConfig, InteractionPredictor
from .training import TrainingPipeline, TrainingConfig, ModelComparison
from .prediction import PredictionPipeline, PredictionConfig
from .cocktail_optimization import CocktailOptimizer, CocktailConfig


# =============================================================================
# Logging Configuration
# =============================================================================

def setup_logging(verbose: bool = False, log_file: Optional[Path] = None) -> None:
    """Configure logging for CLI operations."""
    level = logging.DEBUG if verbose else logging.INFO

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


# =============================================================================
# Download Commands
# =============================================================================

def cmd_download(args: argparse.Namespace) -> int:
    """Execute download subcommand."""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    if args.source == "all":
        logger.info("Downloading all data sources...")
        manager = DataAcquisitionManager(
            output_dir=args.output_dir or config.RAW_DIR,
            inphared_date=args.inphared_date or config.DEFAULT_INPHARED_DATE,
        )
        results = manager.download_all(
            skip_existing=not args.force,
            priority_threshold=args.priority,
        )

        success_count = sum(1 for r in results.values() if r.success)
        logger.info(f"Download complete: {success_count}/{len(results)} successful")
        return 0 if success_count == len(results) else 1

    elif args.source == "phages":
        logger.info("Downloading INPHARED phage data...")
        downloader = INPHAREDDownloader(
            output_dir=args.output_dir or config.PHAGE_GENOME_DIR,
            date=args.inphared_date or config.DEFAULT_INPHARED_DATE,
        )

        if args.metadata_only:
            result = downloader.download_metadata()
        elif args.genomes_only:
            result = downloader.download_genomes_fasta()
        else:
            results = downloader.download_all()
            success = all(r.success for r in results.values())
            return 0 if success else 1

        return 0 if result.success else 1

    elif args.source == "bacteria":
        logger.info("Downloading NCBI bacterial genomes...")
        downloader = NCBIDownloader(
            output_dir=args.output_dir or config.BACTERIA_GENOME_DIR,
        )

        if args.pathogen:
            # Download specific pathogen
            result = downloader.download_pathogen_genomes(
                pathogen_key=args.pathogen,
                max_genomes=args.max_genomes or 100,
            )
            return 0 if result.success else 1
        else:
            # Download all priority pathogens
            results = downloader.download_all_priority_pathogens(
                priority_threshold=args.priority,
                max_per_pathogen=args.max_genomes or 50,
            )
            success_count = sum(1 for r in results.values() if r.success)
            logger.info(f"Downloaded {success_count}/{len(results)} pathogens")
            return 0 if success_count == len(results) else 1

    else:
        logger.error(f"Unknown source: {args.source}")
        return 1


def cmd_parse(args: argparse.Namespace) -> int:
    """Execute parse subcommand for INPHARED metadata."""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Find metadata file
    metadata_path = args.input
    if not metadata_path:
        # Try to find in default location
        date_tag = args.inphared_date or config.DEFAULT_INPHARED_DATE
        metadata_path = config.PHAGE_GENOME_DIR / f"{date_tag}_data.tsv"

    if not metadata_path.exists():
        logger.error(f"Metadata file not found: {metadata_path}")
        logger.info("Run 'phagenius download phages' first to download INPHARED data")
        return 1

    logger.info(f"Parsing INPHARED metadata from {metadata_path}")
    parser = INPHAREDParser()
    metadata_df = parser.load_metadata(metadata_path)

    logger.info(f"Loaded {len(metadata_df)} phage records")

    # Filter by target hosts
    if args.filter_hosts:
        relevant_phages = parser.filter_by_target_hosts(
            priority_threshold=args.priority
        )
        logger.info(f"Found {len(relevant_phages)} phages targeting priority pathogens")

    # Filter lytic only
    if args.lytic_only:
        lytic_phages = parser.filter_lytic_only()
        logger.info(f"Found {len(lytic_phages)} lytic phages")

    # Save filtered results
    if args.output:
        output_path = Path(args.output)
        if args.filter_hosts or args.lytic_only:
            # Save filtered phage IDs
            phages = lytic_phages if args.lytic_only else relevant_phages
            with open(output_path, 'w') as f:
                for phage in phages:
                    f.write(f"{phage.accession}\t{phage.host}\t{phage.lifestyle}\n")
            logger.info(f"Saved {len(phages)} phage records to {output_path}")
        else:
            # Save full parsed metadata
            metadata_df.to_csv(output_path, sep='\t', index=False)
            logger.info(f"Saved parsed metadata to {output_path}")

    # Print summary statistics
    if args.stats:
        print("\n" + "=" * 60)
        print("INPHARED Metadata Summary")
        print("=" * 60)
        print(f"Total phages: {len(metadata_df)}")

        if 'Host' in metadata_df.columns:
            host_counts = metadata_df['Host'].value_counts().head(20)
            print(f"\nTop 20 hosts:")
            for host, count in host_counts.items():
                print(f"  {host}: {count}")

        print("=" * 60)

    return 0


# =============================================================================
# Feature Extraction Commands
# =============================================================================

def cmd_extract(args: argparse.Namespace) -> int:
    """Execute feature extraction subcommand."""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    if args.type == "phages":
        logger.info("Extracting phage features...")

        input_dir = args.input_dir or config.PHAGE_GENOME_DIR
        output_dir = args.output_dir or config.PHAGE_FEATURES_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        # Find GenBank files
        genbank_files = list(input_dir.glob("*.gb")) + list(input_dir.glob("*.gbk"))
        if not genbank_files:
            # Try to find combined file
            combined = list(input_dir.glob("*_genomes.gb"))
            if combined:
                genbank_files = combined

        if not genbank_files:
            logger.error(f"No GenBank files found in {input_dir}")
            return 1

        logger.info(f"Processing {len(genbank_files)} GenBank file(s)")

        all_features = []
        for gb_file in genbank_files:
            features_list = extract_features_from_genbank(gb_file)
            all_features.extend(features_list)
            logger.info(f"Extracted features from {len(features_list)} phages in {gb_file.name}")

        # Save features
        import json
        output_file = output_dir / "phage_features.json"
        features_dicts = [f.to_dict() for f in all_features]
        with open(output_file, 'w') as f:
            json.dump(features_dicts, f, indent=2)

        logger.info(f"Saved {len(all_features)} phage feature sets to {output_file}")
        return 0

    elif args.type == "bacteria":
        logger.info("Extracting bacterial features...")

        input_dir = args.input_dir or config.BACTERIA_GENOME_DIR
        output_dir = args.output_dir or config.BACTERIA_FEATURES_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        # Extract from directory (handles all GenBank files recursively)
        features_df = extract_from_directory(input_dir)

        if features_df.empty:
            logger.error(f"No bacterial features extracted from {input_dir}")
            return 1

        # Save features
        import json
        output_file = output_dir / "bacteria_features.json"
        features_df.to_json(output_file, orient="records", indent=2)

        logger.info(f"Saved {len(features_df)} bacterial feature sets to {output_file}")
        return 0

    else:
        logger.error(f"Unknown feature type: {args.type}")
        return 1


# =============================================================================
# Interaction Management Commands
# =============================================================================

def cmd_interactions(args: argparse.Namespace) -> int:
    """Execute interaction management subcommand."""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    manager = InteractionManager()

    if args.action == "load":
        if not args.input:
            logger.error("Input file required for load action")
            return 1

        input_path = Path(args.input)
        if not input_path.exists():
            logger.error(f"Input file not found: {input_path}")
            return 1

        if args.matrix:
            # Load host range matrix
            dataset = manager.load_host_range_matrix(
                filepath=input_path,
                source_paper=args.source_paper or "unknown",
                phage_axis=args.phage_axis or "rows",
            )
        else:
            # Load standard CSV
            dataset = manager.load_csv(
                filepath=input_path,
                source_paper=args.source_paper,
            )

        logger.info(f"Loaded {len(dataset)} interactions from {input_path}")

        # Save to processed directory
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = config.INTERACTIONS_DIR / "interactions_loaded.csv"

        manager.save_combined_dataset(output_path)
        logger.info(f"Saved interactions to {output_path}")
        return 0

    elif args.action == "merge":
        # Merge multiple interaction files
        input_files = [Path(f) for f in args.input_files]

        for input_file in input_files:
            if not input_file.exists():
                logger.warning(f"File not found, skipping: {input_file}")
                continue
            manager.load_csv(input_file)

        # Deduplicate
        removed = manager.deduplicate()
        logger.info(f"Removed {removed} duplicate interactions")

        # Save merged dataset
        output_path = Path(args.output) if args.output else config.INTERACTIONS_DIR / "interactions_merged.csv"
        manager.save_combined_dataset(output_path)
        logger.info(f"Saved merged dataset to {output_path}")
        return 0

    elif args.action == "stats":
        # Load and show statistics
        input_path = Path(args.input) if args.input else config.INTERACTIONS_DIR / "interactions_merged.csv"

        if not input_path.exists():
            logger.error(f"Interaction file not found: {input_path}")
            return 1

        manager.load_csv(input_path)
        stats = manager.get_statistics()

        print("\n" + "=" * 60)
        print("Interaction Dataset Statistics")
        print("=" * 60)
        for key, value in stats.items():
            print(f"  {key}: {value}")
        print("=" * 60)
        return 0

    else:
        logger.error(f"Unknown action: {args.action}")
        return 1


# =============================================================================
# Pipeline Commands
# =============================================================================

def cmd_pipeline(args: argparse.Namespace) -> int:
    """Execute pipeline subcommand."""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Create pipeline configuration
    pipeline_config = PipelineConfig(
        inphared_date=args.inphared_date or config.DEFAULT_INPHARED_DATE,
        bacteria_limit_per_pathogen=args.max_bacteria or 50,
    )

    pipeline = DataPipeline(config=pipeline_config)

    if args.action == "run":
        logger.info("Running full data processing pipeline...")

        try:
            results = pipeline.run_full_pipeline(
                skip_download=args.skip_download,
                force_all=args.force,
            )

            # Print summary
            print("\n" + "=" * 60)
            print("Pipeline Execution Summary")
            print("=" * 60)
            for stage, result in results.items():
                status = "✓" if result.get("success", False) else "✗"
                print(f"  {status} {stage}")
            print("=" * 60)

            return 0 if all(r.get("success", False) for r in results.values()) else 1

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return 1

    elif args.action == "status":
        # Show pipeline status
        print("\n" + "=" * 60)
        print("Pipeline Status")
        print("=" * 60)
        print(f"  State file: {pipeline.state_file}")

        if pipeline.state_file.exists():
            state = pipeline.state
            print(f"\n  Completed stages:")
            for stage in state.completed_stages:
                print(f"    ✓ {stage}")

            print(f"\n  Current stage: {state.current_stage or 'None'}")
            print(f"  Started at: {state.started_at}")

            if state.errors:
                print(f"\n  Errors:")
                for error in state.errors:
                    print(f"    ✗ {error}")
        else:
            print("  No previous pipeline state found")

        print("=" * 60)
        return 0

    elif args.action == "reset":
        # Reset pipeline state
        if pipeline.state_file.exists():
            pipeline.state_file.unlink()
            logger.info("Pipeline state reset")
        else:
            logger.info("No pipeline state to reset")
        return 0

    else:
        logger.error(f"Unknown action: {args.action}")
        return 1


# =============================================================================
# Quality Control Commands
# =============================================================================

def cmd_qc(args: argparse.Namespace) -> int:
    """Execute quality control subcommand."""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    if args.action == "run":
        logger.info("Running comprehensive quality control checks...")

        # Determine what to check based on available data
        phage_features_file = config.PHAGE_FEATURES_DIR / "phage_features.json"
        bacteria_features_file = config.BACTERIA_FEATURES_DIR / "bacteria_features.json"
        interactions_file = config.INTERACTIONS_DIR / "interactions_merged.csv"
        ml_features_file = config.ML_DATA_DIR / "feature_matrix.csv"
        ml_labels_file = config.ML_DATA_DIR / "labels.csv"

        reports = {}

        # Load and check phage features
        if phage_features_file.exists():
            import json
            with open(phage_features_file) as f:
                phage_data = json.load(f)

            import pandas as pd
            phage_df = pd.DataFrame(phage_data)
            report = qc_phage_features(phage_df)
            reports["phage_features"] = report
            logger.info(f"Phage QC: {report.passed}/{report.total} checks passed")
        else:
            logger.warning(f"Phage features not found at {phage_features_file}")

        # Load and check bacteria features
        if bacteria_features_file.exists():
            import json
            with open(bacteria_features_file) as f:
                bacteria_data = json.load(f)

            import pandas as pd
            bacteria_df = pd.DataFrame(bacteria_data)
            report = qc_bacteria_features(bacteria_df)
            reports["bacteria_features"] = report
            logger.info(f"Bacteria QC: {report.passed}/{report.total} checks passed")
        else:
            logger.warning(f"Bacteria features not found at {bacteria_features_file}")

        # Load and check interactions
        if interactions_file.exists():
            import pandas as pd
            interactions_df = pd.read_csv(interactions_file)
            report = qc_interactions(interactions_df)
            reports["interactions"] = report
            logger.info(f"Interactions QC: {report.passed}/{report.total} checks passed")
        else:
            logger.warning(f"Interactions not found at {interactions_file}")

        # Load and check ML dataset
        if ml_features_file.exists() and ml_labels_file.exists():
            import pandas as pd
            features_df = pd.read_csv(ml_features_file)
            labels_df = pd.read_csv(ml_labels_file)
            report = qc_ml_dataset(features_df, labels_df)
            reports["ml_dataset"] = report
            logger.info(f"ML Dataset QC: {report.passed}/{report.total} checks passed")
        else:
            logger.warning("ML dataset not found")

        # Print summary
        print("\n" + "=" * 60)
        print("Quality Control Summary")
        print("=" * 60)

        total_passed = 0
        total_checks = 0

        for name, report in reports.items():
            status = "PASS" if report.overall_pass else "FAIL"
            print(f"\n  {name}: {status}")
            print(f"    Checks: {report.passed}/{report.total}")

            total_passed += report.passed
            total_checks += report.total

            # Show failed checks
            failed = [r for r in report.results if not r.passed]
            if failed and args.verbose:
                print(f"    Failed checks:")
                for result in failed:
                    print(f"      - {result.check_name}: {result.message}")

        print("\n" + "-" * 60)
        print(f"  Overall: {total_passed}/{total_checks} checks passed")
        print("=" * 60)

        # Save report if requested
        if args.output:
            import json
            output_path = Path(args.output)
            report_dict = {
                name: {
                    "overall_pass": r.overall_pass,
                    "passed": r.passed,
                    "total": r.total,
                    "results": [
                        {
                            "check_name": res.check_name,
                            "passed": res.passed,
                            "message": res.message,
                            "severity": res.severity,
                        }
                        for res in r.results
                    ]
                }
                for name, r in reports.items()
            }
            with open(output_path, 'w') as f:
                json.dump(report_dict, f, indent=2)
            logger.info(f"Saved QC report to {output_path}")

        return 0 if all(r.overall_pass for r in reports.values()) else 1

    else:
        logger.error(f"Unknown action: {args.action}")
        return 1


# =============================================================================
# Training Commands
# =============================================================================

def cmd_train(args: argparse.Namespace) -> int:
    """Execute training subcommand."""
    import pandas as pd

    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    if args.action == "run":
        # Load ML-ready data
        if args.data:
            data_path = Path(args.data)
        else:
            # Look for default ML data
            data_path = config.ML_DATA_DIR / "ml_dataset.parquet"
            if not data_path.exists():
                data_path = config.ML_DATA_DIR / "feature_matrix.csv"

        if not data_path.exists():
            logger.error(f"Training data not found at {data_path}")
            logger.info("Run 'phagenius pipeline run' first to generate ML-ready data")
            return 1

        logger.info(f"Loading training data from {data_path}")

        # Load data based on format
        if data_path.suffix == ".parquet":
            data = pd.read_parquet(data_path)
        else:
            data = pd.read_csv(data_path)

        # Separate features and labels
        label_col = args.label_column or "label"
        if label_col not in data.columns:
            logger.error(f"Label column '{label_col}' not found in data")
            logger.info(f"Available columns: {list(data.columns)}")
            return 1

        # Drop non-feature columns
        drop_cols = [label_col, "interaction_id", "phage_id", "bacteria_id"]
        feature_cols = [c for c in data.columns if c not in drop_cols]

        X = data[feature_cols]
        y = data[label_col]

        logger.info(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
        logger.info(f"Class distribution: {y.value_counts().to_dict()}")

        # Create model configuration
        model_config = ModelConfig(
            model_type=args.model,
            handle_imbalance=not args.no_balance,
            random_state=args.seed,
        )

        # Create training configuration
        training_config = TrainingConfig(
            test_size=args.test_size,
            cv_folds=args.cv_folds,
            tune_hyperparams=args.tune,
            tuning_method=args.tune_method,
            n_iter=args.tune_iter,
            output_dir=Path(args.output) if args.output else config.MODELS_DIR,
            random_state=args.seed,
            calibrate=args.calibrate,
            calibration_method=args.calibration_method,
        )

        # Run training
        pipeline = TrainingPipeline(model_config, training_config)

        try:
            predictor, results = pipeline.run(X, y, feature_names=feature_cols)

            print("\n" + "=" * 60)
            print("Training Complete!")
            print("=" * 60)
            print(f"Model: {args.model}")
            print(f"Test F1: {results.f1:.4f}")
            print(f"Test AUC-ROC: {results.auc_roc:.4f}")
            print(f"Test AUC-PR: {results.auc_pr:.4f}")
            print(f"Test MCC: {results.mcc:.4f}")
            print("=" * 60)

            # Show top features
            top_features = predictor.get_top_features(10)
            if top_features:
                print("\nTop 10 Features:")
                for i, feat in enumerate(top_features, 1):
                    print(f"  {i}. {feat}")

            # Generate visualizations if requested
            if args.visualize:
                from .visualization import generate_all_plots

                # Determine plot directory
                if args.plot_dir:
                    plot_dir = args.plot_dir
                else:
                    output_dir = Path(args.output) if args.output else config.MODELS_DIR
                    plot_dir = output_dir / "plots"

                logger.info(f"Generating training visualizations in {plot_dir}")

                # Get predictions for visualization
                y_train_pred = predictor.predict(pipeline.X_train)
                y_train_proba = predictor.predict_proba(pipeline.X_train)[:, 1]
                y_test_pred = results.y_pred
                y_test_proba = results.y_proba

                # Get feature importances
                feature_importances = predictor.get_feature_importances()

                # Convert results to dict
                results_dict = {
                    "f1": results.f1,
                    "precision": results.precision,
                    "recall": results.recall,
                    "auc_roc": results.auc_roc,
                    "auc_pr": results.auc_pr,
                    "mcc": results.mcc,
                }

                # Generate all plots
                plot_paths = generate_all_plots(
                    y_train=pipeline.y_train,
                    y_test=pipeline.y_test,
                    y_pred=y_test_pred,
                    y_proba=y_test_proba,
                    feature_names=feature_cols,
                    feature_importances=feature_importances,
                    results=results_dict,
                    output_dir=plot_dir,
                    model_name=args.model,
                )

                print(f"\n✓ Generated {len(plot_paths)} visualization plots in {plot_dir}")

            return 0

        except Exception as e:
            logger.error(f"Training failed: {e}")
            import traceback
            traceback.print_exc()
            return 1

    elif args.action == "compare":
        # Load data (same as above)
        if args.data:
            data_path = Path(args.data)
        else:
            data_path = config.ML_DATA_DIR / "ml_dataset.parquet"
            if not data_path.exists():
                data_path = config.ML_DATA_DIR / "feature_matrix.csv"

        if not data_path.exists():
            logger.error(f"Training data not found at {data_path}")
            return 1

        logger.info(f"Loading training data from {data_path}")

        if data_path.suffix == ".parquet":
            data = pd.read_parquet(data_path)
        else:
            data = pd.read_csv(data_path)

        label_col = args.label_column or "label"
        if label_col not in data.columns:
            logger.error(f"Label column '{label_col}' not found in data")
            return 1

        drop_cols = [label_col, "interaction_id", "phage_id", "bacteria_id"]
        feature_cols = [c for c in data.columns if c not in drop_cols]

        X = data[feature_cols]
        y = data[label_col]

        # Run comparison
        models_to_compare = args.models or ["xgboost", "random_forest", "gradient_boosting"]

        training_config = TrainingConfig(
            test_size=args.test_size,
            cv_folds=args.cv_folds,
            tune_hyperparams=False,  # Don't tune for comparison
            random_state=args.seed,
            calibrate=False,
        )

        comparison = ModelComparison(
            model_types=models_to_compare,
            training_config=training_config,
        )

        try:
            comparison.compare(X, y, feature_names=feature_cols)
            comparison.print_comparison()

            # Get and save best model
            best_type, best_predictor = comparison.get_best_model("f1")
            logger.info(f"Best model by F1: {best_type}")

            if args.output:
                output_path = Path(args.output) / f"best_model_{best_type}.joblib"
                best_predictor.save(output_path)
                logger.info(f"Best model saved to {output_path}")

            # Generate visualizations if requested
            if args.visualize:
                from .visualization import generate_all_plots

                # Determine plot directory
                if args.plot_dir:
                    plot_dir = Path(args.plot_dir)
                else:
                    output_dir = Path(args.output) if args.output else config.MODELS_DIR
                    plot_dir = output_dir / "plots"

                plot_dir.mkdir(parents=True, exist_ok=True)

                logger.info(f"Generating visualizations for {len(comparison.results)} models")

                # Generate plots for each model
                for model_type, results in comparison.results.items():
                    logger.info(f"  Creating plots for {model_type}...")

                    # Get the trained model and pipeline
                    predictor = comparison.trained_models[model_type]
                    pipeline = comparison.pipelines[model_type]

                    # Get feature importances
                    feature_importances = predictor.get_feature_importances()

                    # Get train/test splits from pipeline
                    y_train = pipeline.y_train
                    y_test = pipeline.y_test

                    # Convert results to dict
                    results_dict = {
                        "f1": results.f1,
                        "precision": results.precision,
                        "recall": results.recall,
                        "auc_roc": results.auc_roc,
                        "auc_pr": results.auc_pr,
                        "mcc": results.mcc,
                    }

                    # Generate all plots for this model
                    model_plot_dir = plot_dir / model_type
                    model_plot_dir.mkdir(parents=True, exist_ok=True)

                    plot_paths = generate_all_plots(
                        y_train=y_train,
                        y_test=y_test,
                        y_pred=results.y_pred,
                        y_proba=results.y_proba,
                        feature_names=feature_cols,
                        feature_importances=feature_importances,
                        results=results_dict,
                        output_dir=model_plot_dir,
                        model_name=model_type,
                    )

                print(f"\n✓ Generated visualizations for all {len(comparison.results)} models in {plot_dir}")

            return 0

        except Exception as e:
            logger.error(f"Model comparison failed: {e}")
            import traceback
            traceback.print_exc()
            return 1

    elif args.action == "evaluate":
        # Load model
        if not args.model_path:
            model_path = config.MODELS_DIR / "interaction_predictor_latest.joblib"
        else:
            model_path = Path(args.model_path)

        if not model_path.exists():
            logger.error(f"Model not found at {model_path}")
            return 1

        logger.info(f"Loading model from {model_path}")
        predictor = InteractionPredictor.load(model_path)

        # Load test data
        if args.data:
            data_path = Path(args.data)
        else:
            data_path = config.ML_DATA_DIR / "ml_dataset.parquet"
            if not data_path.exists():
                data_path = config.ML_DATA_DIR / "feature_matrix.csv"

        if not data_path.exists():
            logger.error(f"Test data not found at {data_path}")
            return 1

        if data_path.suffix == ".parquet":
            data = pd.read_parquet(data_path)
        else:
            data = pd.read_csv(data_path)

        label_col = args.label_column or "label"
        drop_cols = [label_col, "interaction_id", "phage_id", "bacteria_id"]
        feature_cols = [c for c in data.columns if c not in drop_cols]

        X = data[feature_cols].values
        y = data[label_col].values

        # Evaluate
        pipeline = TrainingPipeline()
        pipeline.predictor = predictor
        pipeline.model = predictor.model

        results = pipeline.evaluate(X, y)

        return 0

    elif args.action == "info":
        # Show model info
        if not args.model_path:
            model_path = config.MODELS_DIR / "interaction_predictor_latest.joblib"
        else:
            model_path = Path(args.model_path)

        if not model_path.exists():
            logger.error(f"Model not found at {model_path}")
            return 1

        predictor = InteractionPredictor.load(model_path)
        predictor.print_summary()

        return 0

    else:
        logger.error(f"Unknown action: {args.action}")
        return 1


# =============================================================================
# Prediction Commands
# =============================================================================

def cmd_predict(args: argparse.Namespace) -> int:
    """Execute prediction subcommand."""
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    model_path = args.model or config.MODELS_DIR / "interaction_predictor_latest.joblib"
    preprocessing_path = args.preprocessing or config.PREPROCESSING_DIR

    output_path = Path(args.output) if args.output else None
    output_dir = output_path.parent if output_path else config.OUTPUTS_DIR / "predictions"

    pred_config = PredictionConfig(
        model_path=Path(model_path),
        preprocessing_path=Path(preprocessing_path),
        threshold=args.threshold,
        batch_size=args.batch_size,
        use_calibration=not args.no_calibration,
        use_host_filter=not args.no_host_filter,
        output_dir=output_dir,
    )

    pipeline = PredictionPipeline(pred_config)

    try:
        results = pipeline.run(
            phage_input=args.phages,
            bacteria_input=args.bacteria,
            pairs_input=args.pairs,
            output_path=output_path,
            matrix_output=args.matrix_output,
        )
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}")
        return 1

    logger.info("Predictions written to %s", results["predictions_path"])
    if results.get("matrix_path"):
        logger.info("Prediction matrix written to %s", results["matrix_path"])

    return 0


# =============================================================================
# Cocktail Optimization Commands
# =============================================================================

def cmd_cocktail(args: argparse.Namespace) -> int:
    """Execute cocktail optimization subcommand."""
    import pandas as pd

    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Configure optimizer
    cocktail_config = CocktailConfig(
        method=args.method if args.method != "compare" else "auto",
        max_phages=args.max_phages,
        probability_threshold=args.threshold,
        min_coverage=args.min_coverage,
        diversity_weight=args.diversity_weight,
        ga_generations=args.ga_generations,
        ga_population_size=args.ga_population,
        random_state=args.seed,
    )

    optimizer = CocktailOptimizer(cocktail_config)

    # Load predictions
    predictions_path = Path(args.predictions)
    if not predictions_path.exists():
        logger.error(f"Predictions file not found: {predictions_path}")
        return 1

    logger.info(f"Loading predictions from {predictions_path}")
    predictions = pd.read_csv(predictions_path)

    # Determine probability column
    if "probability" in predictions.columns:
        prob_col = "probability"
    elif "prediction" in predictions.columns:
        prob_col = "prediction"
    else:
        logger.error("Predictions must have 'probability' or 'prediction' column")
        return 1

    # Pivot to matrix
    matrix = predictions.pivot(
        index="phage_id",
        columns="bacteria_id",
        values=prob_col,
    ).fillna(0)

    phage_ids = list(matrix.index)
    bacteria_ids = list(matrix.columns)

    logger.info(f"Loaded {len(phage_ids)} phages × {len(bacteria_ids)} bacteria")

    # Run optimization
    if args.method == "compare":
        logger.info("Comparing all optimization methods...")
        comparison = optimizer.compare_methods(
            matrix.values,
            phage_ids=phage_ids,
            bacteria_ids=bacteria_ids,
        )

        print("\n" + "=" * 80)
        print("Cocktail Optimization Method Comparison")
        print("=" * 80)
        print(comparison.to_string(index=False))
        print("=" * 80)

        if args.output:
            output_path = Path(args.output)
            comparison.to_csv(output_path, index=False)
            logger.info(f"Comparison saved to {output_path}")

    else:
        result = optimizer.optimize(
            matrix.values,
            phage_ids=phage_ids,
            bacteria_ids=bacteria_ids,
        )

        print(result.summary())

        if args.output:
            output_path = Path(args.output)
            optimizer.save_result(result, output_path)

    return 0


# =============================================================================
# Main Entry Point
# =============================================================================

def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="phagenius",
        description="PhaGenius: AI-Designed Phage Cocktails for Drug-Resistant Infections",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  phagenius download all                   Download all data sources
  phagenius download phages --metadata-only  Download only INPHARED metadata
  phagenius parse --filter-hosts --stats   Parse and filter INPHARED data
  phagenius extract phages                 Extract phage features from genomes
  phagenius pipeline run --stages all -o results/   Run full data processing pipeline
  phagenius qc run --verbose               Run quality control checks
  phagenius train run -m xgboost --visualize   Train XGBoost model with plots
  phagenius train compare                  Compare multiple models
  phagenius train run --tune --visualize   Train with hyperparameter tuning and visualization
  phagenius predict --phages p.csv --bacteria b.csv   Predict interactions
  phagenius cocktail -p predictions.csv    Optimize phage cocktail
  phagenius cocktail -p preds.csv -m compare   Compare optimization methods

For more information on each command, use: phagenius <command> --help
        """,
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # -------------------------------------------------------------------------
    # Download subcommand
    # -------------------------------------------------------------------------
    download_parser = subparsers.add_parser(
        "download",
        help="Download genomic data from INPHARED and NCBI",
    )
    download_parser.add_argument(
        "source",
        choices=["all", "phages", "bacteria"],
        help="Data source to download",
    )
    download_parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        help="Output directory for downloaded files",
    )
    download_parser.add_argument(
        "--inphared-date",
        help=f"INPHARED release date (default: {config.DEFAULT_INPHARED_DATE})",
    )
    download_parser.add_argument(
        "--priority",
        type=int,
        default=2,
        help="Maximum pathogen priority level to download (1-3, default: 2)",
    )
    download_parser.add_argument(
        "--pathogen",
        help="Specific pathogen to download (e.g., klebsiella_pneumoniae)",
    )
    download_parser.add_argument(
        "--max-genomes",
        type=int,
        help="Maximum number of genomes to download per pathogen",
    )
    download_parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Download only metadata (no genomes)",
    )
    download_parser.add_argument(
        "--genomes-only",
        action="store_true",
        help="Download only genomes (no metadata)",
    )
    download_parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Force re-download even if files exist",
    )
    download_parser.set_defaults(func=cmd_download)

    # -------------------------------------------------------------------------
    # Parse subcommand
    # -------------------------------------------------------------------------
    parse_parser = subparsers.add_parser(
        "parse",
        help="Parse INPHARED metadata",
    )
    parse_parser.add_argument(
        "-i", "--input",
        type=Path,
        help="Input INPHARED metadata TSV file",
    )
    parse_parser.add_argument(
        "-o", "--output",
        help="Output file for parsed/filtered data",
    )
    parse_parser.add_argument(
        "--inphared-date",
        help="INPHARED release date for default file location",
    )
    parse_parser.add_argument(
        "--filter-hosts",
        action="store_true",
        help="Filter to phages targeting priority pathogens",
    )
    parse_parser.add_argument(
        "--lytic-only",
        action="store_true",
        help="Filter to lytic phages only",
    )
    parse_parser.add_argument(
        "--priority",
        type=int,
        default=2,
        help="Maximum pathogen priority level (1-3, default: 2)",
    )
    parse_parser.add_argument(
        "--stats",
        action="store_true",
        help="Print summary statistics",
    )
    parse_parser.set_defaults(func=cmd_parse)

    # -------------------------------------------------------------------------
    # Extract subcommand
    # -------------------------------------------------------------------------
    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract features from genomes",
    )
    extract_parser.add_argument(
        "type",
        choices=["phages", "bacteria"],
        help="Type of features to extract",
    )
    extract_parser.add_argument(
        "-i", "--input-dir",
        type=Path,
        help="Input directory containing GenBank files",
    )
    extract_parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        help="Output directory for extracted features",
    )
    extract_parser.set_defaults(func=cmd_extract)

    # -------------------------------------------------------------------------
    # Interactions subcommand
    # -------------------------------------------------------------------------
    interactions_parser = subparsers.add_parser(
        "interactions",
        help="Manage phage-bacteria interaction data",
    )
    interactions_parser.add_argument(
        "action",
        choices=["load", "merge", "stats"],
        help="Action to perform",
    )
    interactions_parser.add_argument(
        "-i", "--input",
        help="Input file for load/stats actions",
    )
    interactions_parser.add_argument(
        "--input-files",
        nargs="+",
        help="Multiple input files for merge action",
    )
    interactions_parser.add_argument(
        "-o", "--output",
        help="Output file",
    )
    interactions_parser.add_argument(
        "--source-paper",
        help="Source paper identifier",
    )
    interactions_parser.add_argument(
        "--matrix",
        action="store_true",
        help="Input is a host range matrix",
    )
    interactions_parser.add_argument(
        "--phage-axis",
        choices=["rows", "columns"],
        default="rows",
        help="Axis containing phages in matrix (default: rows)",
    )
    interactions_parser.set_defaults(func=cmd_interactions)

    # -------------------------------------------------------------------------
    # Pipeline subcommand
    # -------------------------------------------------------------------------
    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run data processing pipeline",
    )
    pipeline_parser.add_argument(
        "action",
        choices=["run", "status", "reset"],
        help="Pipeline action",
    )
    pipeline_parser.add_argument(
        "--stages",
        choices=["all", "download", "parse", "extract", "engineer", "qc", "interactions"],
        default="all",
        help="Pipeline stages to run (default: all)",
    )
    pipeline_parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        help="Output directory for pipeline results",
    )
    pipeline_parser.add_argument(
        "--inphared-date",
        help="INPHARED release date",
    )
    pipeline_parser.add_argument(
        "--priority",
        type=int,
        default=2,
        help="Maximum pathogen priority level (1-3, default: 2)",
    )
    pipeline_parser.add_argument(
        "--max-bacteria",
        type=int,
        help="Maximum bacteria per pathogen",
    )
    pipeline_parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download stage (use existing data)",
    )
    pipeline_parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Force re-run all stages",
    )
    pipeline_parser.set_defaults(func=cmd_pipeline)

    # -------------------------------------------------------------------------
    # QC subcommand
    # -------------------------------------------------------------------------
    qc_parser = subparsers.add_parser(
        "qc",
        help="Run quality control checks",
    )
    qc_parser.add_argument(
        "action",
        choices=["run"],
        default="run",
        nargs="?",
        help="QC action (default: run)",
    )
    qc_parser.add_argument(
        "-o", "--output",
        help="Output file for QC report (JSON)",
    )
    qc_parser.set_defaults(func=cmd_qc)

    # -------------------------------------------------------------------------
    # Train subcommand
    # -------------------------------------------------------------------------
    train_parser = subparsers.add_parser(
        "train",
        help="Train and evaluate ML models",
    )
    train_parser.add_argument(
        "action",
        choices=["run", "compare", "evaluate", "info"],
        help="Training action: run (train model), compare (compare models), evaluate (evaluate saved model), info (show model info)",
    )
    train_parser.add_argument(
        "-d", "--data",
        type=Path,
        help="Path to ML-ready dataset (parquet or CSV)",
    )
    train_parser.add_argument(
        "-m", "--model",
        choices=["xgboost", "random_forest", "gradient_boosting", "mlp", "ensemble"],
        default="xgboost",
        help="Model type to train (default: xgboost)",
    )
    train_parser.add_argument(
        "--models",
        nargs="+",
        choices=["xgboost", "random_forest", "gradient_boosting", "mlp"],
        help="Models to compare (for compare action)",
    )
    train_parser.add_argument(
        "--model-path",
        type=Path,
        help="Path to saved model (for evaluate/info actions)",
    )
    train_parser.add_argument(
        "--label-column",
        default="label",
        help="Name of label column in data (default: label)",
    )
    train_parser.add_argument(
        "-o", "--output",
        help="Output directory for trained models",
    )
    train_parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning",
    )
    train_parser.add_argument(
        "--tune-method",
        choices=["grid", "random", "optuna"],
        default="random",
        help="Hyperparameter tuning method (default: random)",
    )
    train_parser.add_argument(
        "--tune-iter",
        type=int,
        default=50,
        help="Number of iterations for random/optuna search (default: 50)",
    )
    train_parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2)",
    )
    train_parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5)",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    train_parser.add_argument(
        "--no-balance",
        action="store_true",
        help="Disable class imbalance handling",
    )
    train_parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Fit a probability calibrator on the validation set",
    )
    train_parser.add_argument(
        "--calibration-method",
        choices=["sigmoid", "isotonic"],
        default="sigmoid",
        help="Calibration method (default: sigmoid)",
    )
    train_parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate training visualization plots",
    )
    train_parser.add_argument(
        "--plot-dir",
        type=Path,
        help="Directory to save plots (default: output-dir/plots)",
    )
    train_parser.set_defaults(func=cmd_train)

    # -------------------------------------------------------------------------
    # Predict subcommand
    # -------------------------------------------------------------------------
    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict phage-bacteria interactions",
    )
    predict_parser.add_argument(
        "--phages",
        type=Path,
        required=True,
        help="Phage features CSV/TSV/Parquet or GenBank file/directory",
    )
    predict_parser.add_argument(
        "--bacteria",
        type=Path,
        required=True,
        help="Bacteria features CSV/TSV/Parquet or GenBank file/directory",
    )
    predict_parser.add_argument(
        "--pairs",
        type=Path,
        help="Optional CSV/TSV with phage_id and bacteria_id pairs",
    )
    predict_parser.add_argument(
        "--model",
        type=Path,
        help="Path to trained model (.joblib)",
    )
    predict_parser.add_argument(
        "--preprocessing",
        type=Path,
        help="Preprocessing bundle path or directory",
    )
    predict_parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Output CSV for predictions",
    )
    predict_parser.add_argument(
        "--matrix-output",
        type=Path,
        help="Optional output CSV for prediction matrix",
    )
    predict_parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Probability threshold for binary predictions (default: 0.4)",
    )
    predict_parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Number of pairs to process per batch (default: 10000, reduce if memory issues)",
    )
    predict_parser.add_argument(
        "--no-host-filter",
        action="store_true",
        help="Disable host genus pre-filtering (predict all phage-bacteria pairs)",
    )
    predict_parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Disable probability calibration if available",
    )
    predict_parser.set_defaults(func=cmd_predict)

    # -------------------------------------------------------------------------
    # Cocktail optimization subcommand
    # -------------------------------------------------------------------------
    cocktail_parser = subparsers.add_parser(
        "cocktail",
        help="Optimize phage cocktail composition",
    )
    cocktail_parser.add_argument(
        "--predictions", "-p",
        type=Path,
        required=True,
        help="Path to predictions CSV (from predict command)",
    )
    cocktail_parser.add_argument(
        "--method", "-m",
        choices=["greedy", "ilp", "genetic", "auto", "compare"],
        default="auto",
        help="Optimization method (default: auto)",
    )
    cocktail_parser.add_argument(
        "--max-phages", "-k",
        type=int,
        default=5,
        help="Maximum phages in cocktail (default: 5)",
    )
    cocktail_parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.4,
        help="Probability threshold for infection (default: 0.4)",
    )
    cocktail_parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.8,
        help="Minimum coverage requirement (default: 0.8)",
    )
    cocktail_parser.add_argument(
        "--diversity-weight",
        type=float,
        default=0.2,
        help="Weight for receptor diversity in optimization (default: 0.2)",
    )
    cocktail_parser.add_argument(
        "--ga-generations",
        type=int,
        default=200,
        help="Generations for genetic algorithm (default: 200)",
    )
    cocktail_parser.add_argument(
        "--ga-population",
        type=int,
        default=100,
        help="Population size for genetic algorithm (default: 100)",
    )
    cocktail_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    cocktail_parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Output file for results (JSON for single, CSV for compare)",
    )
    cocktail_parser.set_defaults(func=cmd_cocktail)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Main entry point for CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)

    # Add verbose flag to args namespace if not present
    if not hasattr(args, 'verbose'):
        args.verbose = False

    if args.command is None:
        parser.print_help()
        return 0

    # Execute the appropriate subcommand
    if hasattr(args, 'func'):
        return args.func(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
