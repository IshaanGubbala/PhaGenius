"""
Quality control and validation module for PhaGenius.

This module provides:
1. Data quality checks for genomic data
2. Validation of feature extraction
3. Interaction data quality assessment
4. ML dataset validation
5. Comprehensive QC reports

QC is critical for ensuring the ML model trains on high-quality data.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR, REPORTS_DIR

logger = logging.getLogger(__name__)


@dataclass
class QCResult:
    """Result of a quality control check."""

    check_name: str
    passed: bool
    message: str
    severity: str = "warning"  # info, warning, error
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "check_name": self.check_name,
            "passed": self.passed,
            "message": self.message,
            "severity": self.severity,
            "details": self.details,
        }


@dataclass
class QCReport:
    """Comprehensive QC report for a dataset."""

    dataset_name: str
    generated_at: datetime = field(default_factory=datetime.now)
    results: list[QCResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Check if all critical checks passed."""
        return all(
            r.passed for r in self.results
            if r.severity == "error"
        )

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def n_failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    @property
    def n_warnings(self) -> int:
        return sum(
            1 for r in self.results
            if not r.passed and r.severity == "warning"
        )

    @property
    def n_errors(self) -> int:
        return sum(
            1 for r in self.results
            if not r.passed and r.severity == "error"
        )

    def add_result(self, result: QCResult) -> None:
        self.results.append(result)

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "generated_at": self.generated_at.isoformat(),
            "overall_passed": self.passed,
            "summary": {
                "total_checks": len(self.results),
                "passed": self.n_passed,
                "failed": self.n_failed,
                "warnings": self.n_warnings,
                "errors": self.n_errors,
            },
            "results": [r.to_dict() for r in self.results],
        }

    def save(self, filepath: Path | str) -> None:
        """Save report to JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def print_summary(self) -> None:
        """Print human-readable summary."""
        print("\n" + "=" * 60)
        print(f"QC Report: {self.dataset_name}")
        print("=" * 60)

        status = "PASSED" if self.passed else "FAILED"
        print(f"\nOverall Status: {status}")
        print(f"  Total checks: {len(self.results)}")
        print(f"  Passed: {self.n_passed}")
        print(f"  Warnings: {self.n_warnings}")
        print(f"  Errors: {self.n_errors}")

        if self.n_failed > 0:
            print("\nFailed checks:")
            for r in self.results:
                if not r.passed:
                    icon = "!" if r.severity == "error" else "?"
                    print(f"  [{icon}] {r.check_name}: {r.message}")

        print("\n" + "=" * 60)


# =============================================================================
# Phage Feature QC
# =============================================================================

def qc_phage_features(features_df: pd.DataFrame) -> QCReport:
    """
    Run quality control checks on phage features.

    Checks:
    - Data completeness
    - Value ranges
    - Feature distributions
    - Correlations
    """
    report = QCReport(dataset_name="Phage Features")

    # Check 1: Minimum samples
    n_samples = len(features_df)
    report.add_result(QCResult(
        check_name="minimum_samples",
        passed=n_samples >= 100,
        message=f"Dataset has {n_samples} samples (minimum: 100)",
        severity="error" if n_samples < 100 else "info",
        details={"n_samples": n_samples},
    ))

    # Check 2: Missing values
    missing_pct = features_df.isnull().mean() * 100
    high_missing = missing_pct[missing_pct > 10].to_dict()
    report.add_result(QCResult(
        check_name="missing_values",
        passed=len(high_missing) == 0,
        message=f"{len(high_missing)} columns have >10% missing values",
        severity="warning",
        details={"high_missing_columns": high_missing},
    ))

    # Check 3: Genome length range
    if "genome_length" in features_df.columns:
        min_len = features_df["genome_length"].min()
        max_len = features_df["genome_length"].max()
        valid_range = min_len >= 1000 and max_len <= 1_000_000
        report.add_result(QCResult(
            check_name="genome_length_range",
            passed=valid_range,
            message=f"Genome lengths: {min_len:,} - {max_len:,} bp",
            severity="warning" if not valid_range else "info",
            details={"min": min_len, "max": max_len},
        ))

    # Check 4: GC content range
    if "gc_content" in features_df.columns:
        min_gc = features_df["gc_content"].min()
        max_gc = features_df["gc_content"].max()
        valid_gc = min_gc >= 20 and max_gc <= 80
        report.add_result(QCResult(
            check_name="gc_content_range",
            passed=valid_gc,
            message=f"GC content: {min_gc:.1f}% - {max_gc:.1f}%",
            severity="warning" if not valid_gc else "info",
            details={"min": min_gc, "max": max_gc},
        ))

    # Check 5: Feature variance
    bool_cols = [c for c in features_df.columns if c.startswith("has_")]
    low_variance = []
    for col in bool_cols:
        if col in features_df.columns:
            pct_true = features_df[col].mean() * 100
            if pct_true < 1 or pct_true > 99:
                low_variance.append((col, pct_true))

    report.add_result(QCResult(
        check_name="feature_variance",
        passed=len(low_variance) <= 3,
        message=f"{len(low_variance)} boolean features have <1% or >99% prevalence",
        severity="warning" if low_variance else "info",
        details={"low_variance_features": low_variance},
    ))

    # Check 6: Lifestyle distribution
    if "lifestyle" in features_df.columns:
        lifestyle_dist = features_df["lifestyle"].value_counts(normalize=True) * 100
        report.add_result(QCResult(
            check_name="lifestyle_distribution",
            passed=True,
            message=f"Lifestyle distribution: {lifestyle_dist.to_dict()}",
            severity="info",
            details={"distribution": lifestyle_dist.to_dict()},
        ))

    # Check 7: Duplicate IDs
    if "phage_id" in features_df.columns:
        n_duplicates = features_df["phage_id"].duplicated().sum()
        report.add_result(QCResult(
            check_name="duplicate_ids",
            passed=n_duplicates == 0,
            message=f"{n_duplicates} duplicate phage IDs found",
            severity="error" if n_duplicates > 0 else "info",
            details={"n_duplicates": n_duplicates},
        ))

    return report


# =============================================================================
# Bacteria Feature QC
# =============================================================================

def qc_bacteria_features(features_df: pd.DataFrame) -> QCReport:
    """
    Run quality control checks on bacterial features.

    Checks:
    - Data completeness
    - Value ranges
    - AMR prevalence
    - Defense system counts
    """
    report = QCReport(dataset_name="Bacteria Features")

    # Check 1: Minimum samples
    n_samples = len(features_df)
    report.add_result(QCResult(
        check_name="minimum_samples",
        passed=n_samples >= 50,
        message=f"Dataset has {n_samples} samples (minimum: 50)",
        severity="error" if n_samples < 50 else "info",
        details={"n_samples": n_samples},
    ))

    # Check 2: Genome length range
    if "genome_length" in features_df.columns:
        min_len = features_df["genome_length"].min()
        max_len = features_df["genome_length"].max()
        valid_range = min_len >= 500_000 and max_len <= 15_000_000
        report.add_result(QCResult(
            check_name="genome_length_range",
            passed=valid_range,
            message=f"Genome lengths: {min_len:,} - {max_len:,} bp",
            severity="warning" if not valid_range else "info",
            details={"min": min_len, "max": max_len},
        ))

    # Check 3: AMR gene counts
    if "num_amr_genes" in features_df.columns:
        max_amr = features_df["num_amr_genes"].max()
        report.add_result(QCResult(
            check_name="amr_gene_counts",
            passed=max_amr < 100,
            message=f"Max AMR genes per genome: {max_amr}",
            severity="warning" if max_amr >= 100 else "info",
            details={"max_amr_genes": max_amr},
        ))

    # Check 4: Defense system distribution
    if "total_defense_systems" in features_df.columns:
        mean_defense = features_df["total_defense_systems"].mean()
        max_defense = features_df["total_defense_systems"].max()
        report.add_result(QCResult(
            check_name="defense_systems",
            passed=True,
            message=f"Defense systems: mean={mean_defense:.1f}, max={max_defense}",
            severity="info",
            details={"mean": mean_defense, "max": max_defense},
        ))

    # Check 5: Receptor prevalence
    receptor_cols = [c for c in features_df.columns if c.startswith("has_omp")]
    if receptor_cols:
        any_receptor = features_df[receptor_cols].any(axis=1).mean() * 100
        report.add_result(QCResult(
            check_name="receptor_coverage",
            passed=any_receptor >= 50,
            message=f"{any_receptor:.1f}% of bacteria have at least one receptor annotated",
            severity="warning" if any_receptor < 50 else "info",
            details={"percent_with_receptor": any_receptor},
        ))

    # Check 6: Species diversity
    if "species" in features_df.columns:
        n_species = features_df["species"].nunique()
        report.add_result(QCResult(
            check_name="species_diversity",
            passed=True,
            message=f"{n_species} unique species in dataset",
            severity="info",
            details={"n_species": n_species},
        ))

    return report


# =============================================================================
# Interaction Data QC
# =============================================================================

def qc_interactions(interactions_df: pd.DataFrame) -> QCReport:
    """
    Run quality control checks on interaction data.

    Checks:
    - Data completeness
    - Class balance
    - Coverage
    - Data source distribution
    """
    report = QCReport(dataset_name="Interaction Data")

    # Check 1: Minimum interactions
    n_samples = len(interactions_df)
    report.add_result(QCResult(
        check_name="minimum_interactions",
        passed=n_samples >= 1000,
        message=f"Dataset has {n_samples} interactions (minimum: 1000)",
        severity="error" if n_samples < 1000 else "info",
        details={"n_interactions": n_samples},
    ))

    # Check 2: Class balance
    if "interaction" in interactions_df.columns:
        positive_pct = (interactions_df["interaction"] == 1).mean() * 100
        balanced = 20 <= positive_pct <= 80
        report.add_result(QCResult(
            check_name="class_balance",
            passed=balanced,
            message=f"Positive interactions: {positive_pct:.1f}%",
            severity="warning" if not balanced else "info",
            details={"positive_percent": positive_pct},
        ))

    # Check 3: Unique phages and bacteria
    if "phage_id" in interactions_df.columns and "bacteria_id" in interactions_df.columns:
        n_phages = interactions_df["phage_id"].nunique()
        n_bacteria = interactions_df["bacteria_id"].nunique()
        report.add_result(QCResult(
            check_name="coverage",
            passed=n_phages >= 10 and n_bacteria >= 10,
            message=f"{n_phages} unique phages, {n_bacteria} unique bacteria",
            severity="warning" if n_phages < 10 or n_bacteria < 10 else "info",
            details={"n_phages": n_phages, "n_bacteria": n_bacteria},
        ))

    # Check 4: Average interactions per phage
    if "phage_id" in interactions_df.columns:
        interactions_per_phage = interactions_df.groupby("phage_id").size()
        mean_per_phage = interactions_per_phage.mean()
        report.add_result(QCResult(
            check_name="interactions_per_phage",
            passed=mean_per_phage >= 5,
            message=f"Average {mean_per_phage:.1f} interactions per phage",
            severity="warning" if mean_per_phage < 5 else "info",
            details={"mean": mean_per_phage},
        ))

    # Check 5: Data source distribution
    if "source_paper" in interactions_df.columns:
        n_sources = interactions_df["source_paper"].nunique()
        source_dist = interactions_df["source_paper"].value_counts().to_dict()
        report.add_result(QCResult(
            check_name="data_sources",
            passed=n_sources >= 3,
            message=f"Data from {n_sources} sources",
            severity="warning" if n_sources < 3 else "info",
            details={"n_sources": n_sources, "top_sources": dict(list(source_dist.items())[:5])},
        ))

    # Check 6: Missing accessions
    if "phage_accession" in interactions_df.columns:
        missing_phage_acc = interactions_df["phage_accession"].isna().mean() * 100
        report.add_result(QCResult(
            check_name="phage_accessions",
            passed=missing_phage_acc < 50,
            message=f"{missing_phage_acc:.1f}% missing phage accessions",
            severity="warning" if missing_phage_acc >= 50 else "info",
            details={"missing_percent": missing_phage_acc},
        ))

    return report


# =============================================================================
# ML Dataset QC
# =============================================================================

def qc_ml_dataset(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> QCReport:
    """
    Run quality control checks on ML-ready dataset.

    Checks:
    - Data shape and types
    - Missing values
    - Feature scaling
    - Class distribution
    - Feature correlations
    """
    report = QCReport(dataset_name="ML Dataset")

    # Check 1: Data shape
    n_samples, n_features = X.shape
    report.add_result(QCResult(
        check_name="data_shape",
        passed=n_samples >= 500 and n_features >= 10,
        message=f"Shape: {n_samples} samples, {n_features} features",
        severity="error" if n_samples < 500 else "info",
        details={"n_samples": n_samples, "n_features": n_features},
    ))

    # Check 2: Missing/NaN values
    nan_count = np.isnan(X).sum()
    report.add_result(QCResult(
        check_name="missing_values",
        passed=nan_count == 0,
        message=f"{nan_count} NaN values in feature matrix",
        severity="error" if nan_count > 0 else "info",
        details={"nan_count": int(nan_count)},
    ))

    # Check 3: Infinite values
    inf_count = np.isinf(X).sum()
    report.add_result(QCResult(
        check_name="infinite_values",
        passed=inf_count == 0,
        message=f"{inf_count} infinite values in feature matrix",
        severity="error" if inf_count > 0 else "info",
        details={"inf_count": int(inf_count)},
    ))

    # Check 4: Feature scaling
    feature_means = np.abs(X.mean(axis=0))
    feature_stds = X.std(axis=0)
    well_scaled = (feature_means < 10).all() and (feature_stds > 0.1).all()
    report.add_result(QCResult(
        check_name="feature_scaling",
        passed=well_scaled,
        message="Features appear to be scaled" if well_scaled else "Some features may not be well scaled",
        severity="warning" if not well_scaled else "info",
        details={
            "mean_range": [float(feature_means.min()), float(feature_means.max())],
            "std_range": [float(feature_stds.min()), float(feature_stds.max())],
        },
    ))

    # Check 5: Zero variance features
    zero_var = np.where(feature_stds == 0)[0]
    report.add_result(QCResult(
        check_name="zero_variance",
        passed=len(zero_var) == 0,
        message=f"{len(zero_var)} features have zero variance",
        severity="warning" if len(zero_var) > 0 else "info",
        details={"zero_var_indices": zero_var.tolist()},
    ))

    # Check 6: Class distribution
    unique, counts = np.unique(y, return_counts=True)
    class_dist = dict(zip(unique.tolist(), counts.tolist()))
    min_class = min(counts)
    balanced = min_class >= 100
    report.add_result(QCResult(
        check_name="class_distribution",
        passed=balanced,
        message=f"Class distribution: {class_dist}",
        severity="warning" if not balanced else "info",
        details={"distribution": class_dist, "min_class_size": int(min_class)},
    ))

    # Check 7: Feature correlations (high correlation = redundancy)
    if n_features > 1:
        corr_matrix = np.corrcoef(X.T)
        # Get upper triangle (excluding diagonal)
        upper_tri = np.triu(corr_matrix, k=1)
        high_corr = np.sum(np.abs(upper_tri) > 0.95)
        report.add_result(QCResult(
            check_name="feature_correlations",
            passed=high_corr < n_features * 0.1,
            message=f"{high_corr} feature pairs with correlation > 0.95",
            severity="warning" if high_corr >= n_features * 0.1 else "info",
            details={"high_correlation_pairs": int(high_corr)},
        ))

    return report


# =============================================================================
# Comprehensive QC
# =============================================================================

def run_comprehensive_qc(
    phage_features_path: Path | str | None = None,
    bacteria_features_path: Path | str | None = None,
    interactions_path: Path | str | None = None,
    ml_features_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, QCReport]:
    """
    Run comprehensive QC on all pipeline outputs.

    Args:
        phage_features_path: Path to phage features CSV
        bacteria_features_path: Path to bacteria features CSV
        interactions_path: Path to interactions CSV
        ml_features_path: Path to ML features NPZ
        output_dir: Directory to save QC reports

    Returns:
        Dict mapping dataset name to QCReport
    """
    reports = {}

    # Default paths if not provided
    processed_dir = PROCESSED_DIR

    # Phage features QC
    if phage_features_path is None:
        phage_features_path = processed_dir / "phage_features.csv"

    if Path(phage_features_path).exists():
        logger.info("Running phage features QC...")
        phage_df = pd.read_csv(phage_features_path)
        reports["phage_features"] = qc_phage_features(phage_df)
    else:
        logger.warning(f"Phage features not found: {phage_features_path}")

    # Bacteria features QC
    if bacteria_features_path is None:
        bacteria_features_path = processed_dir / "bacteria_features.csv"

    if Path(bacteria_features_path).exists():
        logger.info("Running bacteria features QC...")
        bacteria_df = pd.read_csv(bacteria_features_path)
        reports["bacteria_features"] = qc_bacteria_features(bacteria_df)
    else:
        logger.warning(f"Bacteria features not found: {bacteria_features_path}")

    # Interactions QC
    if interactions_path is None:
        interactions_path = processed_dir / "interactions_processed.csv"

    if Path(interactions_path).exists():
        logger.info("Running interactions QC...")
        interactions_df = pd.read_csv(interactions_path)
        reports["interactions"] = qc_interactions(interactions_df)
    else:
        logger.warning(f"Interactions not found: {interactions_path}")

    # ML dataset QC
    if ml_features_path is None:
        ml_features_path = processed_dir / "ml_features.npz"

    if Path(ml_features_path).exists():
        logger.info("Running ML dataset QC...")
        data = np.load(ml_features_path, allow_pickle=True)
        X = data["X"]
        y = data["y"]
        feature_names = data["feature_names"].tolist()
        reports["ml_dataset"] = qc_ml_dataset(X, y, feature_names)
    else:
        logger.warning(f"ML features not found: {ml_features_path}")

    # Save reports
    if output_dir:
        output_dir = Path(output_dir)
    else:
        output_dir = REPORTS_DIR

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, report in reports.items():
        report_path = output_dir / f"qc_{name}.json"
        report.save(report_path)
        logger.info(f"Saved QC report: {report_path}")

    # Combined summary
    combined_path = output_dir / "qc_combined.json"
    combined = {
        "generated_at": datetime.now().isoformat(),
        "overall_passed": all(r.passed for r in reports.values()),
        "reports": {name: report.to_dict() for name, report in reports.items()},
    }
    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=2)

    return reports


def print_qc_summary(reports: dict[str, QCReport]) -> None:
    """Print summary of all QC reports."""
    print("\n" + "=" * 60)
    print("PhaGenius Quality Control Summary")
    print("=" * 60)

    overall_passed = all(r.passed for r in reports.values())
    print(f"\nOverall Status: {'PASSED' if overall_passed else 'FAILED'}")

    for name, report in reports.items():
        status = "OK" if report.passed else "ISSUES"
        print(f"\n{name}: {status}")
        print(f"  Passed: {report.n_passed}/{len(report.results)}")
        if report.n_errors > 0:
            print(f"  Errors: {report.n_errors}")
        if report.n_warnings > 0:
            print(f"  Warnings: {report.n_warnings}")

    print("\n" + "=" * 60)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for QC."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Run quality control on PhaGenius data"
    )

    parser.add_argument(
        "--phage-features", type=Path,
        help="Path to phage features CSV"
    )
    parser.add_argument(
        "--bacteria-features", type=Path,
        help="Path to bacteria features CSV"
    )
    parser.add_argument(
        "--interactions", type=Path,
        help="Path to interactions CSV"
    )
    parser.add_argument(
        "--ml-features", type=Path,
        help="Path to ML features NPZ"
    )
    parser.add_argument(
        "--output-dir", "-o", type=Path,
        help="Output directory for reports"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print detailed results"
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    reports = run_comprehensive_qc(
        phage_features_path=args.phage_features,
        bacteria_features_path=args.bacteria_features,
        interactions_path=args.interactions,
        ml_features_path=args.ml_features,
        output_dir=args.output_dir,
    )

    if args.verbose:
        for report in reports.values():
            report.print_summary()
    else:
        print_qc_summary(reports)


if __name__ == "__main__":
    main()
