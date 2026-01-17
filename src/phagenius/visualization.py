"""
Training visualization utilities for PhaGenius.

This module provides functions to generate publication-quality plots
for model training, evaluation, and feature analysis.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

logger = logging.getLogger(__name__)

# Set publication-quality style
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path | str,
    title: str = "Confusion Matrix",
) -> None:
    """
    Plot confusion matrix with counts and percentages.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_path: Path to save plot
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)

    # Calculate percentages
    cm_percent = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot heatmap with counts
    sns.heatmap(
        cm,
        annot=False,
        fmt="d",
        cmap="Blues",
        cbar=True,
        ax=ax,
        square=True,
    )

    # Add custom annotations with counts and percentages
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{cm[i, j]}\n({cm_percent[i, j]:.1f}%)"
            ax.text(
                j + 0.5,
                i + 0.5,
                text,
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=12,
                fontweight="bold",
            )

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticklabels(["No Lysis", "Lysis"], fontsize=11)
    ax.set_yticklabels(["No Lysis", "Lysis"], fontsize=11, rotation=0)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved confusion matrix to {output_path}")


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Path | str,
    title: str = "ROC Curve",
    auc_score: float | None = None,
) -> None:
    """
    Plot ROC curve with AUC score.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        output_path: Path to save plot
        title: Plot title
        auc_score: AUC score to display (if None, will be calculated)
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    if auc_score is None:
        from sklearn.metrics import roc_auc_score
        auc_score = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot ROC curve
    ax.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2.5,
        label=f"ROC curve (AUC = {auc_score:.3f})",
    )

    # Plot diagonal reference line
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", alpha=0.5, label="Random")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved ROC curve to {output_path}")


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Path | str,
    title: str = "Precision-Recall Curve",
    auc_score: float | None = None,
) -> None:
    """
    Plot precision-recall curve with AUC-PR score.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        output_path: Path to save plot
        title: Plot title
        auc_score: AUC-PR score to display (if None, will be calculated)
    """
    precision, recall, _ = precision_recall_curve(y_true, y_proba)

    if auc_score is None:
        from sklearn.metrics import average_precision_score
        auc_score = average_precision_score(y_true, y_proba)

    # Baseline (random classifier)
    baseline = np.sum(y_true) / len(y_true)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot PR curve
    ax.plot(
        recall,
        precision,
        color="darkgreen",
        lw=2.5,
        label=f"PR curve (AUC = {auc_score:.3f})",
    )

    # Plot baseline
    ax.axhline(
        y=baseline,
        color="navy",
        lw=2,
        linestyle="--",
        alpha=0.5,
        label=f"Random (baseline = {baseline:.3f})",
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved precision-recall curve to {output_path}")


def plot_feature_importance(
    feature_names: list[str],
    feature_importances: np.ndarray | pd.DataFrame,
    output_path: Path | str,
    top_n: int = 20,
    title: str = "Feature Importance",
) -> None:
    """
    Plot feature importance bar chart.

    Args:
        feature_names: List of feature names
        feature_importances: Feature importance scores
        output_path: Path to save plot
        top_n: Number of top features to show
        title: Plot title
    """
    # Normalize input (accept DataFrame or numpy array)
    if isinstance(feature_importances, pd.DataFrame):
        if not {"feature", "importance"}.issubset(feature_importances.columns):
            raise ValueError("feature_importances DataFrame must include 'feature' and 'importance' columns")
        fi_df = feature_importances.sort_values("importance", ascending=False).head(top_n)
        top_features = fi_df["feature"].astype(str).tolist()
        top_importances = fi_df["importance"].astype(float).to_numpy()
    else:
        feature_importances = np.asarray(feature_importances, dtype=float)
        indices = np.argsort(feature_importances)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importances = feature_importances[indices]

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create bar plot
    colors = sns.color_palette("viridis", len(top_features))
    bars = ax.barh(range(len(top_features)), top_importances, color=colors)

    # Customize plot
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=10)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.invert_yaxis()  # Highest importance at top
    ax.grid(True, alpha=0.3, axis="x")

    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, top_importances)):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.4f}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved feature importance plot to {output_path}")


def plot_learning_curves(
    train_scores: list[float],
    val_scores: list[float],
    output_path: Path | str,
    metric_name: str = "F1 Score",
    title: str = "Learning Curves",
) -> None:
    """
    Plot learning curves showing training and validation scores.

    Args:
        train_scores: Training scores per fold
        val_scores: Validation scores per fold
        output_path: Path to save plot
        metric_name: Name of the metric being plotted
        title: Plot title
    """
    folds = list(range(1, len(train_scores) + 1))

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot training and validation scores
    ax.plot(folds, train_scores, "o-", lw=2, label="Training", color="blue", markersize=8)
    ax.plot(folds, val_scores, "o-", lw=2, label="Validation", color="orange", markersize=8)

    # Add mean lines
    train_mean = np.mean(train_scores)
    val_mean = np.mean(val_scores)
    ax.axhline(train_mean, color="blue", linestyle="--", alpha=0.5, label=f"Train Mean: {train_mean:.3f}")
    ax.axhline(val_mean, color="orange", linestyle="--", alpha=0.5, label=f"Val Mean: {val_mean:.3f}")

    ax.set_xlabel("Fold", fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(folds)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved learning curves to {output_path}")


def plot_class_distribution(
    y_train: np.ndarray,
    y_test: np.ndarray,
    output_path: Path | str,
    title: str = "Class Distribution",
) -> None:
    """
    Plot class distribution in train and test sets.

    Args:
        y_train: Training labels
        y_test: Test labels
        output_path: Path to save plot
        title: Plot title
    """
    # Count classes (ensure integer labels)
    y_train = np.asarray(y_train, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    train_counts = np.bincount(y_train)
    test_counts = np.bincount(y_test)

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Training set
    colors = ["#3498db", "#e74c3c"]
    ax1.bar(["No Lysis", "Lysis"], train_counts, color=colors, alpha=0.8)
    ax1.set_ylabel("Count", fontsize=12)
    ax1.set_title("Training Set", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3, axis="y")

    # Add percentages on bars
    total_train = sum(train_counts)
    for i, count in enumerate(train_counts):
        percentage = 100 * count / total_train
        ax1.text(i, count, f"{count}\n({percentage:.1f}%)", ha="center", va="bottom", fontsize=11)

    # Test set
    ax2.bar(["No Lysis", "Lysis"], test_counts, color=colors, alpha=0.8)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Test Set", fontsize=13, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")

    # Add percentages on bars
    total_test = sum(test_counts)
    for i, count in enumerate(test_counts):
        percentage = 100 * count / total_test
        ax2.text(i, count, f"{count}\n({percentage:.1f}%)", ha="center", va="bottom", fontsize=11)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved class distribution plot to {output_path}")


def plot_training_summary(
    results: dict[str, Any],
    output_path: Path | str,
    title: str = "Training Summary",
) -> None:
    """
    Plot comprehensive training summary with multiple metrics.

    Args:
        results: Dictionary of training results
        output_path: Path to save plot
        title: Plot title
    """
    # Extract metrics
    metrics = {
        "F1 Score": results.get("f1", 0),
        "Precision": results.get("precision", 0),
        "Recall": results.get("recall", 0),
        "AUC-ROC": results.get("auc_roc", 0),
        "AUC-PR": results.get("auc_pr", 0),
        "MCC": results.get("mcc", 0),
    }

    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Bar plot of metrics
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    colors = sns.color_palette("Set2", len(metrics))

    bars = ax1.barh(metric_names, metric_values, color=colors, alpha=0.8)
    ax1.set_xlabel("Score", fontsize=12)
    ax1.set_title("Model Performance Metrics", fontsize=13, fontweight="bold")
    ax1.set_xlim(0, 1.0)
    ax1.grid(True, alpha=0.3, axis="x")

    # Add value labels
    for bar, value in zip(bars, metric_values):
        ax1.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.3f}",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    # Radar plot of metrics
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    values = metric_values + [metric_values[0]]  # Close the plot
    angles += angles[:1]

    ax2 = plt.subplot(122, projection="polar")
    ax2.plot(angles, values, "o-", linewidth=2, color="#2ecc71")
    ax2.fill(angles, values, alpha=0.25, color="#2ecc71")
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(metric_names, fontsize=10)
    ax2.set_ylim(0, 1.0)
    ax2.set_title("Metric Radar", fontsize=13, fontweight="bold", pad=20)
    ax2.grid(True)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved training summary to {output_path}")


def generate_all_plots(
    y_train: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    feature_names: list[str],
    feature_importances: np.ndarray | None,
    results: dict[str, Any],
    output_dir: Path | str,
    model_name: str = "model",
) -> dict[str, Path]:
    """
    Generate all training visualization plots.

    Args:
        y_train: Training labels
        y_test: Test labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        feature_names: List of feature names
        feature_importances: Feature importance scores (if available)
        results: Training results dictionary
        output_dir: Output directory for plots
        model_name: Model name for file naming

    Returns:
        Dictionary mapping plot names to file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_paths = {}

    # 1. Confusion Matrix
    cm_path = output_dir / f"{model_name}_confusion_matrix.png"
    plot_confusion_matrix(y_test, y_pred, cm_path)
    plot_paths["confusion_matrix"] = cm_path

    # 2. ROC Curve
    roc_path = output_dir / f"{model_name}_roc_curve.png"
    plot_roc_curve(y_test, y_proba, roc_path, auc_score=results.get("auc_roc"))
    plot_paths["roc_curve"] = roc_path

    # 3. Precision-Recall Curve
    pr_path = output_dir / f"{model_name}_pr_curve.png"
    plot_precision_recall_curve(y_test, y_proba, pr_path, auc_score=results.get("auc_pr"))
    plot_paths["pr_curve"] = pr_path

    # 4. Feature Importance (if available)
    if feature_importances is not None and len(feature_importances) > 0:
        fi_path = output_dir / f"{model_name}_feature_importance.png"
        plot_feature_importance(feature_names, feature_importances, fi_path)
        plot_paths["feature_importance"] = fi_path

    # 5. Class Distribution
    dist_path = output_dir / f"{model_name}_class_distribution.png"
    plot_class_distribution(y_train, y_test, dist_path)
    plot_paths["class_distribution"] = dist_path

    # 6. Training Summary
    summary_path = output_dir / f"{model_name}_training_summary.png"
    plot_training_summary(results, summary_path)
    plot_paths["training_summary"] = summary_path

    logger.info(f"Generated {len(plot_paths)} visualization plots in {output_dir}")

    return plot_paths


# =============================================================================
# Cocktail Visualization Functions
# =============================================================================


def visualize_cocktail(
    predictions_df: pd.DataFrame,
    cocktail_result: Any,  # CocktailResult from cocktail_optimization
    bacteria_metadata: pd.DataFrame | None = None,
    output_dir: Path | str = "results/cocktails/visualizations",
    threshold: float = 0.5,
) -> dict[str, Path]:
    """
    Generate comprehensive cocktail visualization suite.

    Creates multiple plots to help understand cocktail composition and coverage:
    - Coverage heatmap (which phages cover which bacteria)
    - Genus-level coverage breakdown
    - Coverage depth distribution
    - Individual phage contribution analysis

    Args:
        predictions_df: DataFrame with columns [phage_id, bacteria_id, probability]
        cocktail_result: CocktailResult object from optimization
        bacteria_metadata: Optional DataFrame with bacteria_id and genus columns
        output_dir: Output directory for plots
        threshold: Probability threshold for considering coverage

    Returns:
        Dictionary mapping plot names to file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_paths = {}

    # Pivot predictions to matrix
    matrix = predictions_df.pivot(
        index="phage_id",
        columns="bacteria_id",
        values="probability"
    ).fillna(0)

    phage_ids = list(matrix.index)
    bacteria_ids = list(matrix.columns)

    # Get selected phage indices
    selected_indices = cocktail_result.phage_indices
    selected_phages = [phage_ids[i] for i in selected_indices]

    # 1. Coverage Heatmap
    heatmap_path = output_dir / f"cocktail_coverage_heatmap.png"
    _plot_coverage_heatmap(
        matrix.values,
        selected_indices,
        phage_ids,
        bacteria_ids,
        heatmap_path,
        threshold=threshold,
    )
    plot_paths["coverage_heatmap"] = heatmap_path

    # 2. Genus Coverage Breakdown (if metadata available)
    if bacteria_metadata is not None and "genus" in bacteria_metadata.columns:
        genus_path = output_dir / f"cocktail_genus_coverage.png"
        _plot_genus_coverage(
            matrix.values,
            selected_indices,
            bacteria_ids,
            bacteria_metadata,
            genus_path,
            threshold=threshold,
        )
        plot_paths["genus_coverage"] = genus_path

    # 3. Coverage Depth Distribution
    depth_path = output_dir / f"cocktail_coverage_depth.png"
    _plot_coverage_depth(
        matrix.values,
        selected_indices,
        depth_path,
        threshold=threshold,
    )
    plot_paths["coverage_depth"] = depth_path

    # 4. Phage Contribution Analysis
    contrib_path = output_dir / f"cocktail_phage_contribution.png"
    _plot_phage_contribution(
        matrix.values,
        selected_indices,
        selected_phages,
        contrib_path,
        threshold=threshold,
    )
    plot_paths["phage_contribution"] = contrib_path

    logger.info(f"Generated {len(plot_paths)} cocktail visualization plots in {output_dir}")

    return plot_paths


def _plot_coverage_heatmap(
    matrix: np.ndarray,
    selected_indices: list[int],
    phage_ids: list[str],
    bacteria_ids: list[str],
    output_path: Path,
    threshold: float = 0.5,
) -> None:
    """
    Plot coverage heatmap showing which phages cover which bacteria.

    Shows the full interaction matrix with selected phages highlighted.
    """
    # Limit display size for readability
    max_display_bacteria = 100
    if len(bacteria_ids) > max_display_bacteria:
        logger.info(f"Limiting heatmap to {max_display_bacteria} bacteria for readability")
        bacteria_subset = np.random.choice(len(bacteria_ids), max_display_bacteria, replace=False)
        bacteria_subset = sorted(bacteria_subset)
        matrix_display = matrix[:, bacteria_subset]
        bacteria_ids_display = [bacteria_ids[i] for i in bacteria_subset]
    else:
        matrix_display = matrix
        bacteria_ids_display = bacteria_ids

    # Create binary coverage matrix for selected phages
    selected_matrix = matrix_display[selected_indices] >= threshold

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [len(selected_indices), 1]})

    # Top: Selected phages coverage
    sns.heatmap(
        selected_matrix,
        cmap="RdYlGn",
        cbar=True,
        ax=ax1,
        yticklabels=[phage_ids[i][:20] for i in selected_indices],
        xticklabels=False,
        cbar_kws={"label": "Coverage (≥ threshold)"},
    )
    ax1.set_xlabel("")
    ax1.set_ylabel("Selected Phages", fontsize=12)
    ax1.set_title(f"Cocktail Coverage Heatmap (n={len(selected_indices)} phages, threshold={threshold})",
                  fontsize=14, fontweight="bold", pad=20)

    # Bottom: Overall coverage indicator
    overall_coverage = np.any(selected_matrix, axis=0).astype(int).reshape(1, -1)
    sns.heatmap(
        overall_coverage,
        cmap="RdYlGn",
        cbar=False,
        ax=ax2,
        yticklabels=["Any Phage"],
        xticklabels=False,
    )
    ax2.set_xlabel(f"Bacteria (n={len(bacteria_ids_display)} shown)", fontsize=12)
    ax2.set_ylabel("", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved coverage heatmap to {output_path}")


def _plot_genus_coverage(
    matrix: np.ndarray,
    selected_indices: list[int],
    bacteria_ids: list[str],
    bacteria_metadata: pd.DataFrame,
    output_path: Path,
    threshold: float = 0.5,
) -> None:
    """
    Plot coverage breakdown by bacterial genus.

    Shows coverage percentage for each genus to identify biases.
    """
    # Create binary coverage matrix
    selected_matrix = matrix[selected_indices] >= threshold
    overall_coverage = np.any(selected_matrix, axis=0)

    # Map bacteria to genera
    bacteria_to_genus = dict(zip(bacteria_metadata["bacteria_id"], bacteria_metadata["genus"]))
    genera = [bacteria_to_genus.get(b, "Unknown") for b in bacteria_ids]

    # Calculate coverage by genus
    genus_stats = {}
    for genus in set(genera):
        genus_mask = np.array([g == genus for g in genera])
        genus_total = np.sum(genus_mask)
        genus_covered = np.sum(overall_coverage & genus_mask)
        genus_stats[genus] = {
            "total": genus_total,
            "covered": genus_covered,
            "coverage": genus_covered / genus_total if genus_total > 0 else 0,
        }

    # Sort by coverage
    sorted_genera = sorted(genus_stats.keys(), key=lambda g: genus_stats[g]["coverage"], reverse=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Create bar plot
    coverage_pcts = [genus_stats[g]["coverage"] * 100 for g in sorted_genera]
    colors = ["#2ecc71" if c >= 80 else "#f39c12" if c >= 50 else "#e74c3c" for c in coverage_pcts]

    bars = ax.barh(sorted_genera, coverage_pcts, color=colors, alpha=0.8)

    # Add count labels
    for i, genus in enumerate(sorted_genera):
        stats = genus_stats[genus]
        label = f"{stats['covered']}/{stats['total']}"
        ax.text(
            coverage_pcts[i] + 2,
            i,
            label,
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("Coverage (%)", fontsize=12)
    ax.set_ylabel("Bacterial Genus", fontsize=12)
    ax.set_title("Cocktail Coverage by Bacterial Genus", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 110)
    ax.grid(True, alpha=0.3, axis="x")

    # Add threshold lines
    ax.axvline(80, color="green", linestyle="--", alpha=0.5, label="Good (≥80%)")
    ax.axvline(50, color="orange", linestyle="--", alpha=0.5, label="Fair (≥50%)")
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved genus coverage plot to {output_path}")


def _plot_coverage_depth(
    matrix: np.ndarray,
    selected_indices: list[int],
    output_path: Path,
    threshold: float = 0.5,
) -> None:
    """
    Plot coverage depth distribution.

    Shows how many phages cover each bacterium (redundancy).
    """
    # Calculate depth for each bacterium
    selected_matrix = matrix[selected_indices] >= threshold
    depth_per_bacterium = np.sum(selected_matrix, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Histogram of depth
    depth_counts = np.bincount(depth_per_bacterium, minlength=len(selected_indices) + 1)
    depths = np.arange(len(depth_counts))

    colors = ["#e74c3c" if d == 0 else "#f39c12" if d == 1 else "#2ecc71" for d in depths]
    bars = ax1.bar(depths, depth_counts, color=colors, alpha=0.8, edgecolor="black")

    ax1.set_xlabel("Coverage Depth (# phages)", fontsize=12)
    ax1.set_ylabel("# Bacteria", fontsize=12)
    ax1.set_title("Coverage Depth Distribution", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3, axis="y")

    # Add percentage labels
    total_bacteria = len(depth_per_bacterium)
    for depth, count, bar in zip(depths, depth_counts, bars):
        if count > 0:
            pct = 100 * count / total_bacteria
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    # Right: Coverage breakdown
    n_uncovered = np.sum(depth_per_bacterium == 0)
    n_single = np.sum(depth_per_bacterium == 1)
    n_redundant = np.sum(depth_per_bacterium >= 2)

    breakdown = {
        "Uncovered": n_uncovered,
        "Single Coverage": n_single,
        "Redundant (≥2)": n_redundant,
    }

    colors_pie = ["#e74c3c", "#f39c12", "#2ecc71"]
    wedges, texts, autotexts = ax2.pie(
        breakdown.values(),
        labels=breakdown.keys(),
        autopct="%1.1f%%",
        colors=colors_pie,
        startangle=90,
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    ax2.set_title("Coverage Breakdown", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved coverage depth plot to {output_path}")


def _plot_phage_contribution(
    matrix: np.ndarray,
    selected_indices: list[int],
    selected_phages: list[str],
    output_path: Path,
    threshold: float = 0.5,
) -> None:
    """
    Plot individual phage contribution to cocktail.

    Shows total and unique coverage contribution for each phage.
    """
    selected_matrix = matrix[selected_indices] >= threshold

    # Calculate contribution metrics
    contributions = []
    for i, phage_idx in enumerate(selected_indices):
        # Total coverage by this phage
        total_coverage = np.sum(selected_matrix[i])

        # Unique coverage (bacteria covered only by this phage)
        other_phages = np.arange(len(selected_indices)) != i
        unique_coverage = np.sum(selected_matrix[i] & ~np.any(selected_matrix[other_phages], axis=0))

        contributions.append({
            "phage": selected_phages[i][:25],  # Truncate long IDs
            "total": total_coverage,
            "unique": unique_coverage,
            "shared": total_coverage - unique_coverage,
        })

    contributions_df = pd.DataFrame(contributions)
    contributions_df = contributions_df.sort_values("total", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, len(contributions) * 0.5)))

    # Stacked horizontal bar chart
    y_pos = np.arange(len(contributions_df))

    p1 = ax.barh(y_pos, contributions_df["unique"], color="#2ecc71", alpha=0.8, label="Unique Coverage")
    p2 = ax.barh(
        y_pos,
        contributions_df["shared"],
        left=contributions_df["unique"],
        color="#3498db",
        alpha=0.8,
        label="Shared Coverage",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(contributions_df["phage"], fontsize=10)
    ax.set_xlabel("# Bacteria Covered", fontsize=12)
    ax.set_ylabel("Phage", fontsize=12)
    ax.set_title("Individual Phage Contribution to Cocktail", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3, axis="x")

    # Add total labels
    for i, (idx, row) in enumerate(contributions_df.iterrows()):
        ax.text(
            row["total"] + 1,
            i,
            f"{row['total']}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved phage contribution plot to {output_path}")


def compare_optimization_methods(
    comparison_df: pd.DataFrame,
    output_path: Path | str,
    title: str = "Cocktail Optimization Method Comparison",
) -> None:
    """
    Compare different optimization methods (greedy, ILP, genetic).

    Args:
        comparison_df: DataFrame from CocktailOptimizer.compare_methods()
        output_path: Path to save plot
        title: Plot title
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    methods = comparison_df["Method"].tolist()
    colors = ["#3498db", "#e74c3c", "#2ecc71"][:len(methods)]

    # 1. Coverage comparison
    ax1 = axes[0, 0]
    bars = ax1.bar(methods, comparison_df["Coverage"], color=colors, alpha=0.8)
    ax1.set_ylabel("Coverage (%)", fontsize=11)
    ax1.set_title("Coverage", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 1.0)
    ax1.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, comparison_df["Coverage"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val*100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # 2. Number of phages
    ax2 = axes[0, 1]
    bars = ax2.bar(methods, comparison_df["N Phages"], color=colors, alpha=0.8)
    ax2.set_ylabel("# Phages", fontsize=11)
    ax2.set_title("Cocktail Size", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, comparison_df["N Phages"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(val)}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # 3. Mean depth (redundancy)
    ax3 = axes[1, 0]
    bars = ax3.bar(methods, comparison_df["Mean Depth"], color=colors, alpha=0.8)
    ax3.set_ylabel("Mean Depth", fontsize=11)
    ax3.set_title("Coverage Redundancy", fontsize=12, fontweight="bold")
    ax3.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, comparison_df["Mean Depth"]):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # 4. Optimization time
    ax4 = axes[1, 1]
    bars = ax4.bar(methods, comparison_df["Time (s)"], color=colors, alpha=0.8)
    ax4.set_ylabel("Time (seconds)", fontsize=11)
    ax4.set_title("Optimization Time", fontsize=12, fontweight="bold")
    ax4.set_yscale("log")
    ax4.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, comparison_df["Time (s)"]):
        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.2,
            f"{val:.3f}s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved method comparison plot to {output_path}")
