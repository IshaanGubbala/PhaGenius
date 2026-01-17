#!/usr/bin/env python3
"""
Test script for training visualization module.

This script generates sample data and creates all visualization plots
to verify the visualization module works correctly.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from phagenius.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_feature_importance,
    plot_class_distribution,
    plot_training_summary,
    generate_all_plots,
)


def generate_sample_data(n_samples=1000, n_features=50, imbalance_ratio=15):
    """Generate sample binary classification data with imbalance."""
    np.random.seed(42)

    # Calculate class sizes
    n_positive = int(n_samples / (imbalance_ratio + 1))
    n_negative = n_samples - n_positive

    # Generate features
    X_pos = np.random.randn(n_positive, n_features) + 0.5
    X_neg = np.random.randn(n_negative, n_features) - 0.5
    X = np.vstack([X_pos, X_neg])

    # Generate labels
    y = np.hstack([np.ones(n_positive), np.zeros(n_negative)]).astype(int)

    # Shuffle
    idx = np.random.permutation(n_samples)
    X = X[idx]
    y = y[idx]

    return X, y


def main():
    print("=" * 80)
    print("Testing PhaGenius Visualization Module")
    print("=" * 80)

    # Create output directory
    output_dir = Path("test_plots")
    output_dir.mkdir(exist_ok=True)

    print(f"\n1. Generating sample data...")
    X, y = generate_sample_data(n_samples=1000, n_features=50, imbalance_ratio=15)

    # Split into train/test
    split_idx = int(0.8 * len(y))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"   Train: {len(y_train)} samples ({np.sum(y_train)} positive)")
    print(f"   Test: {len(y_test)} samples ({np.sum(y_test)} positive)")

    # Generate mock predictions
    print(f"\n2. Generating mock predictions...")
    # Simple logistic regression-like predictions
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(random_state=42, class_weight='balanced')
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    y_proba = clf.predict_proba(X_test_scaled)[:, 1]

    print(f"   Predictions generated: {len(y_pred)}")

    # Feature names
    feature_names = [f"feature_{i:02d}" for i in range(X.shape[1])]

    # Feature importances (mock)
    feature_importances = np.abs(clf.coef_[0])

    # Results dictionary
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, matthews_corrcoef
    from sklearn.metrics import average_precision_score

    results = {
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "auc_roc": roc_auc_score(y_test, y_proba),
        "auc_pr": average_precision_score(y_test, y_proba),
        "mcc": matthews_corrcoef(y_test, y_pred),
    }

    print(f"\n3. Performance metrics:")
    for metric, value in results.items():
        print(f"   {metric}: {value:.3f}")

    # Generate all plots
    print(f"\n4. Generating visualizations...")
    plot_paths = generate_all_plots(
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        feature_names=feature_names,
        feature_importances=feature_importances,
        results=results,
        output_dir=output_dir,
        model_name="test_model",
    )

    print(f"\n5. Generated plots:")
    for plot_name, plot_path in plot_paths.items():
        print(f"   ✓ {plot_name}: {plot_path}")

    print(f"\n{'='*80}")
    print(f"✓ Visualization test complete!")
    print(f"  Check plots in: {output_dir.absolute()}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
