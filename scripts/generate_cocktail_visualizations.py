#!/usr/bin/env python3
"""
Generate cocktail visualizations from predictions and optimization results.

Usage:
    python scripts/generate_cocktail_visualizations.py \
        --predictions results/predictions/predictions_v3.csv \
        --threshold 0.5 \
        --output results/cocktails/visualizations
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from phagenius.visualization import visualize_cocktail, compare_optimization_methods
from phagenius.cocktail_optimization import CocktailOptimizer, CocktailConfig, CocktailResult


def main():
    parser = argparse.ArgumentParser(
        description="Generate cocktail visualizations from predictions"
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default="results/predictions/predictions_v3.csv",
        help="Path to predictions CSV file",
    )
    parser.add_argument(
        "--bacteria-metadata",
        type=Path,
        default="data/processed/bacteria_features.csv",
        help="Path to bacteria metadata CSV file (for genus information)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for coverage (default: 0.5)",
    )
    parser.add_argument(
        "--max-phages",
        type=int,
        default=5,
        help="Maximum number of phages in cocktail (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default="results/cocktails/visualizations",
        help="Output directory for visualizations",
    )
    parser.add_argument(
        "--method",
        choices=["greedy", "ilp", "genetic", "compare"],
        default="genetic",
        help="Optimization method to use (default: genetic)",
    )

    args = parser.parse_args()

    # Load predictions
    print(f"Loading predictions from {args.predictions}...")
    predictions = pd.read_csv(args.predictions)

    if "probability" not in predictions.columns:
        print("Error: predictions must have 'probability' column")
        return 1

    print(f"  Loaded {len(predictions)} predictions")
    print(f"  Unique phages: {predictions['phage_id'].nunique()}")
    print(f"  Unique bacteria: {predictions['bacteria_id'].nunique()}")

    # Load bacteria metadata for genus information
    bacteria_metadata = None
    if args.bacteria_metadata.exists():
        print(f"\nLoading bacteria metadata from {args.bacteria_metadata}...")
        bacteria_metadata = pd.read_csv(args.bacteria_metadata)

        # Extract genus from species if not present
        if "genus" not in bacteria_metadata.columns and "species" in bacteria_metadata.columns:
            bacteria_metadata["genus"] = bacteria_metadata["species"].str.extract(
                r'^([A-Z][a-z]+)', expand=False
            )

        # Ensure bacteria_id column exists
        if "bacteria_id" not in bacteria_metadata.columns:
            if "id" in bacteria_metadata.columns:
                bacteria_metadata["bacteria_id"] = bacteria_metadata["id"]
            elif "accession" in bacteria_metadata.columns:
                bacteria_metadata["bacteria_id"] = bacteria_metadata["accession"]

        print(f"  Loaded metadata for {len(bacteria_metadata)} bacteria")
    else:
        print(f"\nWarning: bacteria metadata not found at {args.bacteria_metadata}")
        print("  Genus-level visualizations will be skipped")

    # Pivot to matrix
    print("\nCreating interaction matrix...")
    matrix = predictions.pivot(
        index="phage_id",
        columns="bacteria_id",
        values="probability",
    ).fillna(0)

    phage_ids = list(matrix.index)
    bacteria_ids = list(matrix.columns)

    print(f"  Matrix shape: {len(phage_ids)} phages × {len(bacteria_ids)} bacteria")

    # Run cocktail optimization
    print(f"\nRunning cocktail optimization ({args.method})...")
    config = CocktailConfig(
        method=args.method if args.method != "compare" else "genetic",
        max_phages=args.max_phages,
        probability_threshold=args.threshold,
        random_state=42,
    )
    optimizer = CocktailOptimizer(config)

    if args.method == "compare":
        # Compare all methods
        print("  Comparing all optimization methods...")
        comparison = optimizer.compare_methods(
            matrix.values,
            phage_ids=phage_ids,
            bacteria_ids=bacteria_ids,
        )

        print("\n" + "=" * 80)
        print("Method Comparison:")
        print("=" * 80)
        print(comparison.to_string(index=False))
        print("=" * 80)

        # Generate comparison visualization
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_plot = output_dir / "method_comparison.png"

        print(f"\nGenerating method comparison plot...")
        compare_optimization_methods(comparison, comparison_plot)
        print(f"  Saved to {comparison_plot}")

        # Use best method (genetic) for detailed visualizations
        result = optimizer.optimize(
            matrix.values,
            phage_ids=phage_ids,
            bacteria_ids=bacteria_ids,
        )
    else:
        # Single method
        result = optimizer.optimize(
            matrix.values,
            phage_ids=phage_ids,
            bacteria_ids=bacteria_ids,
        )

        print("\n" + result.summary())

    # Generate visualizations
    print(f"\nGenerating cocktail visualizations...")
    print(f"  Selected {len(result.phage_indices)} phages")
    print(f"  Coverage: {result.coverage:.1%} ({result.n_bacteria_covered}/{result.n_bacteria_total} bacteria)")

    plot_paths = visualize_cocktail(
        predictions,
        result,
        bacteria_metadata=bacteria_metadata,
        output_dir=args.output,
        threshold=args.threshold,
    )

    print("\nGenerated visualizations:")
    for name, path in plot_paths.items():
        print(f"  {name}: {path}")

    print(f"\n✓ All visualizations saved to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
