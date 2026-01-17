from __future__ import annotations

import numpy as np


def compare_cocktails(my_cocktail, published_cocktail, interaction_matrix, strain_metadata):
    """Compare designed cocktail to published cocktail."""
    interaction_matrix = np.asarray(interaction_matrix)
    kills = interaction_matrix >= 0.5

    results = {}

    for name, cocktail in [("PhaGenius", my_cocktail), ("Published", published_cocktail)]:
        covered = np.any(kills[cocktail], axis=0)

        results[name] = {
            "coverage": float(np.mean(covered)),
            "n_strains_covered": int(np.sum(covered)),
            "redundancy": float(np.mean(np.sum(kills[cocktail], axis=0)[covered]))
            if np.any(covered)
            else 0.0,
            "cocktail_size": len(cocktail),
        }

        if "region" in strain_metadata.columns:
            for region in strain_metadata["region"].unique():
                region_mask = strain_metadata["region"] == region
                region_coverage = float(np.mean(covered[region_mask]))
                results[name][f"coverage_{region}"] = region_coverage

    results["improvement"] = {
        "coverage_gain": results["PhaGenius"]["coverage"]
        - results["Published"]["coverage"],
        "relative_gain": (
            results["PhaGenius"]["coverage"] / results["Published"]["coverage"] - 1
        )
        * 100
        if results["Published"]["coverage"]
        else 0.0,
    }

    return results
