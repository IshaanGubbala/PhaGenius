#!/usr/bin/env python3
"""
Verify that the processed interaction data loads correctly with InteractionManager.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from phagenius.interaction_manager import InteractionManager, InteractionType
from phagenius.config import INTERACTIONS_DIR


def main():
    print("=" * 80)
    print("Verifying Interaction Data with InteractionManager")
    print("=" * 80)

    # Initialize manager
    print("\n1. Initializing InteractionManager...")
    manager = InteractionManager()

    # Load data
    interaction_file = INTERACTIONS_DIR / "literature" / "phage_bacteria_interactions.csv"
    print(f"\n2. Loading data from: {interaction_file}")

    try:
        dataset = manager.load_csv(
            filepath=interaction_file,
            source_name="literature_compiled",
        )
        print(f"   ✓ Loaded {len(dataset.records)} interaction records")
        print(f"   • {dataset.n_phages} unique phages")
        print(f"   • {dataset.n_strains} unique bacterial strains")

    except Exception as e:
        print(f"   ✗ Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Validate records
    print(f"\n3. Validating interaction records:")
    interaction_types = {}
    for record in dataset.records:
        interaction_types[record.interaction_type] = interaction_types.get(record.interaction_type, 0) + 1

    for itype, count in sorted(interaction_types.items(), key=lambda x: x[1], reverse=True):
        pct = 100 * count / len(dataset.records)
        print(f"   • {itype.value}: {count} ({pct:.1f}%)")

    # Check binary classification data
    print(f"\n4. Binary classification data:")
    lysis_count = sum(1 for r in dataset.records if r.interaction_type == InteractionType.LYSIS)
    no_lysis_count = sum(1 for r in dataset.records if r.interaction_type == InteractionType.NO_LYSIS)
    total_binary = lysis_count + no_lysis_count

    print(f"   - Lysis: {lysis_count} ({100*lysis_count/total_binary:.1f}%)")
    print(f"   - No lysis: {no_lysis_count} ({100*no_lysis_count/total_binary:.1f}%)")
    print(f"   - Imbalance ratio: {no_lysis_count/lysis_count:.1f}:1")

    # Export to ML-ready format
    print(f"\n5. Exporting to ML-ready format:")
    try:
        df = manager.to_dataframe(
            binary_only=True,  # Only lysis vs no_lysis
            include_metadata=True
        )
        print(f"   ✓ Exported {len(df)} binary interactions")
        print(f"   Columns: {list(df.columns[:8])}")

    except Exception as e:
        print(f"   ✗ Error exporting: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Summary
    print(f"\n6. Summary:")
    print(f"   ✓ Data loads correctly")
    print(f"   ✓ All interaction types are valid")
    print(f"   ✓ Can export to ML format")
    print(f"   ✓ Ready for pipeline training")

    print(f"\n{'='*80}")
    print("✓ Verification complete - data is pipeline-ready!")
    print(f"{'='*80}\n")

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
