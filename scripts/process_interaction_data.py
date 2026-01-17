#!/usr/bin/env python3
"""
Process and standardize the phagenius_interactions_compiled_v4.csv file.

This script:
1. Loads the raw interaction data
2. Standardizes column names (interaction_result → interaction)
3. Extracts source metadata (DOI, year) from source_paper
4. Validates data quality
5. Saves to the proper location for the pipeline
"""

import re
from pathlib import Path
import pandas as pd
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from phagenius.config import RAW_DIR, INTERACTIONS_DIR


def extract_year_from_paper(source_paper: str) -> int | None:
    """Extract publication year from source_paper citation."""
    # Pattern: AuthorYEAR_Journal_...
    match = re.search(r'(\d{4})', source_paper)
    if match:
        year = int(match.group(1))
        if 1900 <= year <= 2030:  # Sanity check
            return year
    return None


def extract_doi_from_url(source_url: str) -> str:
    """Extract DOI from source URL if present."""
    if pd.isna(source_url):
        return ""

    # Check if URL contains doi.org
    if "doi.org/" in source_url:
        doi = source_url.split("doi.org/")[-1]
        return doi.strip()

    # Check for PMC articles (convert to DOI if possible)
    # For now, just return the PMC ID
    if "pmc.ncbi.nlm.nih.gov" in source_url:
        pmc_match = re.search(r'PMC\d+', source_url)
        if pmc_match:
            return f"PMC:{pmc_match.group(0)}"

    return ""


def assign_confidence(row: pd.Series) -> str:
    """Assign confidence level based on available data."""
    # High confidence: has accession, EOP value, clear result
    if (row['phage_accession'] and
        not pd.isna(row['eop_value']) and
        row['interaction'] in ['positive', 'negative']):
        return "high"

    # Medium confidence: clear result with source
    if row['interaction'] in ['positive', 'negative'] and row['source_paper']:
        return "medium"

    # Low confidence: weak/ambiguous results
    if row['interaction'] == 'weak':
        return "low"

    return "medium"


def main():
    print("=" * 80)
    print("Processing Interaction Data for PhaGenius")
    print("=" * 80)

    # Paths
    input_file = Path("phagenius_interactions_compiled_v4.csv")
    output_dir = INTERACTIONS_DIR / "literature"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "phage_bacteria_interactions.csv"

    # Load data
    print(f"\n1. Loading data from: {input_file}")
    df = pd.read_csv(input_file)
    print(f"   Loaded {len(df)} interactions")

    # Display initial statistics
    print(f"\n2. Initial data statistics:")
    print(f"   - Unique phages: {df['phage_id'].nunique()}")
    print(f"   - Unique bacteria: {df['bacteria_id'].nunique()}")
    print(f"   - Interaction results:")
    for result, count in df['interaction_result'].value_counts().items():
        pct = 100 * count / len(df)
        print(f"     • {result}: {count} ({pct:.1f}%)")

    # Rename interaction_result → interaction
    print(f"\n3. Standardizing column names")
    df = df.rename(columns={'interaction_result': 'interaction'})

    # Extract metadata from citations
    print(f"\n4. Extracting metadata from citations")
    df['source_year'] = df['source_paper'].apply(extract_year_from_paper)
    df['source_doi'] = df['source_url'].apply(extract_doi_from_url)

    # Assign confidence levels
    print(f"\n5. Assigning confidence levels")
    df['confidence'] = df.apply(assign_confidence, axis=1)
    confidence_dist = df['confidence'].value_counts()
    for conf, count in confidence_dist.items():
        pct = 100 * count / len(df)
        print(f"   • {conf}: {count} ({pct:.1f}%)")

    # Add source column (all are literature for this dataset)
    df['source'] = 'literature'

    # Reorder columns to match InteractionManager expectations
    column_order = [
        'phage_id',
        'bacteria_id',
        'interaction',
        'phage_accession',
        'bacteria_accession',
        'bacteria_species',
        'bacteria_origin',
        'phage_family',
        'phage_genus',
        'eop_value',
        'plaque_morphology',
        'source',
        'source_paper',
        'source_doi',
        'source_year',
        'source_url',
        'confidence',
        'extraction_notes',
    ]

    # Reorder (only include columns that exist)
    existing_cols = [col for col in column_order if col in df.columns]
    df = df[existing_cols]

    # Data quality checks
    print(f"\n6. Data quality checks:")
    print(f"   ✓ No duplicate (phage_id, bacteria_id, source_paper) combinations: ", end="")
    duplicates = df.duplicated(subset=['phage_id', 'bacteria_id', 'source_paper']).sum()
    print(f"{duplicates} found")

    print(f"   ✓ All interactions have valid values: ", end="")
    valid_interactions = df['interaction'].isin(['positive', 'negative', 'weak']).all()
    print("Yes" if valid_interactions else "No")

    print(f"   ✓ Missing critical data:")
    for col in ['phage_id', 'bacteria_id', 'interaction']:
        missing = df[col].isna().sum()
        print(f"     • {col}: {missing} missing")

    # Save processed data
    print(f"\n7. Saving processed data to: {output_file}")
    df.to_csv(output_file, index=False)
    print(f"   ✓ Saved {len(df)} interactions")

    # Summary statistics
    print(f"\n8. Final dataset summary:")
    print(f"   - Total interactions: {len(df)}")
    print(f"   - Unique phages: {df['phage_id'].nunique()}")
    print(f"   - Unique bacteria: {df['bacteria_id'].nunique()}")
    print(f"   - Date range: {df['source_year'].min()}-{df['source_year'].max()}")
    print(f"   - Number of sources: {df['source_paper'].nunique()}")

    # Top bacteria species
    print(f"\n9. Top 5 bacterial species:")
    for species, count in df['bacteria_species'].value_counts().head(5).items():
        pct = 100 * count / len(df)
        print(f"   • {species}: {count} ({pct:.1f}%)")

    # Class balance analysis
    print(f"\n10. Class balance for binary classification:")
    print(f"    (Note: 'weak' interactions kept separate)")
    lysis_count = (df['interaction'] == 'positive').sum()
    no_lysis_count = (df['interaction'] == 'negative').sum()
    weak_count = (df['interaction'] == 'weak').sum()
    total_binary = lysis_count + no_lysis_count

    if total_binary > 0:
        print(f"    - Lysis (positive): {lysis_count} ({100*lysis_count/total_binary:.1f}%)")
        print(f"    - No lysis (negative): {no_lysis_count} ({100*no_lysis_count/total_binary:.1f}%)")
        print(f"    - Weak (separate): {weak_count}")
        print(f"    - Imbalance ratio: {no_lysis_count/lysis_count:.1f}:1 (negative:positive)")

    print(f"\n{'='*80}")
    print("✓ Processing complete!")
    print(f"{'='*80}\n")

    return df


if __name__ == "__main__":
    df = main()
