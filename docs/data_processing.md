# Data Processing Pipeline (Section 4)

This document implements Section 4 of the blueprint: the end-to-end pipeline from raw genomes and interaction tables to an ML-ready dataset.

## 4.1 Pipeline Overview

RAW DATA -> CLEANING -> ANNOTATION -> FEATURE EXTRACTION -> ML-READY DATASET

Inputs
- Phage genomes (INPHARED)
- Bacterial genomes (NCBI Pathogen Detection)
- Interaction tables (literature extraction)

Outputs
- `data/processed/phage_features.csv`
- `data/processed/bacteria_features.csv`
- `data/processed/interactions_clean.csv`
- `data/processed/feature_matrix.npz`

## 4.2 Phage Genome Processing

Annotation
- Use Pharokka on phage FASTA files.
- Script: `scripts/annotate_phages_pharokka.sh`

Feature extraction
- Script: `scripts/extract_phage_features.py`
- Inputs: GenBank file(s)
- Output: `data/processed/phage_features.csv`

## 4.3 Bacterial Genome Processing

Annotation
- Use Prokka on bacterial FASTA files.
- Script: `scripts/annotate_bacteria_prokka.sh`

Defense systems
- CRISPRCasFinder for CRISPR arrays
- PADLOC for additional defense systems

Feature extraction
- Script: `scripts/extract_bacteria_features.py`
- Inputs: GenBank file(s)
- Output: `data/processed/bacteria_features.csv`

## 4.4 Interaction Data Processing

Cleaning and validation
- Script: `scripts/process_interactions.py`
- Normalizes interaction labels and filters incomplete entries.
- Optional validation via `scripts/interaction_cli.py`.

## 4.5 Feature Engineering and Dataset Assembly

Build the feature matrix
- Script: `scripts/build_feature_matrix.py`
- Merges interactions with phage and bacterial features, encodes categorical variables,
  scales numeric features, and writes a compressed `npz`.

## 4.6 Typical Run Order

1. Download genomes (Section 3)
2. Annotate genomes
3. Extract features
4. Clean interactions
5. Build feature matrix

Example
```bash
./scripts/annotate_phages_pharokka.sh data/raw/phages/phage_genomes.fasta outputs/pharokka
./scripts/extract_phage_features.py --genbank outputs/pharokka/pharokka.gbk --out data/processed/phage_features.csv

./scripts/annotate_bacteria_prokka.sh data/raw/bacteria/kp.fasta outputs/prokka
./scripts/extract_bacteria_features.py --genbank outputs/prokka/kp.gbk --out data/processed/bacteria_features.csv

./scripts/process_interactions.py --input data/raw/interactions/host_range.csv --out data/processed/interactions_clean.csv

./scripts/build_feature_matrix.py \
  --phage data/processed/phage_features.csv \
  --bacteria data/processed/bacteria_features.csv \
  --interactions data/processed/interactions_clean.csv \
  --out data/processed/feature_matrix.npz
```
