# Data Sources (Section 3)

This document implements Section 3 of the blueprint: exact sources, file names, and download commands. It also includes templates for the interaction extraction work.

## 3.1 Phage Genomic Data (INPHARED)

Source
- URL: https://millardlab.org/inphared/
- Format: GenBank + metadata

Target files (as of 1Jul2024)
- `1Jul2024_data.tsv`
- `1Jul2024_phages_downloaded_from_genbank.gb`
- `1Jul2024_vConTACT2_proteins.faa`

Download script
- `scripts/download_inphared.sh`

Expected extraction fields
- Accession
- Host (genus/species)
- Genome length
- GC content
- Taxonomy (family/genus)
- Annotated genes

## 3.2 Bacterial Genomic Data (NCBI Pathogen Detection)

Source
- URL: https://www.ncbi.nlm.nih.gov/pathogens/
- Access via NCBI Datasets CLI

Target species
- Klebsiella pneumoniae
- Acinetobacter baumannii
- Pseudomonas aeruginosa
- Escherichia coli

Download script
- `scripts/download_ncbi_datasets.sh`

Expected extraction fields
- Accession
- Isolation source
- Geographic location
- Collection date
- AMR genes
- MLST

## 3.3 Phage-Bacteria Interaction Data (Literature)

Target papers (Tier 1)
- Philipson et al. 2018 (K. pneumoniae)
- Gordillo Altamirano et al. 2021 (A. baumannii)
- Schooley et al. 2017 (A. baumannii)
- Townsend et al. 2021 (K. pneumoniae)
- Hua et al. 2022 (P. aeruginosa)
- Manohar et al. 2019 (E. coli)
- Lood et al. 2020 (K. pneumoniae)

Target papers (Tier 2)
- Hesse et al. 2020 (K. pneumoniae)
- Cano et al. 2021 (P. aeruginosa)
- LaVergne et al. 2018 (P. aeruginosa)
- Oechslin et al. 2017 (P. aeruginosa)
- Ujmajuridze et al. 2018 (Multiple)

Extraction template
- `templates/interaction_template.csv`
- `templates/interaction_template_example.csv`

Required columns
- `phage_id`
- `phage_accession`
- `bacteria_id`
- `bacteria_accession`
- `interaction` (1 = lysis, 0 = no lysis)
- `source_paper`

Extraction checklist
- Record the exact figure/table ID (e.g., Table S2) in `source_paper` or add a `source_table` column.
- Normalize phage IDs and strain IDs to a single convention per paper.
- Resolve ambiguous strain names against accession lists before saving.
- Convert partial/ambiguous results to 0.5 only if `keep_partial=True` during processing.
- Ensure each row is a single phage-strain pair with one interaction label.

QC rules (manual + automated)
- No missing values in required columns.
- `interaction` must be one of `0, 1` (or `0.5` if partials are kept).
- Accessions should match local genome filenames when available.
- No duplicate rows for the same phage-strain-source tuple.
- Keep a separate log of any excluded/ambiguous entries.

## 3.4 Supplementary Databases

- PhageScope: https://phagescope.deepomics.org/
- CARD (AMR genes): https://card.mcmaster.ca/
- ISFinder (mobile elements): https://isfinder.biotoul.fr/

## 3.5 Expected Dataset Summary

Target counts (initial)
- Phage genomes: 500-1000
- Bacterial genomes: 1000-2000
- Interaction pairs: 15000-25000

Geographic split target
- South Asia: 30%
- Sub-Saharan Africa: 20%
- Latin America: 15%
- Southeast Asia: 15%
- Other/Western: 20%
