# PhaGenius

Computational design of optimized bacteriophage cocktails for multidrug-resistant infections in low- and middle-income countries.

This repo is a starter scaffold based on the PhaGenius project blueprint. It includes core modules for:
- Phage and bacterial feature extraction
- Interaction data processing
- ML feature matrix creation
- Model training and validation
- Cocktail optimization and comparison

## Structure
- `src/phagenius/`: Core Python modules
- `scripts/`: Entry points and utilities (to be expanded)
- `data/`: Raw and processed data (gitignored)
- `outputs/`: Models, figures, and reports (gitignored)
- `docs/`: Blueprint sections and notes
- `templates/`: CSV templates for manual extraction

## Quickstart
1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Add data under `data/` following the blueprint.
3. Run feature extraction and model training scripts (to be added).

## Data Sources (Section 3)
See `docs/data_sources.md` for exact sources, file names, and download scripts. Interaction extraction templates live in `templates/`.

## Data Processing (Section 4)
See `docs/data_processing.md` for the end-to-end pipeline and scripts.

## Makefile helpers
Run `make init` to create the data/output directories. Use `make download_inphared` and `make download_ncbi` to fetch data once you have network access.

## Notes
This scaffold is intentionally minimal and focuses on the core pipeline blocks from the blueprint. Expand scripts and configs as the dataset is assembled.
