# PhaGenius Development Progress

**Project:** AI-Designed Phage Cocktails for Drug-Resistant Infections in Low-Resource Settings
**Type:** ISEF Science Fair Project
**Last Updated:** January 2026

---

## Overview

PhaGenius is a machine learning pipeline for predicting phage-bacteria interactions and optimizing phage cocktail compositions to combat antibiotic-resistant infections, with a focus on pathogens relevant to low- and middle-income countries (LMICs).

### Codebase Statistics

| Metric | Value |
|--------|-------|
| Total Lines of Code | ~13,700 |
| Python Modules | 21 |
| CLI Commands | 9 |

---

## Completed Sections (1-9)

### Section 1: Data Acquisition ✅

**Module:** `data_acquisition.py` (1,130 lines)

Downloads phage and bacterial genomic data from public databases.

#### Components Implemented:
- **`INPHAREDDownloader`**: Downloads phage data from the INPHARED database
  - Metadata TSV files with phage annotations
  - FASTA genome sequences (GenBank no longer available from INPHARED)
  - Automatic handling of gzip-compressed files
  - Updated for new S3-hosted INPHARED (millardlab-inphared.s3.climb.ac.uk)

- **`NCBIDownloader`**: Downloads bacterial genomes from NCBI
  - Assembly summaries for reference/representative genomes
  - Individual genome downloads via FTP
  - Filtering by assembly level and genome completeness

- **`DataAcquisitionManager`**: Orchestrates all downloads
  - Priority-based pathogen selection (WHO Critical/High priority)
  - Concurrent downloads with rate limiting
  - Skip existing files option

#### CLI Commands:
```bash
phagenius download all                    # Download everything
phagenius download phages --metadata-only # Metadata only
phagenius download bacteria --pathogen klebsiella_pneumoniae
```

---

### Section 2: Data Parsing & Preprocessing ✅

**Module:** `inphared_parser.py` (918 lines)

Parses and filters INPHARED metadata for machine learning.

#### Components Implemented:
- **`INPHAREDParser`**: Core metadata parser
  - Loads TSV metadata into pandas DataFrames
  - Extracts host taxonomy information
  - Filters by target pathogens (WHO priority list)
  - Identifies lytic vs temperate phages
  - Computes basic genome statistics

- **`GenBankEnricher`**: Enriches metadata with GenBank features
  - Parses CDS, tRNA, and other genomic features
  - Extracts protein annotations
  - Links to external databases

- **Host Filtering**: Filters phages targeting priority pathogens
  - Priority 1: *K. pneumoniae*, *A. baumannii*, *P. aeruginosa*, *E. coli*
  - Priority 2: *E. cloacae*, *S. aureus*, *E. faecium*
  - Priority 3: *V. cholerae*, *S. flexneri*, *S. enterica*

#### CLI Commands:
```bash
phagenius parse --filter-hosts --stats    # Parse and show statistics
phagenius parse --lytic-only              # Filter to lytic phages
```

---

### Section 3: Interaction Data Management ✅

**Module:** `interaction_manager.py` (1,190 lines)

Manages phage-bacteria interaction data from multiple sources.

#### Components Implemented:
- **`InteractionManager`**: Central interaction database
  - Load interactions from CSV files
  - Parse host range matrices (phages × bacteria)
  - Merge data from multiple sources
  - Handle different interaction types (lysis, no lysis, weak, turbid, unknown)
  - Standardize phage and bacteria identifiers
  - Deduplication and quality control

- **Interaction Data Structures**:
  - `InteractionRecord` dataclass with phage_id, bacteria_id, interaction_type, interaction_value
  - `InteractionDataset` for managing collections of records
  - Support for confidence scores and source tracking (paper, DOI, year)
  - Automatic hash generation for deduplication
  - EOP (Efficiency of Plating) value tracking

- **Data Sources Supported**:
  - Literature-extracted host range data (primary source)
  - PHAGEDB interaction tables
  - PhageScope computational predictions
  - Custom experimental data

#### Dataset Status:
**✅ REAL INTERACTION DATA INTEGRATED (January 2026)**

| Metric | Value |
|--------|-------|
| **Total Interactions** | 9,190 |
| **Unique Phages** | 81 |
| **Unique Bacteria** | 427 |
| **Binary Interactions** | 9,166 (554 lysis, 8,612 no lysis) |
| **Weak Interactions** | 24 |
| **Source Papers** | 9 publications (2019-2025) |
| **Class Balance** | 6.0% positive, 94.0% negative |
| **Imbalance Ratio** | 15.5:1 (negative:positive) |

**Top Bacterial Species:**
- *Klebsiella pneumoniae*: 6,349 interactions (69.1%)
- *Acinetobacter baumannii*: 2,599 interactions (28.3%)
- *Escherichia coli*: 75 interactions (0.8%)
- *Pseudomonas aeruginosa*: 69 interactions (0.8%)

**Data Location:** `data/raw/interactions/literature/phage_bacteria_interactions.csv`

#### CLI Commands:
```bash
phagenius interactions load -i data.csv --source-paper "Smith2023"
phagenius interactions merge --input-files data1.csv data2.csv
phagenius interactions stats
```

---

### Section 4: Feature Extraction ✅

**Modules:** `phage_features.py` (922 lines), `bacteria_features.py` (980 lines)

Extracts genomic features for machine learning.

#### Phage Features Implemented:
- **Sequence Composition**:
  - GC content (overall and positional)
  - Dinucleotide frequencies
  - Codon usage bias

- **Genome Structure**:
  - Genome length
  - Gene count and density
  - Coding sequence fraction

- **Functional Annotations**:
  - Tail fiber proteins (host specificity)
  - Receptor binding proteins
  - Lysis cassette genes
  - DNA modification genes

#### Bacterial Features Implemented:
- **Genome Composition**:
  - GC content and skew
  - Genome size
  - Plasmid content

- **Surface Structures**:
  - LPS biosynthesis genes
  - Capsule locus presence
  - Outer membrane proteins

- **Defense Systems**:
  - CRISPR arrays and spacers
  - Restriction-modification systems
  - Prophage content

#### CLI Commands:
```bash
phagenius extract phages -i genomes/ -o features/
phagenius extract bacteria -i bacteria_genomes/
```

---

### Section 5: Feature Engineering for ML ✅

**Module:** `feature_engineering.py` (950 lines)

Transforms raw features into ML-ready representations.

#### Components Implemented:
- **`FeatureConfig`**: Configuration dataclass
  - K-mer sizes (default: 3-mers and 4-mers)
  - Normalization options (standard, minmax, robust)
  - Feature selection parameters
  - PCA settings

- **K-mer Analysis**:
  - `compute_kmer_frequencies()`: DNA k-mer counts
  - Normalized frequencies for sequence length
  - Sparse matrix support for memory efficiency

- **Codon Usage**:
  - `compute_codon_usage()`: 64 codon frequencies
  - `compute_codon_adaptation_index()`: CAI for host compatibility
  - Relative synonymous codon usage (RSCU)

- **Compatibility Features**:
  - GC content difference (phage vs bacteria)
  - Codon usage similarity scores
  - K-mer correlation metrics

- **Feature Selection**:
  - Variance threshold filtering
  - SelectKBest with f_classif or mutual_info
  - Optional PCA dimensionality reduction

- **Data Preparation**:
  - `create_feature_matrix()`: Combines all features
  - `prepare_ml_dataset()`: Full pipeline from raw to ML-ready
  - Stratified train/test splitting

---

### Section 6: Model Architecture ✅

**Module:** `models.py` (774 lines)

Defines ML models for interaction prediction.

#### Components Implemented:
- **`ModelConfig`**: Hyperparameter configuration
  - XGBoost parameters (n_estimators, max_depth, learning_rate, etc.)
  - Random Forest parameters
  - MLP neural network parameters
  - Ensemble configuration

- **Model Factory Functions**:
  - `create_xgboost_model()`: Primary model with scale_pos_weight
  - `create_random_forest_model()`: Baseline with class_weight
  - `create_gradient_boosting_model()`: sklearn fallback
  - `create_mlp_model()`: Neural network option
  - `create_voting_ensemble()`: Soft/hard voting
  - `create_stacking_ensemble()`: Stacked generalization

- **`InteractionPredictor`**: High-level API
  - `fit(X, y)`: Train with optional early stopping
  - `predict(X)`: Binary predictions
  - `predict_proba(X)`: Probability scores
  - `get_feature_importance()`: DataFrame of importances
  - `save()` / `load()`: Model persistence with joblib

- **Hyperparameter Search Spaces**:
  - `get_xgboost_param_grid()`: 7 parameters, ~2000 combinations
  - `get_random_forest_param_grid()`: 5 parameters
  - `get_mlp_param_grid()`: Architecture and learning rate

---

### Section 7: Training & Validation ✅

**Module:** `training.py` (1,442 lines)

Complete training pipeline with evaluation.

#### Components Implemented:
- **`TrainingConfig`**: Training configuration
  - Data split ratios (test_size, val_size)
  - Cross-validation settings (folds, strategy)
  - Hyperparameter tuning options
  - Output directory settings

- **`EvaluationResults`**: Comprehensive metrics container
  - Classification: accuracy, precision, recall, F1, MCC
  - Probabilistic: AUC-ROC, AUC-PR, Brier score
  - Confusion matrix: TP, TN, FP, FN
  - Curve data: ROC, PR, calibration

- **`TrainingPipeline`**: Orchestration class
  - `prepare_data()`: Stratified train/val/test split
  - `tune_hyperparameters()`: Grid, random, or Optuna search
  - `cross_validate()`: K-fold CV with multiple metrics
  - `train()`: Final model training
  - `evaluate()`: Test set evaluation
  - `run()`: Full pipeline execution

- **`ModelComparison`**: Multi-model benchmarking
  - Compare XGBoost, Random Forest, Gradient Boosting, MLP
  - Unified evaluation on same data splits
  - Automatic best model selection

- **Visualization Functions**:
  - `plot_roc_curve()`: ROC with AUC
  - `plot_pr_curve()`: Precision-Recall
  - `plot_confusion_matrix()`: Heatmap
  - `plot_feature_importance()`: Horizontal bar chart
  - `plot_learning_curves()`: Training vs validation

#### CLI Commands:
```bash
phagenius train run -m xgboost           # Train XGBoost
phagenius train run --tune               # With hyperparameter tuning
phagenius train compare                  # Compare all models
phagenius train evaluate --model-path model.joblib
phagenius train info                     # Show model summary
```

---

### Supporting Modules ✅

#### `config.py` (94 lines)
- Project paths (DATA_DIR, OUTPUTS_DIR, MODELS_DIR)
- Default settings (INPHARED date, pathogen priorities)
- Feature extraction thresholds
- ML settings (train split, random seed, CV folds)

#### `pipeline.py` (1,002 lines)
- `DataPipeline`: End-to-end data processing
- `PipelineConfig`: Configuration with checkpointing
- Stage-based execution with state persistence
- Error recovery and restart capability

#### `quality_control.py` (700 lines)
- QC checks for phage features, bacteria features, interactions
- ML dataset validation
- Comprehensive reporting with pass/fail status

#### `cli.py` (~1,450 lines)
- Unified command-line interface
- 9 subcommands: download, parse, extract, interactions, pipeline, qc, train, predict, cocktail
- Verbose logging and progress reporting

---

### Section 8: Prediction Pipeline ✅

**Module:** `prediction.py`

Generates predictions for new phage-bacteria pairs.

#### Components Implemented:
- **`PredictionConfig`**: Configuration dataclass
  - Model path, preprocessing path
  - Threshold and batch size settings
  - Calibration toggle

- **`PredictionPipeline`**: Main prediction interface
  - `run()`: Execute predictions with multiple input formats
  - Loads model + preprocessing bundle
  - Supports feature CSV/TSV/Parquet or raw GenBank files
  - Batch processing for memory efficiency
  - Optional matrix output (phage × bacteria)

- **Preprocessing Integration**:
  - Loads saved scalers, encoders, feature selectors
  - Ensures identical feature transformation as training

- **Probability Calibration**:
  - Optional sigmoid/isotonic calibration
  - Saved with model during training

#### CLI Commands:
```bash
phagenius predict --phages phages.csv --bacteria bacteria.csv
phagenius predict --phages p.csv --bacteria b.csv --matrix-output matrix.csv
phagenius predict --model custom.joblib --threshold 0.7
```

---

### Section 9: Cocktail Optimization ✅

**Module:** `cocktail_optimization.py` (~1,050 lines)

Designs optimal phage cocktails for target pathogens.

#### Components Implemented:
- **`CocktailConfig`**: Optimization configuration
  - Method selection (greedy, ILP, genetic, auto)
  - Max phages, coverage threshold
  - Diversity and GA settings

- **`CocktailResult`**: Structured results
  - Selected phages (indices and IDs)
  - Coverage metrics (breadth, depth)
  - Diversity (receptor classes)
  - Robustness (coverage if one phage fails)

- **Greedy Algorithm**:
  - Fast heuristic for initial solutions
  - Iteratively selects max marginal coverage
  - Supports bacteria importance weights

- **Integer Linear Programming (ILP)**:
  - Optimal solution via scipy.optimize.milp
  - Set cover formulation
  - Diversity constraints via receptor classes
  - Configurable time limit

- **Genetic Algorithm**:
  - Multi-objective fitness (coverage + depth + diversity)
  - Tournament selection, crossover, mutation
  - Elitism for convergence

- **`CocktailOptimizer`**: High-level API
  - `optimize()`: Run optimization with any method
  - `compare_methods()`: Benchmark all methods
  - `optimize_from_predictions()`: Load from predict output
  - `save_result()` / `load_result()`: Persistence

- **Evaluation Functions**:
  - `evaluate_cocktail()`: Compute metrics for any cocktail
  - `compare_cocktails()`: Side-by-side comparison

#### CLI Commands:
```bash
phagenius cocktail -p predictions.csv                    # Auto method
phagenius cocktail -p predictions.csv -m ilp -k 5        # ILP, max 5 phages
phagenius cocktail -p predictions.csv -m genetic         # Genetic algorithm
phagenius cocktail -p predictions.csv -m compare         # Compare all methods
phagenius cocktail -p predictions.csv --min-coverage 0.9 # 90% coverage target
```

---

## Remaining Sections (10-14)

### Section 10: Resistance Prediction ❌

**Purpose:** Predict likelihood of bacterial resistance evolution.

#### To Implement:
- **Resistance Risk Scoring**:
  - Receptor mutation likelihood
  - CRISPR spacer acquisition probability
  - Prophage interference potential

- **Evolutionary Modeling**:
  - Mutation rate estimates
  - Selection pressure analysis
  - Time-to-resistance predictions

- **Cocktail Robustness**:
  - Evaluate cocktails against simulated resistant mutants
  - Recommend cocktail modifications

---

### Section 11: Visualization & Reporting ❌

**Purpose:** Generate publication-quality figures and reports.

#### To Implement:
- **Interactive Visualizations**:
  - Phage-bacteria interaction heatmaps
  - Network graphs of host ranges
  - Cocktail coverage visualization

- **Report Generation**:
  - PDF reports with methodology description
  - Reproducibility documentation
  - ISEF-formatted summary

- **Web Dashboard** (optional):
  - Streamlit or Gradio interface
  - Upload sequences, get predictions
  - Interactive cocktail designer

---

### Section 12: Validation & Benchmarking ❌

**Purpose:** Validate predictions against experimental data.

**Current State:** Basic `validation.py` exists (66 lines) but needs expansion.

#### To Implement:
- **Cross-Study Validation**:
  - Leave-one-study-out evaluation
  - Generalization to new pathogens
  - Temporal validation (train on old, test on new)

- **Benchmarking Suite**:
  - Compare to existing tools (PHASTER, HostPhinder)
  - Standardized test datasets
  - Performance metrics reporting

- **Experimental Validation Protocol**:
  - Top-N predictions for lab testing
  - Sample selection strategy
  - Results integration pipeline

---

### Section 13: LMIC Optimization ❌

**Purpose:** Adapt predictions for low-resource settings.

#### To Implement:
- **Resource-Constrained Cocktails**:
  - Minimize cocktail size while maintaining coverage
  - Prioritize stable, easy-to-produce phages
  - Consider cold-chain requirements

- **Regional Pathogen Focus**:
  - Weight predictions toward LMIC-prevalent strains
  - Include regional AMR patterns
  - Consider co-infections

- **Implementation Feasibility**:
  - Production complexity scoring
  - Regulatory pathway analysis
  - Cost estimation

---

### Section 14: Documentation & Reproducibility ❌

**Purpose:** Ensure project is reproducible and well-documented.

#### To Implement:
- **Comprehensive Documentation**:
  - API reference (auto-generated from docstrings)
  - Tutorial notebooks
  - Algorithm explanations

- **Reproducibility Package**:
  - Docker container with all dependencies
  - Snakemake/Nextflow workflow
  - Versioned data snapshots

- **ISEF Materials**:
  - Project board content
  - Presentation slides
  - Judge Q&A preparation

---

## File Structure

```
PhaGenius/
├── src/phagenius/
│   ├── __init__.py              ✅ Package exports
│   ├── __main__.py              ✅ Entry point
│   ├── config.py                ✅ Configuration
│   ├── utils.py                 ✅ Utilities
│   │
│   ├── # Section 1-3: Data
│   ├── data_acquisition.py      ✅ INPHARED + NCBI downloads
│   ├── inphared_parser.py       ✅ Metadata parsing
│   ├── interaction_manager.py   ✅ Interaction database
│   ├── interactions.py          ✅ Interaction types
│   │
│   ├── # Section 4-5: Features
│   ├── phage_features.py        ✅ Phage feature extraction
│   ├── bacteria_features.py     ✅ Bacteria feature extraction
│   ├── feature_engineering.py   ✅ ML feature engineering
│   │
│   ├── # Section 6-7: ML
│   ├── models.py                ✅ Model architectures
│   ├── training.py              ✅ Training pipeline
│   │
│   ├── # Section 8-9: Prediction & Optimization
│   ├── prediction.py            ✅ Prediction pipeline
│   ├── cocktail_optimization.py ✅ Cocktail optimization (greedy, ILP, GA)
│   │
│   ├── # Section 10-12: Validation & Analysis
│   ├── validation.py            ⚠️  Skeleton only
│   ├── cocktail_comparison.py   ⚠️  Skeleton only
│   │
│   ├── # Infrastructure
│   ├── pipeline.py              ✅ Data pipeline
│   ├── quality_control.py       ✅ QC checks
│   └── cli.py                   ✅ Command-line interface (~1,450 lines)
│
├── data/
│   ├── raw/                     # Downloaded data
│   │   ├── phages/              # INPHARED phage data
│   │   ├── bacteria/            # NCBI bacterial genomes
│   │   └── interactions/        # Interaction datasets
│   └── processed/               # Processed features
│       ├── phages/
│       ├── bacteria/
│       └── ml_ready/
│
├── outputs/
│   ├── models/                  # Trained models
│   ├── figures/                 # Generated plots
│   └── reports/                 # Training reports
│
├── docs/                        # Documentation
├── tests/                       # Unit tests (to be created)
└── notebooks/                   # Jupyter notebooks (to be created)
```

---

## Next Steps (Priority Order)

1. ~~**Section 8: Prediction Pipeline** - Enable making predictions on new data~~ ✅
2. ~~**Section 9: Cocktail Optimization** - Core novel contribution~~ ✅
3. **Section 12: Validation** - Required for ISEF credibility
4. **Section 11: Visualization** - For presentation and paper
5. **Section 13: LMIC Optimization** - Differentiating factor
6. **Section 10: Resistance Prediction** - Advanced feature
7. **Section 14: Documentation** - Final polish

---

## Dependencies

```
# Core
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
xgboost>=2.0.0
biopython>=1.81
scipy>=1.10.0        # For ILP optimization

# Visualization (for Section 11)
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.15.0       # Interactive plots

# Optional
optuna>=3.3.0        # Bayesian hyperparameter tuning
shap>=0.42.0         # Model interpretability
streamlit>=1.25.0    # Web dashboard
```

---

## Known Issues

1. **INPHARED GenBank files**: No longer provided by INPHARED; pipeline adapted to work with FASTA + metadata only
2. **Legacy modules**: `validation.py`, `cocktail_comparison.py` contain skeleton code that should be replaced or merged
3. **Tests**: No unit tests exist yet; should be added for CI/CD
4. **Real interactions required**: Pipeline stage 7 requires real interaction data in `data/raw/interactions/`

---

## Contact

**Project Author:** Ishaan Gubbala
**Advisor:** [To be added]
**Institution:** [To be added]
