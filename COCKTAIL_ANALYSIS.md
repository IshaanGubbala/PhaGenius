# Cocktail Optimization Analysis

**Date:** January 16, 2026
**Status:** ⚠️ CRITICAL ISSUE IDENTIFIED

## Executive Summary

The cocktail optimization algorithms are **working correctly**, but they exposed a critical flaw in the prediction model: **severe host genus misprediction bias**. The model incorrectly predicts that almost all phages (regardless of their actual host) primarily target Pseudomonas, Klebsiella, and Staphylococcus bacteria.

## Findings

### 1. Cocktail Results (What We Observed)

All three optimization methods produced identical results:
- **Coverage:** 43.7% (131/300 bacteria)
- **Greedy/ILP:** Selected only 1 phage
- **Genetic Algorithm:** Selected 5 phages but same coverage

**This seemed wrong, but was actually correct given the data!**

### 2. Root Cause Analysis

#### Coverage Ceiling

At threshold 0.5:
- Only **131/300 bacteria (43.7%)** have ANY phage with probability ≥ 0.5
- The remaining **169 bacteria (56.3%)** are "unkillable" at this confidence level
- ALL top phages cover the **EXACT SAME 131 bacteria** (100% overlap)
- Adding a 2nd phage provides **ZERO marginal coverage benefit**

#### Coverage by Bacterial Genus

| Genus | Strains | Covered | Coverage % |
|-------|---------|---------|------------|
| Pseudomonas | 50 | 50 | **100%** ✅ |
| Staphylococcus | 50 | 37 | **74%** ✅ |
| Klebsiella | 50 | 35 | **70%** ✅ |
| **Enterobacter** | 50 | 6 | **12%** ❌ |
| **Escherichia** | 50 | 2 | **4%** ❌ |
| **Acinetobacter** | 50 | 1 | **2%** ❌ |

#### Model Misprediction Bias

Analysis of 779,744 high-confidence predictions (≥0.5) reveals systematic misprediction:

**Escherichia phages** (2,592 phages, 282,351 predictions):
- Target Pseudomonas: 45.9% of predictions
- Target Klebsiella: 28.8%
- Target Staphylococcus: 19.9%
- **Target Escherichia: 1.3%** ← Their actual host!

**Acinetobacter phages** (398 phages, 45,148 predictions):
- Target Pseudomonas: 44.1%
- Target Klebsiella: 28.6%
- Target Staphylococcus: 21.9%
- **Target Acinetobacter: 0.9%** ← Their actual host!

**Enterobacter phages** (114 phages, 12,317 predictions):
- Target Pseudomonas: 46.2%
- Target Klebsiella: 28.3%
- Target Staphylococcus: 20.7%
- **Target Enterobacter: 2.6%** ← Their actual host!

**Pseudomonas phages** (1,679 phages, 191,881 predictions):
- **Target Pseudomonas: 43.7%** ← Correct! ✅
- Target Klebsiella: 27.7%
- Target Staphylococcus: 22.6%

### 3. Why This Happened

The model learned a **majority class bias** during training:

1. **Imbalanced Training Data**: The 109 positive training examples likely over-represented Pseudomonas, Klebsiella, and Staphylococcus interactions
2. **Limited Host Diversity**: Only 22 unique bacterial species in training data
3. **Feature Insufficiency**: Phage features don't adequately distinguish host specificity
4. **Class Imbalance**: 47:1 negative:positive ratio favors "safe" predictions to common genera

The model essentially learned: "When in doubt, predict Pseudomonas/Klebsiella/Staphylococcus"

## Impact Assessment

### What Works ✅
- Prediction pipeline (memory-optimized, fast, stable)
- Cocktail optimization algorithms (all three methods working correctly)
- Host genus filtering (kept all relevant phages)
- Data processing and feature extraction

### What's Broken ❌
- **Model predictions lack host specificity**
- 56% of bacteria unreachable at any confidence level
- Cannot design effective cocktails for Escherichia, Acinetobacter, or Enterobacter infections
- Model is essentially useless for 3 out of 6 target genera

## Solutions

### Immediate (Quick Wins)

#### 1. Lower Prediction Threshold ⚡ **Try this first!**

```bash
# Test with threshold 0.3 (increases coverage to 62%)
phagenius cocktail -p results/predictions/predictions.csv -t 0.3 -m compare
```

**Expected improvement:**
- Coverage: 43.7% → 62.0%
- May include more diverse bacteria

#### 2. Filter Predictions by Host-Target Match

Create a filtered predictions file that only includes phage-bacteria pairs where the phage's host genus matches the bacterial genus:

```bash
# TODO: Add this as a CLI option
phagenius cocktail --filter-by-host-genus
```

### Medium-Term (Retraining Required)

#### 3. Retrain with Balanced Data

Address training data imbalance:

```python
# Modify training data collection to ensure:
- Equal representation of all 6 target genera
- At least 50 positive examples per genus
- Stratified train/test splits by genus
```

#### 4. Add Host Specificity Features

Enhance phage feature engineering:

```python
# Add features that capture host range:
- Host genus one-hot encoding
- Phylogenetic distance to known hosts
- Receptor binding protein features
- Known host range (narrow vs broad spectrum)
```

#### 5. Use Hierarchical/Multi-Task Learning

Train separate models or use multi-task learning:

```python
# Option A: Separate models per genus
for genus in ['Pseudomonas', 'Klebsiella', ...]:
    train_model(phages=filter_by_host(genus), bacteria=filter_by_genus(genus))

# Option B: Multi-task learning with genus prediction
model = MultiTaskModel(
    tasks=['interaction_prediction', 'host_genus_classification']
)
```

#### 6. Apply Class Weights by Genus

Rebalance loss function:

```python
# Weight rare genera more heavily
genus_weights = {
    'Acinetobacter': 10.0,
    'Escherichia': 10.0,
    'Enterobacter': 10.0,
    'Pseudomonas': 1.0,
    'Klebsiella': 1.0,
    'Staphylococcus': 1.0,
}
```

### Long-Term (Research Directions)

#### 7. Collect More Training Data

Prioritize:
- Escherichia phage interactions (currently under-represented)
- Acinetobacter phage interactions
- Enterobacter phage interactions

#### 8. Literature Mining for Host-Specific Interactions

Extract additional training data from papers using NLP:
- "phage X infects Escherichia strain Y"
- Host range tables from publications

#### 9. Transfer Learning from Related Organisms

If data is limited, use phylogenetic relationships:
- Predictions for closely related species
- Protein sequence similarity

## Validation Tests

To verify improvements after retraining:

```bash
# 1. Host genus prediction accuracy
python -c "
# For each phage, check if top prediction matches its host genus
for phage in phages:
    top_pred_genus = predictions[phage].idxmax().genus
    actual_genus = phage.host_genus
    accuracy += (top_pred_genus == actual_genus)
"

# 2. Per-genus coverage
python -c "
# Ensure balanced coverage across genera
for genus in bacteria_genera:
    coverage[genus] = percent_covered_at_threshold(genus, 0.5)
    assert coverage[genus] >= 0.5  # At least 50% for all genera
"

# 3. Cross-genus contamination
python -c "
# Phages should primarily target their own host genus
for genus in phage_host_genera:
    own_genus_pct = predictions_to_own_genus(genus)
    assert own_genus_pct >= 0.4  # At least 40% to correct genus
"
```

## Recommended Next Steps

1. **Immediate:** Try cocktail optimization with threshold 0.3-0.4
2. **This week:** Analyze training data distribution by genus
3. **Next sprint:** Implement genus-stratified retraining
4. **Month 1:** Add host specificity features and retrain
5. **Month 2:** Validate on held-out test set with genus balance

## Files for Review

- Training data: `data/processed/ml_dataset_merged.csv`
- Training script: `src/phagenius/training.py`
- Feature engineering: `src/phagenius/feature_engineering.py`
- Model evaluation: `results/training/evaluation/` (check genus-stratified metrics)

## Conclusion

The cocktail optimization revealed that our model has **learned to be safe rather than accurate** - it predicts common genera to minimize error, sacrificing host specificity. This is a common pitfall in imbalanced classification and can be fixed with:

1. Better training data collection (balanced by genus)
2. Host-specific features
3. Genus-aware training strategies

The good news: The infrastructure (pipeline, prediction, optimization) is solid. We just need to retrain with better data/features.
