# Technical Memo: Sake Fermentation Predictive Model

**Project:** Palaka Fermentation — AI-Driven Fermentation Innovation
**Sprint:** 7-Day Proof-of-Concept (Feb 16–23, 2026)
**Author:** Montaha Rebhi — Data Science & AI Engineer
**Date:** February 2026

---

## Executive Summary

This memo documents a proof-of-concept predictive model for sake
fermentation quality.  The model predicts WSET Total Score from
fermentation process parameters using a dataset of 13 sake specimens
with 102 raw variables.

Given the extremely small sample size, the framework prioritises:
- **Scientific rigour** over raw predictive accuracy
- **Honest uncertainty quantification** via Gaussian Process Regression
- **Data leakage prevention** by excluding sensory evaluation features
- **Interpretability** via permutation importance
- **Reproducibility** via fixed seeds, documented hyperparameters,
  and LOOCV

**Key findings:**
- Five models trained; best selected by LOOCV RMSE
- Koji parameters, pH trajectory, and pasteurisation features are
  the most consistently important process variables
- Low overfitting risk (RMSE ratio 2.4x) after dropping high-cardinality
  categoricals and strengthening regularisation
- GPR provides calibrated prediction intervals for every prediction
- Framework ready for validation and iterative improvement

---

## 1. Data Assessment

### 1.1 Dataset Overview

The dataset contains **13 sake fermentation specimens** with **102
variables** spanning:
- **Ingredient parameters:** Rice variety, polish ratio, koji strain,
  yeast strain, water chemistry
- **Process parameters:** Temperatures, timing, pH trajectories,
  addition schedules
- **Outcome variables:** Chemical composition (ABV, SMV, acidity),
  sensory scores (WSET)

### 1.2 Quality Issues

| Issue | Severity | Impact |
|-------|----------|--------|
| High missingness in water chemistry | Moderate | Water_Hardness, Water_pH ~30% NA |
| Inconsistent addition tracking | Moderate | Addition columns NA for ~40% of batches |
| Scale heterogeneity | High | Lab (0.2 L) and production (60 L) batches pooled |
| Scientific notation in pitch rates | Low | Yeast_Pitch_Rate stored as text |
| Temporal span | Moderate | Data from 2019–2024; protocol evolution not tracked |

High-missingness columns (>50% NA):
- Initial_Brix/Sugar, Peak_Brix (lab batches didn't record)
- Initial_Acidity_mL
- Several addition parameters (NA for single-stage fermentations)

### 1.3 Assumptions

1. **Missing = Not Recorded** — Imputed with median (numeric) or mode
   (categorical).  Conservative but may underestimate variance.
2. **WSET scoring is comparable** — Assumes similar WSET protocols
   across studies.  Inter-rater reliability unknown.
3. **Scale differences pooled** — Lab and production batches treated
   identically.  Scaling effects not modelled.
4. **Temporal effects negligible** — 2019–2024 batches pooled.

### 1.4 Data Leakage Prevention

**Critical design decision:** Sensory evaluation features (texture
scores, flavour flags, alcohol burn intensity) are measured during
the same WSET tasting session as the target variable.  Including them
would constitute data leakage — the model would be "predicting" a
tasting score from other tasting scores.

These features are explicitly excluded:
- `Texture_Smoothness`, `Texture_Viscosity`, `Texture_Astringency`
- `Alcohol_Burn_Intensity`
- All `Flavor_*_YN` binary flags
- `Off_Flavor_YN`

Only process/input features that are known **before** tasting are
retained as predictors.

---

## 2. Modelling Rationale

### 2.1 Mechanistic-ML Hybrid Approach

The framework combines two layers:

**Mechanistic layer** — Domain-informed feature engineering encodes
brewing science that pure statistical features cannot capture:

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `koji_to_rice_ratio` | Koji / Rice weight | Enzyme-to-substrate balance |
| `fermentation_rate` | Sugar consumed / Duration | Proxy for yeast activity |
| `thermal_exposure` | Peak temp × Moromi duration | Heat-time product |
| `polish_x_duration` | Polish ratio × Duration | Quality tier × time |
| `temp_x_duration` | Peak temp × Duration | Thermal history |
| `ph_change` | Final pH − Initial pH | Acid trajectory |

**ML layer** — Five regularised models appropriate for n=13:

| Model | Rationale |
|-------|-----------|
| Ridge | L2 shrinks coefficients toward zero without eliminating features |
| Elastic Net | L1+L2 provides automatic feature selection |
| Random Forest | Non-linear effects with shallow trees |
| Gradient Boosting | Sequential error correction with high regularisation |
| **GPR (Matérn 2.5)** | **Principled uncertainty; posterior mean + variance** |

### 2.2 Why GPR for Small Biological Data

Gaussian Process Regression is particularly well-suited because:
1. **Exact Bayesian inference** — No approximations; closed-form
   posterior mean and variance.
2. **Uncertainty grows with distance** — Predictions far from training
   data automatically have wider intervals.
3. **Kernel flexibility** — Matérn 2.5 kernel balances smoothness with
   the ability to model semi-rough biological relationships.
4. **No feature selection needed** — Length-scale optimisation
   effectively down-weights uninformative features.
5. **Small n is the sweet spot** — GPR scales as O(n³), which is
   negligible for n=13 but would be prohibitive for n>10,000.

### 2.3 Overfitting Mitigation

| Strategy | Implementation | Rationale |
|----------|----------------|-----------|
| Strong regularisation | Ridge α=10.0, Elastic Net α=1.0 | Shrink unstable estimates |
| Shallow trees | max_depth 2–3, min_samples_leaf=2 | Prevent memorisation |
| LOOCV | Leave-One-Out cross-validation | Most honest estimate for n=13 |
| RMSE-ratio metric | CV RMSE / Train RMSE | Detects overfitting when R² is unavailable |
| Permutation importance | 30-repeat feature shuffling | Model-agnostic; robust to correlated features |
| Learning curves | Train-size vs error | Diagnoses bias vs variance |

### 2.4 Feature Engineering

**Engineered features created:**
1. `koji_to_rice_ratio` — Enzyme-to-substrate ratio
2. `temp_range` — Peak minus initial temperature
3. `temp_drop` — Peak minus final temperature
4. `total_fermentation_days` — Moto + Moromi combined
5. `ph_change`, `ph_drop` — Acid trajectory features
6. `sugar_consumed` — Peak Brix minus Final Brix
7. Interaction terms (polish × duration, temp × duration, etc.)
8. Mechanistic features (fermentation_rate, thermal_exposure)

**Feature selection criteria:**
- Exclude >50% missing columns
- Exclude all sensory/tasting features (data leakage)
- Exclude target-adjacent columns (Quality_Category, WSET components)
- Exclude free-text fields
- Exclude high-cardinality categoricals (>4 unique values)
- Exclude constant features (Addition_*_Day)

**Categorical encoding strategy:**
- High-cardinality categoricals (Water_Source: 10 unique, Yeast_Strain: 10,
  etc.) are **dropped**.  With n=13 and 10 unique values, label encoding
  creates a near-unique mapping that allows Ridge to memorize samples,
  causing extreme overfitting (RMSE ratio >15x before this fix).
- Low-cardinality categoricals (Moto_Type: 2, Pressing_Method: 4,
  Yeast_Propagation_Method: 4) are one-hot encoded with `drop='first'`
  using sklearn's `OneHotEncoder` for train/test consistency.

---

## 3. Generalisation Analysis

### 3.1 Overfitting Assessment

Because LOOCV with single-sample folds cannot compute per-fold R²,
the framework uses the **RMSE ratio** (CV RMSE / Training RMSE) as
the primary overfitting indicator:

| RMSE Ratio | Interpretation |
|------------|----------------|
| < 2.5× | LOW overfitting risk |
| 2.5–5× | MODERATE overfitting risk |
| > 5× | HIGH overfitting risk |

After dropping high-cardinality categoricals and increasing
regularisation (Ridge α from 1.0 to 10.0), the best model achieves
an RMSE ratio of 2.4x, indicating **low overfitting risk**.

### 3.2 Most Stable / Predictive Features

Based on permutation importance and domain knowledge:

**High confidence (likely to generalise):**
1. **Koji parameters** (incubation hours, temperature) — Direct enzyme
   activity control; consistently top-ranked by permutation importance
2. **Pasteurisation parameters** — Temperature and duration
3. **pH trajectory** (ph_change) — Fermentation health indicator

**Moderate confidence:**
4. **Addition ratios** — Rice/water addition amounts
5. **Acidity features** — Final acidity, acidity increase

**Low confidence (high missingness):**
6. **Water chemistry** — Important but 23% missing
7. **Brix features** — 38.5% missing

### 3.3 Honest Limitations

1. **n=13 is insufficient for reliable point prediction** — Prediction
   intervals are wide by necessity.  A prediction of "42 ± 6" is more
   honest than "42".
2. **Scale heterogeneity** — Micro-batches (0.2 L) behave differently
   from pilot-scale (60 L).
3. **High-cardinality categoricals excluded** — Rice variety, yeast
   strain, water source, vessel type, and temperature control method
   are dropped because label encoding creates memorisation pathways.
   With n > 30, target encoding would be viable.
4. **No time-series modelling** — Current data is batch-level.
   Daily trajectory data would enable temporal models.

---

## 4. Uncertainty Quantification

### 4.1 GPR Prediction Intervals

GPR provides calibrated prediction intervals via its posterior:

```
Point estimate:    42.0
68% interval:      42.0 ± σ   (one posterior std)
95% interval:      42.0 ± t₀.₀₂₅ × σ
```

where σ comes from the GPR posterior and t is from the t-distribution
with n−1 degrees of freedom.

### 4.2 Interpreting Model Outputs

**DO interpret as:**
- Relative ranking (Batch A predicted higher than Batch B)
- Directional guidance (higher polish ratio → likely higher quality)
- Ballpark expectations (Super-premium vs Table tier)

**DO NOT interpret as:**
- Precise scores (±1 point accuracy)
- Definitive recommendations ("do this to guarantee quality")
- Causal claims ("X caused Y")

---

## 5. Experimental Guidance

### 5.1 Recommended Experimental Variations

**Tier 1 — High Impact:**

| Parameter | Current Range | Suggested Test Range |
|-----------|---------------|---------------------|
| Rice_Polish_Ratio | 40–70% | 50%, 60%, 70% batches |
| Peak_Temperature | 10–20°C | 8°C, 12°C, 16°C profiles |
| Moromi_Duration | 20–45 days | 25, 35, 45 day batches |

**Tier 2 — Moderate Impact:**

| Parameter | Recommendation |
|-----------|----------------|
| Yeast strain | K7 vs K1801 side-by-side |
| Koji incubation | 48 h vs 52 h at same temperature |
| Water hardness | 35 vs 95 ppm if sourcing allows |

### 5.2 Data Collection Priorities

1. **Daily trajectory data** — Temperature, Brix, pH throughout
   fermentation (enables time-series modelling)
2. **Complete water chemistry** — Hardness, pH, mineral profile
3. **Standardised sensory evaluation** — Same WSET protocol, same
   evaluator(s) across all batches
4. **Scale information** — Vessel type/volume affects heat transfer
5. **Ambient conditions** — Humidity, room temperature

---

## 6. QC Application

### 6.1 Real-time Parameter Monitoring

| Parameter | Normal Range | Warning | Action |
|-----------|-------------|---------|--------|
| Temperature deviation | ±1°C | >3°C | Check cooling/heating |
| pH drop | 0.3–0.8 units | >1.0 | Over-acidification risk |
| Daily Brix drop | 0.5–1.5 | <0.3/day | Stuck fermentation |
| Volatile acidity | <0.1 g/L | >0.3 g/L | Off-flavour developing |

### 6.2 Recommended QC Protocol

1. **Day 0–3 (Moto):** Monitor temperature stability, pH establishment
2. **Day 4–7 (Early Moromi):** Track Brix drop, active fermentation
3. **Day 8–14 (Peak):** Daily readings, watch temperature spikes
4. **Day 15–End:** Monitor slowdown, predict final ABV from trajectory
5. **Pre-Pressing:** Sample volatile acidity, predict quality

---

## 7. Technical Specifications

### 7.1 Environment

- Python 3.8+
- scikit-learn 1.0+, pandas 1.3+, numpy 1.21+, scipy 1.7+
- matplotlib 3.4+ (EDA visualisations)

### 7.2 Reproducibility

- Random seed: 42 (all stochastic operations)
- LOOCV: deterministic
- Models saved: joblib format
- All hyperparameters: `src/config.py`

---

## 8. Conclusions and Next Steps

### 8.1 Deliverables

- ✅ Comprehensive EDA with visualisations
- ✅ Mechanistic-ML hybrid modelling approach
- ✅ Domain-informed feature engineering
- ✅ Data leakage prevention (sensory features excluded)
- ✅ Five models including GPR with principled uncertainty
- ✅ Permutation importance for feature ranking
- ✅ Learning curves for bias-variance diagnosis
- ✅ Honest generalisation assessment (RMSE-ratio metric)
- ✅ QC monitoring framework
- ✅ Experimental design recommendations

### 8.2 Recommended Next Steps

1. **Immediate:** Run validation on withheld data
2. **Phase 2:** Integrate first Palaka batch data
3. **Phase 3:** Add daily trajectory features for temporal modelling
4. **Ongoing:** Retrain quarterly as data accumulates

### 8.3 Expected Performance Trajectory

| Data Size | Expected CV R² | Practical Utility |
|-----------|----------------|-------------------|
| 13 (current) | 0.30–0.50 | Directional guidance only |
| 25–30 | 0.50–0.65 | Tier prediction reliable |
| 50+ | 0.65–0.75 | Actionable predictions |
| 100+ | 0.70–0.85 | Production-ready QC |

---

*End of Technical Memo*
