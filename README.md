# Sake Fermentation Predictive Model

**Palaka Fermentation — AI-Driven Fermentation Innovation**

A proof-of-concept predictive modelling framework for sake fermentation
outcomes, designed for small-n biological datasets (n=13) with rigorous
overfitting mitigation and principled uncertainty quantification.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline

**Training only:**
```bash
python run_pipeline.py --train data/Sake_dataset_test.csv
```

**Training with validation:**
```bash
python run_pipeline.py --train data/training.csv --validate data/validation.csv
```

**Full options:**
```bash
python run_pipeline.py --train data/training.csv --validate data/validation.csv --output results/ --target WSET_Total_Score
```

### 3. View Results

Results are saved to the `outputs/` directory (48 files total):

**Numbered visualisations (23 PNGs):**

| Plot | Description |
|------|-------------|
| `01_missing_values.png` | Missing data analysis |
| `02_numeric_distributions.png` | Feature distributions |
| `03_correlation_matrix.png` | Feature correlation heatmap |
| `04_wset_scores.png` | WSET component breakdown per specimen |
| `05_polish_vs_quality.png` | Rice polish ratio vs quality |
| `06_temperature_profiles.png` | Temperature trajectory per specimen |
| `07_duration_effects.png` | Duration vs quality panels |
| `08_predictions_*.png` | Predicted vs actual (per target) |
| `09_residuals_*.png` | Residual analysis (per target) |
| `10_importance_*.png` | Feature importance (per target) |
| `11_specimen_similarity.png` | PCA specimen similarity |
| `12_target_correlations.png` | Target variable correlations |
| `13_wset_radar_profiles.png` | WSET sub-score radar chart |
| `14_learning_curve_*.png` | Learning curves (per target) |
| `15_multi_target_summary.png` | Cross-target performance |

**Reports and data files:**

- `reports/summary_report.txt` — Executive summary
- `reports/eda_report.txt` — Full exploratory data analysis
- `reports/results.json` — Machine-readable results
- `reports/experimental_recommendations.txt` — Guidance for experiments
- `feature_importance_*.csv` — Per-target feature rankings
- `feature_engineer.pkl` — Feature engineering pipeline
- `models/*.joblib` — Trained model files

## Project Structure

```
sake_fermentation_model/
├── run_pipeline.py          # Main entry point (multi-target)
├── requirements.txt         # Python dependencies
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py           # Configuration and hyperparameters
│   ├── eda.py              # Exploratory data analysis (text report)
│   ├── visualization.py    # 15 numbered publication-quality plots
│   ├── preprocessing.py    # Data cleaning and feature engineering
│   ├── model.py            # Model training (incl. GPR) and evaluation
│   └── evaluation.py       # Validation, QC monitoring, learning curves
├── data/                   # Datasets
├── outputs/                # Generated outputs (48 files)
│   ├── 01-15_*.png         # Numbered visualisations (23 PNGs)
│   ├── feature_engineer.pkl
│   ├── feature_importance_*.csv
│   ├── eda/                # Additional EDA plots
│   ├── models/             # Trained model files (.joblib)
│   └── reports/            # Text, JSON, and CSV reports
└── docs/
    └── technical_memo.md   # Technical documentation
```

## Command Line Arguments

| Argument | Short | Required | Description |
|----------|-------|----------|-------------|
| `--train` | `-t` | Yes | Path to training CSV file |
| `--validate` | `-v` | No | Path to validation CSV file |
| `--output` | `-o` | No | Output directory (default: `outputs/`) |
| `--target` | | No | Target variable (default: `WSET_Total_Score`) |
| `--quiet` | `-q` | No | Suppress verbose output |

## Target Variables

The model can predict any of these outcomes:

| Variable | Description |
|----------|-------------|
| `WSET_Total_Score` | Comprehensive quality score (default) |
| `Consumer_Acceptability_Score` | Consumer preference rating |
| `Final_ABV_Percent` | Alcohol by volume |
| `Final_SMV` | Sake Meter Value (sweetness) |
| `Final_Acidity` | Acid level |
| `Amino_Acidity` | Amino acid level (umami) |

## Modelling Approach

### Mechanistic-ML Hybrid

The framework combines domain-driven mechanistic features with
data-driven machine learning:

**Mechanistic layer** — Physics-informed features encode brewing science:
- Fermentation rate (sugar consumed / time)
- Thermal exposure (temperature × time product)
- Koji-to-rice ratio (enzyme activity)
- Temperature trajectory features (range, drop)
- Interaction terms (polish × duration, temp × duration)

**ML layer** — Five baseline models optimised for small n:

| Model | Key properties |
|-------|---------------|
| Ridge Regression | L2 regularisation; stable with correlated features |
| Elastic Net | L1 + L2; automatic feature selection |
| Random Forest | Shallow trees (max_depth=3); non-linear effects |
| Gradient Boosting | Conservative learning rate (0.05); sequential correction |
| **Gaussian Process** | **Principled uncertainty; closed-form posterior** |

All models use Leave-One-Out Cross-Validation (LOOCV) for honest
performance estimation.

### Data Leakage Prevention

Sensory evaluation features (texture scores, flavour flags, alcohol burn
intensity) are explicitly excluded because they are measured during the
same WSET tasting session as the target variable.  Including them would
allow the model to "predict" a tasting score from other tasting scores.

### Categorical Feature Strategy

High-cardinality categoricals (Water_Source with 10 unique values,
Yeast_Strain with 10 unique, etc.) are **dropped** from the model.
With n=13, label-encoding a near-unique column creates a sample-identity
proxy that Ridge can memorize through.  Low-cardinality categoricals
(Moto_Type, Pressing_Method, Yeast_Propagation_Method) are one-hot
encoded with `drop='first'` to avoid multicollinearity.

### Overfitting Mitigation

| Strategy | Implementation | Rationale |
|----------|----------------|-----------|
| Strong regularisation | Ridge α=10.0, Elastic Net α=1.0 | Shrink unstable coefficients |
| Shallow trees | max_depth=3 (RF), max_depth=2 (GB) | Limit model complexity |
| Minimum leaf samples | min_samples_leaf=2 | Prevent single-observation leaves |
| LOOCV | Leave-One-Out instead of k-fold | Most honest estimate for n=13 |
| Generalisation gap | RMSE-ratio-based assessment | Detects overfitting even when R² is unavailable |
| Learning curves | Train size vs error plot | Diagnose bias vs variance |

### Uncertainty Quantification

Every prediction includes a 95% prediction interval:

- **GPR**: Uses the model's posterior standard deviation (principled).
- **Other models**: Uses the empirical standard deviation of LOOCV
  residuals with a t-distribution critical value (appropriate for
  small n).

## Key Features

### Exploratory Data Analysis
- Missing data analysis by feature group
- Target distribution and quality-tier breakdown
- Correlation analysis (feature–target and multicollinearity)
- Data quality flags (scale heterogeneity, constant features)
- Automated visualisation (heatmaps, scatter plots, box plots)

### Feature Engineering
- Domain-aware ratios and deltas
- Interaction terms grounded in brewing science
- Mechanistic features (fermentation rate, thermal exposure)
- Missingness-aware selection (>50% missing → excluded)

### Feature Importance
- Permutation importance (model-agnostic, robust)
- Model-native importance (coefficients / tree importances)

### QC Monitoring
- Parameter range checking during fermentation
- Quality score prediction with alerts
- Threshold-based anomaly detection

### Experimental Guidance
- Feature-based experiment recommendations
- Northern Virginia market optimisation
- Data collection priorities

## Limitations

1. **Small sample size (n=13)** — All predictions carry substantial
   uncertainty.  Prediction intervals are wide.
2. **Heterogeneous data sources** — Lab micro-batches (0.2 L) and
   production batches (60 L) are pooled.
3. **Missing values** — Some features have >50% missing data.
4. **High-cardinality categoricals dropped** — Rice variety, yeast
   strain, water source, etc. are excluded because one-hot encoding
   would explode the feature count and label encoding creates ordinal
   artifacts.  With n > 30, target encoding would be viable.
5. **No time-series modelling** — Current data is batch-level; daily
   trajectory data would enable temporal models.

## Reproducibility

- Random seed fixed at 42 for all stochastic operations
- LOOCV is deterministic
- Model files saved in joblib format
- All hyperparameters documented in `src/config.py`
- Environment specified in `requirements.txt`

## Future Integration

1. **Batch 1 Integration** — Add new fermentation data, retrain
2. **Daily Trajectory Data** — Unlock time-series and state-space models
3. **Molecular Data** — Chemical panels as additional features
4. **Production Deployment** — QC monitoring module scales to production

---

*Palaka Fermentation — Brewing Innovation with Data*
