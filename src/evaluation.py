"""
Evaluation, QC monitoring, and experimental-design guidance for the
Sake Fermentation Predictive Model.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import json

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from . import config

# Optional plotting
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False


# =====================================================================
# Model evaluation
# =====================================================================
class ModelEvaluator:
    """Evaluate models on validation data and compare with training."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.evaluation_results: Dict = {}

    def evaluate_on_validation(
        self, model, X_val, y_val, model_name: str = "model"
    ) -> Dict:
        if self.verbose:
            print(f"\n=== Validation: {model_name} ===")

        X_np = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
        y_np = y_val.values if isinstance(y_val, pd.Series) else y_val
        y_pred = model.predict(X_np)

        results: Dict[str, Any] = {
            'model_name': model_name,
            'n_samples': len(y_np),
            'rmse': float(np.sqrt(mean_squared_error(y_np, y_pred))),
            'mae': float(mean_absolute_error(y_np, y_pred)),
            'predictions': y_pred.tolist(),
            'actuals': y_np.tolist(),
            'residuals': (y_np - y_pred).tolist(),
        }
        results['r2'] = (
            float(r2_score(y_np, y_pred)) if len(y_np) > 1 else None
        )
        results['sample_errors'] = [
            {
                'actual': float(a),
                'predicted': float(p),
                'error': float(a - p),
                'pct_error': (
                    float(abs(a - p) / a * 100) if a != 0 else None
                ),
            }
            for a, p in zip(y_np, y_pred)
        ]

        self.evaluation_results[model_name] = results

        if self.verbose:
            print(f"  RMSE: {results['rmse']:.3f}")
            print(f"  MAE:  {results['mae']:.3f}")
            if results['r2'] is not None:
                print(f"  R2:   {results['r2']:.3f}")
            print("  Per-sample predictions:")
            for i, s in enumerate(results['sample_errors']):
                print(
                    f"    Sample {i+1}: Actual={s['actual']:.1f}, "
                    f"Predicted={s['predicted']:.1f}, "
                    f"Error={s['error']:.1f}"
                )
        return results

    def compare_train_val_performance(
        self, train_metrics: Dict, val_metrics: Dict
    ) -> Dict:
        comp: Dict[str, Any] = {
            'train_rmse': train_metrics.get('rmse'),
            'val_rmse': val_metrics.get('rmse'),
            'train_r2': train_metrics.get('r2'),
            'val_r2': val_metrics.get('r2'),
        }
        if comp['train_rmse'] and comp['val_rmse']:
            comp['rmse_degradation_pct'] = float(
                (comp['val_rmse'] - comp['train_rmse'])
                / comp['train_rmse'] * 100
            )
        else:
            comp['rmse_degradation_pct'] = 0.0

        deg = comp['rmse_degradation_pct']
        if deg > 50:
            comp['generalization_assessment'] = (
                "POOR - significant performance drop"
            )
        elif deg > 25:
            comp['generalization_assessment'] = (
                "MODERATE - some generalisation loss"
            )
        else:
            comp['generalization_assessment'] = (
                "GOOD - stable performance"
            )

        if self.verbose:
            print("\n=== Train / Validation Comparison ===")
            print(f"  Training RMSE:   {comp['train_rmse']:.3f}")
            print(f"  Validation RMSE: {comp['val_rmse']:.3f}")
            print(f"  Degradation:     {deg:.1f}%")
            print(f"  Assessment:      {comp['generalization_assessment']}")
        return comp

    def generate_evaluation_report(self) -> str:
        lines = ["=" * 60, "SAKE FERMENTATION MODEL EVALUATION REPORT", "=" * 60]
        for name, res in self.evaluation_results.items():
            lines.append(f"\n--- {name} ---")
            lines.append(f"Validation samples: {res['n_samples']}")
            lines.append(f"RMSE: {res['rmse']:.3f}")
            lines.append(f"MAE:  {res['mae']:.3f}")
            if res.get('r2') is not None:
                lines.append(f"R2:   {res['r2']:.3f}")
        return "\n".join(lines)


# =====================================================================
# Learning curves
# =====================================================================
def generate_learning_curves(
    model,
    X: np.ndarray,
    y: np.ndarray,
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """
    Compute learning curves by training on increasing subsets.

    With n=13 we can only plot a handful of points, but even a rough
    curve shows whether more data would help (high bias = flat,
    high variance = gap).
    """
    from sklearn.base import clone as sk_clone
    from sklearn.model_selection import LeaveOneOut

    n = len(X)
    sizes = sorted(set([
        max(3, int(n * f)) for f in [0.3, 0.5, 0.7, 0.85, 1.0]
    ]))

    train_scores = []
    cv_scores = []

    rng = np.random.RandomState(config.RANDOM_SEED)

    for size in sizes:
        idx = rng.choice(n, size=size, replace=False)
        X_sub, y_sub = X[idx], y[idx]

        m = sk_clone(model)
        m.fit(X_sub, y_sub)
        pred_train = m.predict(X_sub)
        train_rmse = float(np.sqrt(mean_squared_error(y_sub, pred_train)))
        train_scores.append(train_rmse)

        # LOOCV on subset
        loo_errors = []
        for tr, va in LeaveOneOut().split(X_sub):
            mc = sk_clone(model)
            mc.fit(X_sub[tr], y_sub[tr])
            p = mc.predict(X_sub[va])
            loo_errors.append(abs(float(y_sub[va][0] - p[0])))
        cv_scores.append(float(np.mean(loo_errors)))

    result = {
        'sizes': sizes,
        'train_rmse': train_scores,
        'cv_rmse': cv_scores,
    }

    if verbose:
        print("\n=== Learning Curve ===")
        print(f"{'Size':>6}  {'Train RMSE':>11}  {'CV RMSE':>9}")
        for s, t, c in zip(sizes, train_scores, cv_scores):
            print(f"{s:>6}  {t:>11.3f}  {c:>9.3f}")

    if HAS_PLOTTING and output_dir:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(sizes, train_scores, 'o-', label='Training RMSE', color='#2ecc71')
        ax.plot(sizes, cv_scores, 's-', label='CV RMSE (LOOCV)', color='#e74c3c')
        ax.set_xlabel('Training set size')
        ax.set_ylabel('RMSE')
        ax.set_title('Learning Curve - Bias vs Variance')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / 'learning_curve.png', dpi=config.FIGURE_DPI)
        plt.close(fig)
        if verbose:
            print(f"  Saved learning curve plot to {out / 'learning_curve.png'}")

    return result


# =====================================================================
# QC monitoring
# =====================================================================
class QCMonitor:
    """Detect anomalies and predict outcomes during active fermentation."""

    def __init__(self, model, preprocessor, thresholds=None):
        self.model = model
        self.preprocessor = preprocessor
        self.thresholds = thresholds or config.QC_THRESHOLDS
        self.alerts: List[Dict] = []

    def check_fermentation_parameters(self, batch_data: pd.DataFrame) -> List[Dict]:
        alerts: List[Dict] = []
        if 'Peak_Temperature_C' in batch_data.columns:
            pt = batch_data['Peak_Temperature_C'].iloc[0]
            if pt > 20:
                alerts.append({
                    'parameter': 'Peak_Temperature_C',
                    'value': pt,
                    'severity': 'WARNING',
                    'message': f"Peak temperature ({pt} C) above typical range",
                })
        if {'Initial_pH', 'Lowest_pH'} <= set(batch_data.columns):
            drop = (
                batch_data['Initial_pH'].iloc[0]
                - batch_data['Lowest_pH'].iloc[0]
            )
            if drop > self.thresholds.get('ph_drop_warning', 1.0):
                alerts.append({
                    'parameter': 'pH_drop',
                    'value': drop,
                    'severity': 'WARNING',
                    'message': (
                        f"Large pH drop ({drop:.2f}) - possible "
                        f"over-acidification"
                    ),
                })
        if 'Volatile_Acidity_g_L' in batch_data.columns:
            va = batch_data['Volatile_Acidity_g_L'].iloc[0]
            if pd.notna(va) and va > self.thresholds.get('volatile_acidity_max', 0.3):
                alerts.append({
                    'parameter': 'Volatile_Acidity_g_L',
                    'value': va,
                    'severity': 'CRITICAL',
                    'message': (
                        f"High volatile acidity ({va:.2f} g/L) - "
                        f"off-flavour risk"
                    ),
                })
        self.alerts.extend(alerts)
        return alerts

    def predict_quality_outcome(self, batch_data: pd.DataFrame) -> Dict:
        X, _ = self.preprocessor.transform(batch_data)
        prediction = float(self.model.predict(X.values)[0])
        result: Dict[str, Any] = {
            'predicted_quality_score': prediction,
            'quality_category': self._categorize(prediction),
            'confidence': 'LOW' if len(batch_data) < 5 else 'MODERATE',
        }
        if prediction < self.thresholds.get('quality_score_min', 35):
            result['alert'] = (
                f"Predicted quality ({prediction:.1f}) below "
                f"minimum ({self.thresholds['quality_score_min']})"
            )
        return result

    @staticmethod
    def _categorize(score: float) -> str:
        if score >= 45:
            return "Super-premium"
        if score >= 40:
            return "Premium"
        if score >= 35:
            return "Standard"
        return "Below-standard"

    def generate_batch_report(self, batch_id: str,
                              batch_data: pd.DataFrame) -> str:
        lines = ["=" * 50, f"QC REPORT: {batch_id}", "=" * 50]
        alerts = self.check_fermentation_parameters(batch_data)
        if alerts:
            lines.append("\n--- ALERTS ---")
            for a in alerts:
                lines.append(f"[{a['severity']}] {a['message']}")
        else:
            lines.append("\nNo alerts.")
        try:
            pred = self.predict_quality_outcome(batch_data)
            lines.append("\n--- Quality Prediction ---")
            lines.append(f"Score: {pred['predicted_quality_score']:.1f}")
            lines.append(f"Category: {pred['quality_category']}")
            lines.append(f"Confidence: {pred['confidence']}")
            if 'alert' in pred:
                lines.append(f"[WARNING] {pred['alert']}")
        except Exception as e:
            lines.append(f"\nCould not generate prediction: {e}")
        return "\n".join(lines)


# =====================================================================
# Experimental design advisor
# =====================================================================
class ExperimentalDesignAdvisor:
    """Generate experiment recommendations from model insights."""

    def __init__(self, model_results: Dict, feature_importances: Dict):
        self.results = model_results
        self.importances = feature_importances

    def get_key_parameters(self, top_n: int = 10):
        if not self.importances:
            return []
        return list(self.importances.items())[:top_n]

    def generate_experimental_recommendations(self) -> str:
        lines = [
            "=" * 60,
            "EXPERIMENTAL DESIGN RECOMMENDATIONS",
            "=" * 60,
            "\n--- High-Impact Parameters to Vary ---",
        ]
        for param, imp in self.get_key_parameters(10):
            if isinstance(imp, dict):
                val = imp.get('mean', 0)
            else:
                val = imp
            lines.append(f"  * {param} (importance: {val:.4f})")
            lines.append("    -> Systematically vary in new batches")

        lines.append("\n--- Suggested Experimental Priorities ---")
        lines.append("""
1. RICE POLISH RATIO variations (40%, 50%, 60%, 70%)
   - Strongest mechanistic predictor of quality tier
   - Clear relationship with flavour complexity

2. FERMENTATION TEMPERATURE profiles
   - Test low-temp (8-12 C) vs standard (14-18 C)
   - Critical for aromatic ester development

3. FERMENTATION DURATION
   - Extended moromi (35-45 days) for premium styles
   - Document daily Brix/pH for trajectory modelling

4. YEAST STRAIN comparisons
   - K7 vs K9 vs K1801 with identical rice/process
   - Isolate yeast contribution to flavour
""")

        lines.append("--- Data Collection Priorities ---")
        lines.append("""
For future batches, prioritise recording:
  * Daily temperature and Brix readings (fermentation trajectory)
  * Complete water chemistry (hardness, pH, mineral profile)
  * Detailed timing of sandan-jikomi additions
  * Final chemical panel (ABV, SMV, acidity, amino acid)
  * Standardised sensory evaluation (WSET SAT framework)
""")
        return "\n".join(lines)

    def suggest_northern_virginia_optimization(self) -> str:
        return """
=== NORTHERN VIRGINIA MARKET OPTIMISATION ===

Based on typical American craft sake preferences:

1. SWEETNESS / DRYNESS (SMV Target)
   - US market tends toward slightly sweeter than Japan
   - Target SMV: 0 to +3 (balanced to slightly dry)
   - Avoid extreme dry (>+7) for broader appeal

2. AROMA PROFILE
   - Fruit-forward is well-received
   - K9 or K1801 yeasts for enhanced esters
   - Lower fermentation temp (10-12 C) for aromatics

3. RICE SELECTION
   - Calrose for cost-effective production
   - Yamada Nishiki for premium tier
   - Titan (local) for craft narrative appeal

4. QUALITY TIER POSITIONING
   - Lead with Junmai (pure rice) messaging
   - Premium range: 50-60% polish ratio
   - Table sake: 68-70% polish for volume

5. DISTINCTIVE ELEMENTS
   - Kimoto method for complexity (if production allows)
   - Local water story (Virginia springs)
   - Consider pottery ageing for limited releases
"""


# =====================================================================
# Comparison table & JSON export
# =====================================================================
def generate_model_comparison_table(
    results: Dict,
) -> pd.DataFrame:
    rows = []
    for name, result in results.items():
        cv_r2 = result.cv_scores.get('r2', [])
        cv_rmse = result.cv_scores.get('rmse', [])
        row = {
            'Model': name,
            'Train_R2': result.train_scores.get('r2'),
            'Train_RMSE': result.train_scores.get('rmse'),
            'CV_RMSE_Mean': float(np.mean(cv_rmse)) if cv_rmse else None,
            'CV_RMSE_Std': float(np.std(cv_rmse)) if cv_rmse else None,
        }
        if cv_r2:
            row['CV_R2_Mean'] = float(np.mean(cv_r2))
            row['CV_R2_Std'] = float(np.std(cv_r2))
        else:
            row['CV_R2_Mean'] = None
            row['CV_R2_Std'] = None
        rows.append(row)

    df = pd.DataFrame(rows)
    if 'CV_RMSE_Mean' in df.columns:
        df = df.sort_values('CV_RMSE_Mean', ascending=True)
    return df


def save_results_to_json(results: Dict, filepath: str):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32)):
            if np.isnan(obj):
                return None
            return float(obj)
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    with open(filepath, 'w') as f:
        json.dump(convert(results), f, indent=2)
