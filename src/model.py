"""
Model training and evaluation for the Sake Fermentation Predictive Model.

Implements five baselines appropriate for small-n biological data:
  Ridge, Elastic Net, Random Forest, Gradient Boosting,
  and Gaussian Process Regression (GPR).

GPR provides principled, closed-form uncertainty estimates and is the
recommended model when calibrated prediction intervals are needed.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import warnings
import joblib
from pathlib import Path

from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel, Matern, WhiteKernel,
)
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone
from sklearn.inspection import permutation_importance as sklearn_perm_imp
from scipy.stats import t as t_dist

from . import config


# =====================================================================
# Data containers
# =====================================================================
@dataclass
class ModelResult:
    """Container for a single model's training and CV results."""
    model_name: str
    model_object: Any
    train_scores: Dict[str, float]
    cv_scores: Dict[str, List[float]]
    feature_importances: Optional[Dict[str, float]] = None
    predictions: Optional[np.ndarray] = None
    prediction_intervals: Optional[Tuple[np.ndarray, np.ndarray]] = None
    cv_residuals: Optional[List[float]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"=== {self.model_name} ==="]
        r2 = self.train_scores.get('r2', float('nan'))
        rmse = self.train_scores.get('rmse', float('nan'))
        lines.append(f"Training R2:  {r2:.3f}")
        lines.append(f"Training RMSE: {rmse:.3f}")
        cv_rmse = self.cv_scores.get('rmse', [])
        if cv_rmse:
            lines.append(
                f"CV RMSE:      {np.mean(cv_rmse):.3f} "
                f"(+/-{np.std(cv_rmse):.3f})"
            )
        return "\n".join(lines)


# =====================================================================
# Trainer
# =====================================================================
class SakeModelTrainer:
    """
    Train and evaluate regression models for sake fermentation prediction.

    Design philosophy for small-n biological data:
      1. Strong regularisation to prevent memorisation
      2. Simple models with few effective parameters
      3. LOOCV for honest generalisation estimates (n <= 20)
      4. Principled uncertainty via GPR posterior or t-interval on
         LOOCV residuals
      5. Permutation importance for interpretability
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, ModelResult] = {}
        self.best_model_name: Optional[str] = None
        self._is_fitted = False
        self._X_train: Optional[np.ndarray] = None
        self._y_train: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # CV strategy
    # ------------------------------------------------------------------
    def _get_cv_strategy(self, n_samples: int):
        if n_samples <= 20:
            if self.verbose:
                print(f"  Using Leave-One-Out CV (n={n_samples})")
            return LeaveOneOut()
        n_splits = min(config.CV_CONFIG['n_splits'], n_samples // 3)
        if self.verbose:
            print(f"  Using {n_splits}-fold CV")
        return KFold(
            n_splits=n_splits,
            shuffle=config.CV_CONFIG['shuffle'],
            random_state=config.CV_CONFIG['random_state'],
        )

    # ------------------------------------------------------------------
    # Model factory
    # ------------------------------------------------------------------
    def _create_models(self) -> Dict[str, Any]:
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(
                length_scale=1.0,
                length_scale_bounds=(1e-2, 1e2),
                nu=2.5,
            )
            + WhiteKernel(
                noise_level=1.0,
                noise_level_bounds=(1e-5, 1e1),
            )
        )
        gp_cfg = config.MODEL_CONFIG['gaussian_process']

        return {
            'ridge': Ridge(**config.MODEL_CONFIG['ridge']),
            'elastic_net': ElasticNet(**config.MODEL_CONFIG['elastic_net']),
            'random_forest': RandomForestRegressor(
                **config.MODEL_CONFIG['random_forest']
            ),
            'gradient_boosting': GradientBoostingRegressor(
                **config.MODEL_CONFIG['gradient_boosting']
            ),
            'gaussian_process': GaussianProcessRegressor(
                kernel=kernel,
                alpha=gp_cfg['alpha'],
                n_restarts_optimizer=gp_cfg['n_restarts_optimizer'],
                random_state=gp_cfg['random_state'],
                normalize_y=True,
            ),
        }

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _calculate_metrics(y_true: np.ndarray,
                           y_pred: np.ndarray) -> Dict[str, float]:
        if len(y_true) < 2:
            return {'rmse': np.nan, 'mae': np.nan, 'r2': np.nan}
        metrics = {
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'r2': float(r2_score(y_true, y_pred)),
        }
        mask = y_true != 0
        if mask.any():
            metrics['mape'] = float(
                np.mean(
                    np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
                ) * 100
            )
        else:
            metrics['mape'] = np.nan
        return metrics

    @staticmethod
    def _get_feature_importances(
        model: Any, feature_names: List[str]
    ) -> Optional[Dict[str, float]]:
        raw = None
        if hasattr(model, 'feature_importances_'):
            raw = dict(zip(feature_names, model.feature_importances_))
        elif hasattr(model, 'coef_'):
            raw = dict(zip(feature_names, np.abs(model.coef_)))
        if raw:
            raw = dict(sorted(raw.items(), key=lambda x: x[1], reverse=True))
        return raw

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------
    def _cross_validate_model(self, model, X, y, cv):
        cv_results: Dict[str, list] = {
            'r2': [], 'rmse': [], 'mae': [], 'residuals': [],
        }
        for train_idx, val_idx in cv.split(X):
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y[train_idx], y[val_idx]

            m = clone(model)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X_tr, y_tr)

            y_pred = m.predict(X_va)

            if len(y_va) == 1:                         # LOOCV fold
                res = float(y_va[0] - y_pred[0])
                cv_results['rmse'].append(abs(res))
                cv_results['mae'].append(abs(res))
                cv_results['residuals'].append(res)
            else:
                cv_results['rmse'].append(
                    float(np.sqrt(mean_squared_error(y_va, y_pred)))
                )
                cv_results['mae'].append(
                    float(mean_absolute_error(y_va, y_pred))
                )
                cv_results['r2'].append(float(r2_score(y_va, y_pred)))
                cv_results['residuals'].extend(
                    (y_va - y_pred).tolist()
                )
        return cv_results

    # ------------------------------------------------------------------
    # Training entry point
    # ------------------------------------------------------------------
    def train_all_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, ModelResult]:
        if self.verbose:
            print(f"\n=== Training Models (n={len(X)}, p={X.shape[1]}) ===")

        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y
        self._X_train = X_np
        self._y_train = y_np

        if feature_names is None:
            if isinstance(X, pd.DataFrame):
                feature_names = list(X.columns)
            else:
                feature_names = [f"f{i}" for i in range(X.shape[1])]

        cv = self._get_cv_strategy(len(X))
        self.models = self._create_models()

        for name, model in self.models.items():
            if self.verbose:
                print(f"\nTraining {name}...")

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_np, y_np)

            y_train_pred = model.predict(X_np)
            train_metrics = self._calculate_metrics(y_np, y_train_pred)
            cv_scores = self._cross_validate_model(model, X_np, y_np, cv)
            importances = self._get_feature_importances(model, feature_names)

            result = ModelResult(
                model_name=name,
                model_object=model,
                train_scores=train_metrics,
                cv_scores=cv_scores,
                feature_importances=importances,
                predictions=y_train_pred,
                cv_residuals=cv_scores.get('residuals', []),
            )
            self.results[name] = result
            if self.verbose:
                print(result.summary())

        self._select_best_model()
        self._is_fitted = True
        return self.results

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------
    def _select_best_model(self):
        best_rmse = float('inf')
        for name, result in self.results.items():
            cv_rmse = np.mean(
                result.cv_scores.get('rmse', [float('inf')])
            )
            if cv_rmse < best_rmse:
                best_rmse = cv_rmse
                self.best_model_name = name
        if self.verbose and self.best_model_name:
            print(
                f"\n*** Best Model: {self.best_model_name} "
                f"(CV RMSE: {best_rmse:.3f}) ***"
            )

    def get_best_model(self) -> Tuple[str, Any]:
        if not self._is_fitted:
            raise RuntimeError("Models must be trained first")
        return self.best_model_name, self.models[self.best_model_name]

    # ------------------------------------------------------------------
    # Uncertainty quantification
    # ------------------------------------------------------------------
    def predict_with_uncertainty(
        self,
        X: pd.DataFrame,
        model_name: Optional[str] = None,
        confidence: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predictions with principled prediction intervals.

        * GPR: uses the model's posterior standard deviation.
        * Other models: uses the empirical standard deviation of LOOCV
          residuals and a t-distribution critical value (appropriate
          for small n).
        """
        if not self._is_fitted:
            raise RuntimeError("Models must be trained first")
        if model_name is None:
            model_name = self.best_model_name
        model = self.models[model_name]
        X_np = X.values if isinstance(X, pd.DataFrame) else X

        if model_name == 'gaussian_process':
            preds, std = model.predict(X_np, return_std=True)
        else:
            preds = model.predict(X_np)
            residuals = self.results[model_name].cv_residuals
            if residuals and len(residuals) > 1:
                std = np.full(len(preds), np.std(residuals))
            else:
                std = np.full(
                    len(preds),
                    self.results[model_name].train_scores.get('rmse', 1.0),
                )

        n = len(self._y_train) if self._y_train is not None else 13
        t_crit = float(t_dist.ppf((1 + confidence) / 2, df=max(n - 1, 1)))
        lower = preds - t_crit * std
        upper = preds + t_crit * std

        return preds, lower, upper

    # ------------------------------------------------------------------
    # Permutation importance
    # ------------------------------------------------------------------
    def compute_permutation_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_name: Optional[str] = None,
        feature_names: Optional[List[str]] = None,
        n_repeats: int = 30,
    ) -> Dict[str, Dict[str, float]]:
        """
        Permutation-based feature importance.

        Measures the decrease in model score when each feature is
        randomly shuffled.  More reliable than coefficient magnitude
        for non-linear models and robust to correlated features.
        """
        if model_name is None:
            model_name = self.best_model_name
        model = self.models[model_name]
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        y_np = y.values if isinstance(y, pd.Series) else y

        if feature_names is None:
            if isinstance(X, pd.DataFrame):
                feature_names = list(X.columns)
            else:
                feature_names = [f"f{i}" for i in range(X.shape[1])]

        result = sklearn_perm_imp(
            model, X_np, y_np,
            n_repeats=n_repeats,
            random_state=config.RANDOM_SEED,
            scoring='neg_mean_squared_error',
        )

        imp: Dict[str, Dict[str, float]] = {}
        for i, feat in enumerate(feature_names):
            imp[feat] = {
                'mean': float(result.importances_mean[i]),
                'std': float(result.importances_std[i]),
            }
        imp = dict(sorted(imp.items(), key=lambda x: x[1]['mean'],
                          reverse=True))
        return imp

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------
    def get_feature_importance_report(
        self, model_name: Optional[str] = None, top_n: int = 15
    ) -> str:
        if model_name is None:
            model_name = self.best_model_name
        result = self.results.get(model_name)
        if not result or not result.feature_importances:
            return "Feature importances not available for this model"
        lines = [f"=== Feature Importance ({model_name}) ==="]
        for i, (feat, imp) in enumerate(
            list(result.feature_importances.items())[:top_n]
        ):
            lines.append(f"  {i+1}. {feat}: {imp:.4f}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_models(self, output_dir: str):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, model in self.models.items():
            fp = out / f"{name}_model.joblib"
            joblib.dump(model, fp)
            if self.verbose:
                print(f"Saved {name} to {fp}")

    @staticmethod
    def load_model(filepath: str):
        return joblib.load(filepath)


# =====================================================================
# Ensemble helper (optional - not used in default pipeline)
# =====================================================================
class EnsemblePredictor:
    """Average predictions across multiple fitted models."""

    def __init__(self, models: Dict[str, Any],
                 weights: Optional[Dict[str, float]] = None):
        self.models = models
        if weights is None:
            self.weights = {n: 1.0 / len(models) for n in models}
        else:
            total = sum(weights.values())
            self.weights = {n: w / total for n, w in weights.items()}

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.sum(
            [m.predict(X) * self.weights[n]
             for n, m in self.models.items()],
            axis=0,
        )

    def predict_with_disagreement(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        all_preds = np.array(
            [m.predict(X) for m in self.models.values()]
        )
        return np.mean(all_preds, axis=0), np.std(all_preds, axis=0)


# =====================================================================
# Generalisation gap
# =====================================================================
def calculate_generalization_gap(
    train_metrics: Dict,
    cv_metrics: Dict,
) -> Dict:
    """
    Quantify the gap between training and CV performance.

    Uses the RMSE ratio as the primary indicator because LOOCV with
    single-sample folds cannot compute per-fold R-squared.
    """
    gaps: Dict[str, Any] = {}

    # R-squared gap (may be unavailable under LOOCV)
    train_r2 = train_metrics.get('r2', 0)
    cv_r2_vals = cv_metrics.get('r2', [])
    if cv_r2_vals and len(cv_r2_vals) > 0:
        cv_r2_mean = float(np.mean(cv_r2_vals))
        if not np.isnan(cv_r2_mean):
            gaps['r2_gap'] = train_r2 - cv_r2_mean
            gaps['cv_r2'] = cv_r2_mean
        else:
            gaps['r2_gap'] = None
            gaps['cv_r2'] = None
    else:
        gaps['r2_gap'] = None
        gaps['cv_r2'] = None

    # RMSE gap (always available)
    train_rmse = train_metrics.get('rmse', 0)
    cv_rmse_vals = cv_metrics.get('rmse', [])
    cv_rmse = float(np.mean(cv_rmse_vals)) if cv_rmse_vals else 0.0
    gaps['train_rmse'] = train_rmse
    gaps['cv_rmse'] = cv_rmse

    if train_rmse > 0:
        gaps['rmse_ratio'] = cv_rmse / train_rmse
        gaps['rmse_increase_pct'] = (
            (cv_rmse - train_rmse) / train_rmse
        ) * 100
    else:
        gaps['rmse_ratio'] = 1.0
        gaps['rmse_increase_pct'] = 0.0

    # Interpretation - RMSE ratio is the robust indicator
    rmse_ratio = gaps['rmse_ratio']
    r2_gap = gaps['r2_gap']

    if rmse_ratio > 5 or (r2_gap is not None and r2_gap > 0.3):
        gaps['interpretation'] = (
            "HIGH overfitting risk - large gap between training "
            "and cross-validation performance"
        )
        gaps['severity'] = 'high'
    elif rmse_ratio > 2.5 or (r2_gap is not None and r2_gap > 0.15):
        gaps['interpretation'] = (
            "MODERATE overfitting risk - notable gap between "
            "training and cross-validation"
        )
        gaps['severity'] = 'moderate'
    else:
        gaps['interpretation'] = (
            "LOW overfitting risk - training and CV performance "
            "are comparable"
        )
        gaps['severity'] = 'low'

    return gaps
