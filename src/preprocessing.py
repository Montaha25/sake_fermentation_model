"""
Data preprocessing for the Sake Fermentation Predictive Model.

Handles loading, cleaning, feature engineering, imputation, encoding,
and scaling.  Designed for small-n biological datasets where conservative
imputation and transparent missingness tracking are essential.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import warnings
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from . import config


class SakeDataPreprocessor:
    """
    Full preprocessing pipeline for sake fermentation data.

    Design considerations for small-n biological data:
    - Conservative imputation (median / mode)
    - Robust scaling (StandardScaler)
    - Transparent handling and reporting of missing data
    - Feature selection driven by domain knowledge and missingness
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.scaler = StandardScaler()
        self.onehot_encoder: Optional[OneHotEncoder] = None
        self.numeric_imputer = SimpleImputer(strategy='median')
        self.feature_names_: List[str] = []
        self._raw_feature_names: List[str] = []
        self._numeric_cols: List[str] = []
        self._cat_cols: List[str] = []
        self.target_name_: str = config.PRIMARY_TARGET
        self._is_fitted = False
        self.data_quality_report: Dict = {}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load_data(self, filepath: str) -> pd.DataFrame:
        if self.verbose:
            print(f"Loading data from: {filepath}")
        df = pd.read_csv(filepath, na_values=config.MISSING_VALUES,
                         keep_default_na=True)
        if self.verbose:
            print(f"  Loaded {len(df)} samples with {len(df.columns)} variables")
        return df

    # ------------------------------------------------------------------
    # Quality analysis
    # ------------------------------------------------------------------
    def analyze_data_quality(self, df: pd.DataFrame) -> Dict:
        report: Dict = {
            'n_samples': len(df),
            'n_features': len(df.columns),
            'missing_by_column': {},
            'column_types': {},
            'numeric_stats': {},
            'categorical_unique': {},
        }

        for col in df.columns:
            missing_count = int(df[col].isna().sum())
            missing_pct = round((missing_count / len(df)) * 100, 1)
            report['missing_by_column'][col] = {
                'count': missing_count, 'percent': missing_pct,
            }
            if df[col].dtype in ('int64', 'float64'):
                report['column_types'][col] = 'numeric'
                if missing_count < len(df):
                    report['numeric_stats'][col] = {
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                        'mean': float(df[col].mean()),
                        'std': float(df[col].std()),
                    }
            else:
                report['column_types'][col] = 'categorical'
                report['categorical_unique'][col] = int(df[col].nunique())

        report['high_missing_cols'] = [
            col for col, stats in report['missing_by_column'].items()
            if stats['percent'] > config.MAX_MISSING_PCT
        ]

        self.data_quality_report = report

        if self.verbose:
            print(f"\n=== Data Quality ===")
            print(f"Samples: {report['n_samples']}")
            print(f"Variables: {report['n_features']}")
            n_high = len(report['high_missing_cols'])
            print(f"High-missingness columns (>{config.MAX_MISSING_PCT}%): {n_high}")
            for col in report['high_missing_cols'][:5]:
                pct = report['missing_by_column'][col]['percent']
                print(f"  - {col}: {pct}% missing")

        return report

    # ------------------------------------------------------------------
    # Feature selection
    # ------------------------------------------------------------------
    def _select_features(self, df: pd.DataFrame) -> List[str]:
        all_features = (
            config.RICE_FEATURES
            + config.WATER_FEATURES
            + config.KOJI_FEATURES
            + config.FERMENTATION_FEATURES
            + config.ADDITION_FEATURES
            + config.CHEMISTRY_FEATURES
            + config.PROCESSING_FEATURES
            + config.LOW_CARDINALITY_CATEGORICALS
            + config.BINARY_FEATURES
            + config.ENGINEERED_FEATURE_NAMES
        )

        available = [f for f in all_features if f in df.columns]

        usable = []
        for feat in available:
            pct = df[feat].isna().sum() / len(df) * 100
            if pct <= config.MAX_MISSING_PCT:
                usable.append(feat)
            elif self.verbose:
                print(f"  Excluding {feat}: {pct:.0f}% missing")

        # Remove target-adjacent columns
        target_cols = list(config.TARGET_VARIABLES.values())
        usable = [f for f in usable if f not in target_cols]

        if self.verbose:
            print(f"  Selected {len(usable)} features for modeling")

        return usable

    # ------------------------------------------------------------------
    # Binary & categorical encoding
    # ------------------------------------------------------------------
    def _convert_binary_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in config.BINARY_FEATURES:
            if col in df.columns:
                df[col] = df[col].map(
                    {'Y': 1, 'N': 0, 'Yes': 1, 'No': 0,
                     'y': 1, 'n': 0, 1: 1, 0: 0}
                )
        return df

    def _onehot_encode(self, df: pd.DataFrame,
                       categorical_cols: List[str],
                       fit: bool = True) -> pd.DataFrame:
        """
        One-hot encode low-cardinality categoricals (drop_first to avoid
        multicollinearity).  With n=13, only categoricals having <=4 unique
        values are encoded; high-cardinality ones are excluded upstream.
        """
        if not categorical_cols:
            return df
        df = df.copy()
        cat_data = df[categorical_cols].fillna('__MISSING__').astype(str)
        for col in cat_data.columns:
            cat_data[col] = cat_data[col].str.strip()

        if fit:
            self.onehot_encoder = OneHotEncoder(
                drop='first', sparse_output=False,
                handle_unknown='ignore', dtype=int,
            )
            encoded = self.onehot_encoder.fit_transform(cat_data)
        else:
            encoded = self.onehot_encoder.transform(cat_data)

        encoded_names = list(
            self.onehot_encoder.get_feature_names_out(categorical_cols)
        )
        encoded_df = pd.DataFrame(
            encoded, columns=encoded_names, index=df.index,
        )
        df = df.drop(columns=categorical_cols)
        df = pd.concat([df, encoded_df], axis=1)
        return df

    # ------------------------------------------------------------------
    # Imputation & scaling
    # ------------------------------------------------------------------
    def _impute_missing(self, df: pd.DataFrame,
                        numeric_cols: List[str],
                        fit: bool = True) -> pd.DataFrame:
        df = df.copy()
        valid = [c for c in numeric_cols if c in df.columns]
        if valid:
            if fit:
                df[valid] = self.numeric_imputer.fit_transform(df[valid])
            else:
                df[valid] = self.numeric_imputer.transform(df[valid])
        return df

    def _scale_features(self, df: pd.DataFrame,
                        numeric_cols: List[str],
                        fit: bool = True) -> pd.DataFrame:
        df = df.copy()
        valid = [c for c in numeric_cols if c in df.columns]
        if valid:
            if fit:
                df[valid] = self.scaler.fit_transform(df[valid])
            else:
                df[valid] = self.scaler.transform(df[valid])
        return df

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------
    def fit_transform(self, df: pd.DataFrame,
                      target_col: Optional[str] = None
                      ) -> Tuple[pd.DataFrame, pd.Series]:
        if target_col is None:
            target_col = config.PRIMARY_TARGET
        self.target_name_ = target_col

        if self.verbose:
            print("\n=== Preprocessing Training Data ===")

        self.analyze_data_quality(df)

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")

        y = df[target_col].copy()

        self._raw_feature_names = self._select_features(df)
        X = df[self._raw_feature_names].copy()

        # Strip whitespace from all string columns
        for col in X.select_dtypes('object').columns:
            X[col] = X[col].str.strip()

        # Identify column roles
        self._cat_cols = [
            c for c in self._raw_feature_names
            if c in config.LOW_CARDINALITY_CATEGORICALS
        ]
        self._numeric_cols = [
            c for c in self._raw_feature_names
            if c not in config.LOW_CARDINALITY_CATEGORICALS
            and c not in config.BINARY_FEATURES
        ]

        X = self._convert_binary_features(X)
        X = self._onehot_encode(X, self._cat_cols, fit=True)

        # Store final feature names (after one-hot expansion)
        self.feature_names_ = list(X.columns)

        X = self._impute_missing(X, self._numeric_cols, fit=True)
        X = self._scale_features(X, self._numeric_cols, fit=True)

        valid_mask = ~y.isna()
        if (~valid_mask).any():
            n_drop = int((~valid_mask).sum())
            if self.verbose:
                print(f"  Dropping {n_drop} samples with missing target")
            X = X[valid_mask]
            y = y[valid_mask]

        self._is_fitted = True
        if self.verbose:
            print(f"  Final dataset: {len(X)} samples, {len(X.columns)} features")

        return X, y

    def transform(self, df: pd.DataFrame
                  ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform")
        if self.verbose:
            print("\n=== Preprocessing New Data ===")

        y = None
        if self.target_name_ in df.columns:
            y = df[self.target_name_].copy()

        missing_raw = set(self._raw_feature_names) - set(df.columns)
        if missing_raw:
            warnings.warn(f"Missing features in new data: {missing_raw}")

        available = [f for f in self._raw_feature_names if f in df.columns]
        X = df[available].copy()
        for feat in self._raw_feature_names:
            if feat not in X.columns:
                X[feat] = np.nan

        # Strip whitespace from string columns
        for col in X.select_dtypes('object').columns:
            X[col] = X[col].str.strip()

        X = self._convert_binary_features(X)
        X = self._onehot_encode(X, self._cat_cols, fit=False)

        # Align with training feature set
        X = X.reindex(columns=self.feature_names_, fill_value=0)

        X = self._impute_missing(X, self._numeric_cols, fit=False)
        X = self._scale_features(X, self._numeric_cols, fit=False)

        if self.verbose:
            print(f"  Transformed: {len(X)} samples, {len(X.columns)} features")
        return X, y

    def get_feature_names(self) -> List[str]:
        return self.feature_names_.copy()

    def get_data_quality_summary(self) -> str:
        if not self.data_quality_report:
            return "Data quality analysis not yet performed."
        rpt = self.data_quality_report
        lines = [
            f"Dataset: {rpt['n_samples']} samples, {rpt['n_features']} variables",
            f"High-missingness columns (>{config.MAX_MISSING_PCT}%): "
            f"{len(rpt['high_missing_cols'])}",
        ]
        issues = []
        for col in config.RICE_FEATURES + config.WATER_FEATURES:
            if col in rpt['missing_by_column']:
                pct = rpt['missing_by_column'][col]['percent']
                if pct > 30:
                    issues.append(f"  - {col}: {pct}% missing")
        if issues:
            lines.append("Key missing data concerns:")
            lines.extend(issues)
        return "\n".join(lines)


# =====================================================================
# Feature engineering (called on raw data before preprocessing)
# =====================================================================
def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features grounded in brewing science.

    Three categories:
    1. Domain ratios / deltas (koji ratio, temperature trajectory, pH change)
    2. Interaction terms (e.g., polish × duration, temp × duration)
    3. Mechanistic features (fermentation rate, thermal exposure)
    """
    df = df.copy()

    # --- domain ratios & deltas ---
    if 'Koji_Weight_kg' in df.columns and 'Rice_Weight_kg' in df.columns:
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = df['Koji_Weight_kg'] / df['Rice_Weight_kg']
            df['koji_to_rice_ratio'] = ratio.replace(
                [np.inf, -np.inf], np.nan
            )

    if {'Peak_Temperature_C', 'Initial_Temperature_C'} <= set(df.columns):
        df['temp_range'] = (
            df['Peak_Temperature_C'] - df['Initial_Temperature_C']
        )

    if {'Peak_Temperature_C', 'Final_Temperature_C'} <= set(df.columns):
        df['temp_drop'] = (
            df['Peak_Temperature_C'] - df['Final_Temperature_C']
        )

    if {'Moto_Duration_Days', 'Moromi_Duration_Days'} <= set(df.columns):
        df['total_fermentation_days'] = (
            df['Moto_Duration_Days'] + df['Moromi_Duration_Days']
        )

    if {'Final_pH', 'Initial_pH'} <= set(df.columns):
        df['ph_change'] = df['Final_pH'] - df['Initial_pH']

    if {'Initial_pH', 'Lowest_pH'} <= set(df.columns):
        df['ph_drop'] = df['Initial_pH'] - df['Lowest_pH']

    if {'Peak_Brix', 'Final_Brix'} <= set(df.columns):
        df['sugar_consumed'] = df['Peak_Brix'] - df['Final_Brix']

    if {'Final_Acidity_mL', 'Initial_Acidity_mL'} <= set(df.columns):
        df['acidity_increase'] = (
            df['Final_Acidity_mL'] - df['Initial_Acidity_mL']
        )

    if {'Fermentation_Vessel_Volume_L', 'Rice_Weight_kg'} <= set(df.columns):
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = df['Fermentation_Vessel_Volume_L'] / df['Rice_Weight_kg']
            df['volume_to_rice_ratio'] = ratio.replace(
                [np.inf, -np.inf], np.nan
            )

    # --- interaction terms (domain-informed) ---
    for col_a, col_b in config.INTERACTION_FEATURES:
        if col_a in df.columns and col_b in df.columns:
            name = f"{_short(col_a)}_x_{_short(col_b)}"
            df[name] = df[col_a] * df[col_b]

    # --- mechanistic features ---
    if 'sugar_consumed' in df.columns and 'Duration_Days' in df.columns:
        with np.errstate(divide='ignore', invalid='ignore'):
            rate = df['sugar_consumed'] / df['Duration_Days']
            df['fermentation_rate'] = rate.replace(
                [np.inf, -np.inf], np.nan
            )

    if {'Peak_Temperature_C', 'Moromi_Duration_Days'} <= set(df.columns):
        df['thermal_exposure'] = (
            df['Peak_Temperature_C'] * df['Moromi_Duration_Days']
        )

    return df


def _short(col_name: str) -> str:
    """Produce a compact name for interaction-term columns."""
    mapping = {
        'Rice_Polish_Ratio': 'polish',
        'Duration_Days': 'duration',
        'Peak_Temperature_C': 'temp',
        'Koji_Incubation_Temp_C': 'koji_temp',
        'Koji_Incubation_Hours': 'koji_hours',
    }
    return mapping.get(col_name, col_name.lower().replace('_', ''))
