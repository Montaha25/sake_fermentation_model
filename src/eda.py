"""
Exploratory Data Analysis module for the Sake Fermentation dataset.

Generates a comprehensive text report and (optionally) matplotlib
visualisations covering:
  - Dataset overview and variable types
  - Missing-data analysis
  - Target-variable distribution
  - Numeric and categorical feature summaries
  - Correlation analysis (feature-target and feature-feature)
  - Data-quality flags
  - Modelling recommendations
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional

from . import config

# Optional plotting backend - gracefully degrade if not installed
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False


class SakeEDA:
    """Run a full EDA on a sake fermentation DataFrame."""

    def __init__(self, df: pd.DataFrame, target_col: str,
                 verbose: bool = True):
        self.df = df.copy()
        self.target = target_col
        self.verbose = verbose
        self._lines: List[str] = []

    # ==================================================================
    # Public API
    # ==================================================================
    def run_full_eda(self, output_dir: str) -> str:
        """Execute all analyses, write report & plots, return report text."""
        out = Path(output_dir)
        (out / 'reports').mkdir(parents=True, exist_ok=True)
        (out / 'eda').mkdir(parents=True, exist_ok=True)

        self._header()
        self._data_overview()
        self._missing_data_analysis()
        self._target_analysis()
        self._numeric_feature_analysis()
        self._categorical_feature_analysis()
        self._correlation_analysis()
        self._data_quality_flags()
        self._modelling_recommendations()
        self._footer()

        report = "\n".join(self._lines)
        report_path = out / 'reports' / 'eda_report.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        if self.verbose:
            print(report)

        if HAS_PLOTTING:
            self._generate_plots(out / 'eda')

        return report

    # ==================================================================
    # Report sections
    # ==================================================================
    def _header(self):
        self._lines.append("=" * 70)
        self._lines.append(
            "EXPLORATORY DATA ANALYSIS - Sake Fermentation Dataset"
        )
        self._lines.append("=" * 70)

    def _footer(self):
        self._lines.append("\n" + "=" * 70)
        self._lines.append("END OF EDA REPORT")
        self._lines.append("=" * 70)

    # ----- 1. overview ------------------------------------------------
    def _data_overview(self):
        df = self.df
        self._section("1. DATASET OVERVIEW")
        self._lines.append(f"Specimens (rows):  {len(df)}")
        self._lines.append(f"Variables (cols):  {len(df.columns)}")

        n_num = df.select_dtypes('number').shape[1]
        n_cat = df.select_dtypes('object').shape[1]
        self._lines.append(f"Numeric columns:  {n_num}")
        self._lines.append(f"Categorical/text: {n_cat}")

        if 'Batch_ID' in df.columns:
            ids = df['Batch_ID'].tolist()
            self._lines.append(f"Batch IDs: {', '.join(str(i) for i in ids)}")

        targets_present = [
            v for v in config.TARGET_VARIABLES.values() if v in df.columns
        ]
        self._lines.append(
            f"Target variables present: {len(targets_present)}"
        )
        for t in targets_present:
            n_valid = int(df[t].notna().sum())
            self._lines.append(f"  - {t} ({n_valid}/{len(df)} non-null)")

    # ----- 2. missing data -------------------------------------------
    def _missing_data_analysis(self):
        df = self.df
        self._section("2. MISSING DATA ANALYSIS")

        missing = (
            df.isna().sum()
            .rename('count')
            .to_frame()
            .assign(percent=lambda x: (x['count'] / len(df) * 100).round(1))
            .sort_values('percent', ascending=False)
        )

        n_complete = int((missing['count'] == 0).sum())
        n_partial = int(
            ((missing['count'] > 0) & (missing['percent'] <= 50)).sum()
        )
        n_high = int((missing['percent'] > 50).sum())

        self._lines.append(f"Fully observed columns:   {n_complete}")
        self._lines.append(f"Partially missing (<=50%): {n_partial}")
        self._lines.append(f"High missingness (>50%):  {n_high}")

        if n_high:
            self._lines.append("\nHigh-missingness columns:")
            for col in missing[missing['percent'] > 50].index:
                pct = missing.loc[col, 'percent']
                self._lines.append(f"  - {col}: {pct}%")

        # Missingness by feature group
        self._lines.append("\nMissingness by feature group:")
        groups = {
            'Rice': config.RICE_FEATURES,
            'Water': config.WATER_FEATURES,
            'Koji': config.KOJI_FEATURES,
            'Fermentation': config.FERMENTATION_FEATURES,
            'Additions': config.ADDITION_FEATURES,
            'Chemistry': config.CHEMISTRY_FEATURES,
            'Processing': config.PROCESSING_FEATURES,
        }
        for gname, cols in groups.items():
            present = [c for c in cols if c in df.columns]
            if not present:
                continue
            avg_miss = df[present].isna().mean().mean() * 100
            self._lines.append(f"  {gname:15s}: {avg_miss:5.1f}% avg missing")

    # ----- 3. target --------------------------------------------------
    def _target_analysis(self):
        df = self.df
        self._section(f"3. TARGET VARIABLE: {self.target}")

        if self.target not in df.columns:
            self._lines.append("  Target column not found in dataset.")
            return

        y = df[self.target].dropna()
        self._lines.append(f"Valid values: {len(y)} / {len(df)}")
        self._lines.append(f"Range:  {y.min():.1f} - {y.max():.1f}")
        self._lines.append(f"Mean:   {y.mean():.2f}")
        self._lines.append(f"Median: {y.median():.1f}")
        self._lines.append(f"Std:    {y.std():.2f}")

        # Quality-tier breakdown
        tiers = pd.cut(
            y,
            bins=[0, 35, 40, 45, 100],
            labels=['Below-standard (<35)', 'Standard (35-40)',
                    'Premium (40-45)', 'Super-premium (>45)'],
        )
        self._lines.append("\nQuality-tier distribution:")
        for tier, cnt in tiers.value_counts().items():
            self._lines.append(f"  {tier}: {cnt}")

    # ----- 4. numeric features ----------------------------------------
    def _numeric_feature_analysis(self):
        df = self.df
        self._section("4. NUMERIC FEATURE SUMMARY")

        process_num = (
            config.RICE_FEATURES + config.WATER_FEATURES
            + config.KOJI_FEATURES + config.FERMENTATION_FEATURES
            + config.ADDITION_FEATURES + config.CHEMISTRY_FEATURES
            + config.PROCESSING_FEATURES
        )
        cols = [c for c in process_num if c in df.columns
                and df[c].dtype in ('int64', 'float64')]
        if not cols:
            self._lines.append("  No numeric process features found.")
            return

        stats = df[cols].describe().T[['count', 'mean', 'std', 'min', 'max']]
        stats['missing%'] = (
            (len(df) - stats['count']) / len(df) * 100
        ).round(1)
        self._lines.append(
            stats.to_string(float_format=lambda x: f"{x:>10.2f}")
        )

        # Flag extreme-range features (lab vs production scale)
        self._lines.append("\nScale heterogeneity flags:")
        for c in cols:
            vals = df[c].dropna()
            if len(vals) < 2:
                continue
            ratio = vals.max() / vals.min() if vals.min() != 0 else np.inf
            if ratio > 50:
                self._lines.append(
                    f"  {c}: max/min ratio = {ratio:.0f} "
                    f"(range {vals.min():.2g} - {vals.max():.2g})"
                )

    # ----- 5. categorical features ------------------------------------
    def _categorical_feature_analysis(self):
        df = self.df
        self._section("5. CATEGORICAL FEATURE SUMMARY")

        all_cats = (config.LOW_CARDINALITY_CATEGORICALS
                    + config.HIGH_CARDINALITY_CATEGORICALS
                    + config.BINARY_FEATURES)
        cats = [c for c in all_cats if c in df.columns]
        if not cats:
            self._lines.append("  No categorical process features found.")
            return

        for c in cats:
            vc = df[c].value_counts(dropna=False)
            n_unique = int(df[c].nunique())
            n_miss = int(df[c].isna().sum())
            self._lines.append(f"\n  {c}  (unique={n_unique}, NA={n_miss})")
            for val, cnt in vc.head(6).items():
                label = val if pd.notna(val) else '<NA>'
                self._lines.append(f"    {label}: {cnt}")

    # ----- 6. correlations --------------------------------------------
    def _correlation_analysis(self):
        df = self.df
        self._section("6. CORRELATION ANALYSIS")

        if self.target not in df.columns:
            self._lines.append("  Cannot compute - target column missing.")
            return

        num_cols = df.select_dtypes('number').columns.tolist()
        if self.target in num_cols:
            corrs = (
                df[num_cols]
                .corr()[self.target]
                .drop(self.target, errors='ignore')
                .dropna()
                .abs()
                .sort_values(ascending=False)
            )

            self._lines.append(
                f"\nTop correlations with {self.target} (|r|):"
            )
            for feat, r in corrs.head(15).items():
                sign = '+' if df[[feat, self.target]].corr().iloc[0, 1] > 0 else '-'
                self._lines.append(f"  {sign} {feat}: {r:.3f}")

            # Multicollinearity
            self._lines.append("\nHigh feature-feature correlations (|r| > 0.85):")
            corr_mat = df[num_cols].corr().abs()
            pairs_seen = set()
            for i in range(len(corr_mat)):
                for j in range(i + 1, len(corr_mat)):
                    r = corr_mat.iloc[i, j]
                    if r > 0.85:
                        a, b = corr_mat.index[i], corr_mat.columns[j]
                        key = tuple(sorted([a, b]))
                        if key not in pairs_seen:
                            pairs_seen.add(key)
                            self._lines.append(f"  {a}  <->  {b}: {r:.3f}")

    # ----- 7. quality flags -------------------------------------------
    def _data_quality_flags(self):
        df = self.df
        self._section("7. DATA QUALITY FLAGS")

        # constant / near-constant features
        num = df.select_dtypes('number')
        const = [c for c in num.columns if num[c].nunique() <= 1]
        if const:
            self._lines.append(f"Constant numeric columns: {const}")

        near_const = [
            c for c in num.columns
            if 1 < num[c].nunique() <= 2 and c not in const
        ]
        if near_const:
            self._lines.append(
                f"Near-constant numeric columns (<=2 unique): {near_const}"
            )

        # Scale issues
        if 'Rice_Weight_kg' in df.columns:
            weights = df['Rice_Weight_kg'].dropna()
            if weights.min() < 0.1 and weights.max() > 5:
                self._lines.append(
                    "WARNING: Rice_Weight_kg spans laboratory (< 1 kg) "
                    "to production (> 5 kg) scales. Consider scale "
                    "normalisation or a scale indicator feature."
                )

        if 'Fermentation_Vessel_Volume_L' in df.columns:
            vols = df['Fermentation_Vessel_Volume_L'].dropna()
            if vols.min() < 1 and vols.max() > 20:
                self._lines.append(
                    "WARNING: Vessel volumes range from micro (<1 L) "
                    "to pilot (>20 L). Batch-size effects may confound "
                    "quality predictions."
                )

        # Yeast pitch rate stored as string scientific notation
        if 'Yeast_Pitch_Rate_cells_mL' in df.columns:
            col = df['Yeast_Pitch_Rate_cells_mL']
            if col.dtype == object:
                self._lines.append(
                    "NOTE: Yeast_Pitch_Rate_cells_mL stored as text "
                    "(e.g. '1.00E+08'). Needs numeric conversion."
                )

    # ----- 8. recommendations ----------------------------------------
    def _modelling_recommendations(self):
        self._section("8. MODELLING RECOMMENDATIONS")
        n = len(self.df)
        self._lines.append(f"""
Based on this EDA (n={n}):

  1. FEATURE SELECTION
     - Exclude sensory / tasting features to prevent target leakage
       (WSET component scores, texture, flavor flags are all measured
        during the same evaluation as the target).
     - Drop columns with >{config.MAX_MISSING_PCT}% missingness.
     - Retain domain-meaningful engineered features (ratios, deltas,
       interaction terms, mechanistic features).

  2. MODELLING APPROACH
     - Ridge / Elastic Net as stable baselines with strong regularisation.
     - Gaussian Process Regression for principled uncertainty estimates.
     - Conservative tree ensembles (shallow depth, high min-leaf).
     - LOOCV for unbiased generalisation estimates at n={n}.

  3. UNCERTAINTY
     - Every prediction should carry a prediction interval.
     - GPR posterior variance is the principled choice for small n.
     - LOOCV residual-based t-intervals as a fallback.

  4. DATA COLLECTION PRIORITIES
     - Daily fermentation trajectory data (temp, Brix, pH) for future
       time-series modelling.
     - Complete water chemistry for every batch.
     - Standardised sensory evaluation protocol.
     - Production-scale indicator to model batch-size effects.
""")

    # ==================================================================
    # Plotting
    # ==================================================================
    def _generate_plots(self, plot_dir: Path):
        if not HAS_PLOTTING:
            return

        sns.set_style('whitegrid')
        df = self.df

        self._plot_missing_data(df, plot_dir)
        self._plot_target_distribution(df, plot_dir)
        self._plot_correlation_heatmap(df, plot_dir)
        self._plot_feature_target_scatter(df, plot_dir)
        self._plot_categorical_boxplots(df, plot_dir)

        if self.verbose:
            print(f"\nEDA plots saved to: {plot_dir}")

    def _plot_missing_data(self, df, plot_dir):
        process_cols = (
            config.RICE_FEATURES + config.WATER_FEATURES
            + config.KOJI_FEATURES + config.FERMENTATION_FEATURES
            + config.ADDITION_FEATURES + config.CHEMISTRY_FEATURES
            + config.PROCESSING_FEATURES
        )
        cols = [c for c in process_cols if c in df.columns]
        miss_pct = (df[cols].isna().mean() * 100).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(8, max(4, len(cols) * 0.3)))
        colors = ['#e74c3c' if v > 50 else '#f39c12' if v > 20 else '#2ecc71'
                  for v in miss_pct.values]
        miss_pct.plot.barh(ax=ax, color=colors)
        ax.set_xlabel('% Missing')
        ax.set_title('Missing Data by Process Feature')
        ax.axvline(x=50, color='red', linestyle='--', alpha=0.5, label='50% threshold')
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / 'missing_data.png', dpi=config.FIGURE_DPI)
        plt.close(fig)

    def _plot_target_distribution(self, df, plot_dir):
        if self.target not in df.columns:
            return
        y = df[self.target].dropna()

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(y, bins=8, color='#3498db', edgecolor='white', alpha=0.8)
        axes[0].set_xlabel(self.target)
        axes[0].set_ylabel('Count')
        axes[0].set_title('Distribution')
        for val in y:
            axes[0].axvline(val, color='gray', alpha=0.3, linewidth=0.8)

        axes[1].boxplot(y, vert=True)
        axes[1].set_ylabel(self.target)
        axes[1].set_title('Box Plot')

        fig.suptitle(f'Target Variable: {self.target}', fontsize=13)
        fig.tight_layout()
        fig.savefig(plot_dir / 'target_distribution.png', dpi=config.FIGURE_DPI)
        plt.close(fig)

    def _plot_correlation_heatmap(self, df, plot_dir):
        process_num = (
            config.RICE_FEATURES + config.WATER_FEATURES
            + config.KOJI_FEATURES + config.FERMENTATION_FEATURES
            + config.CHEMISTRY_FEATURES + config.PROCESSING_FEATURES
        )
        cols = [c for c in process_num if c in df.columns
                and df[c].dtype in ('int64', 'float64')]
        if self.target in df.columns:
            cols = [self.target] + [c for c in cols if c != self.target]

        if len(cols) < 3:
            return

        corr = df[cols].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, ax=ax, square=True,
                    linewidths=0.5, cbar_kws={'shrink': 0.8})
        ax.set_title('Feature Correlation Heatmap')
        fig.tight_layout()
        fig.savefig(plot_dir / 'correlation_heatmap.png', dpi=config.FIGURE_DPI)
        plt.close(fig)

    def _plot_feature_target_scatter(self, df, plot_dir):
        if self.target not in df.columns:
            return
        num_cols = df.select_dtypes('number').columns.tolist()
        if self.target not in num_cols:
            return

        corrs = (
            df[num_cols].corr()[self.target]
            .drop(self.target, errors='ignore')
            .dropna().abs().sort_values(ascending=False)
        )
        top = corrs.head(6).index.tolist()
        if not top:
            return

        n = len(top)
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = np.array(axes).flatten()
        for i, feat in enumerate(top):
            ax = axes[i]
            valid = df[[feat, self.target]].dropna()
            ax.scatter(valid[feat], valid[self.target],
                       c='#3498db', edgecolors='white', s=60, alpha=0.8)
            r = valid[feat].corr(valid[self.target])
            ax.set_xlabel(feat, fontsize=9)
            ax.set_ylabel(self.target, fontsize=9)
            ax.set_title(f'r = {r:.2f}', fontsize=10)
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        fig.suptitle(f'Top Features vs {self.target}', fontsize=13)
        fig.tight_layout()
        fig.savefig(plot_dir / 'feature_target_scatter.png',
                    dpi=config.FIGURE_DPI)
        plt.close(fig)

    def _plot_categorical_boxplots(self, df, plot_dir):
        if self.target not in df.columns:
            return
        all_cats = (config.LOW_CARDINALITY_CATEGORICALS
                    + config.HIGH_CARDINALITY_CATEGORICALS
                    + config.BINARY_FEATURES)
        cats = [c for c in all_cats
                if c in df.columns and df[c].nunique() <= 8]
        if not cats:
            return

        n = min(4, len(cats))
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
        if n == 1:
            axes = [axes]
        for i, cat in enumerate(cats[:n]):
            valid = df[[cat, self.target]].dropna()
            valid.boxplot(column=self.target, by=cat, ax=axes[i])
            axes[i].set_title(cat, fontsize=10)
            axes[i].set_xlabel('')
            axes[i].tick_params(axis='x', rotation=45)
        fig.suptitle(f'Categorical Features vs {self.target}', fontsize=13)
        fig.tight_layout()
        fig.savefig(plot_dir / 'categorical_boxplots.png',
                    dpi=config.FIGURE_DPI)
        plt.close(fig)

    # ==================================================================
    # Helpers
    # ==================================================================
    def _section(self, title: str):
        self._lines.append(f"\n{'-' * 70}")
        self._lines.append(title)
        self._lines.append('-' * 70)
