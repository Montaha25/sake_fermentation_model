"""
Comprehensive visualization suite for the Sake Fermentation Predictive Model.
Generates 15 numbered publication-quality figures.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler as VizScaler

from . import config


class SakeVisualizer:
    """Generate all numbered visualization outputs."""

    STYLE_PALETTE = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6',
                     '#1abc9c', '#e67e22', '#2c3e50', '#c0392b', '#16a085',
                     '#8e44ad', '#d35400', '#27ae60']

    def __init__(self, df_raw: pd.DataFrame, output_dir: str):
        self.df = df_raw.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style('whitegrid')
        plt.rcParams.update({
            'figure.dpi': 150,
            'font.size': 11,
            'axes.titlesize': 13,
            'axes.labelsize': 11,
        })

    def _save(self, fig, filename):
        fig.savefig(self.output_dir / filename, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)

    # ---- EDA plots (01-07) - need only raw data ----

    def plot_01_missing_values(self):
        """Horizontal bar chart of missing percentage per column."""
        try:
            miss_pct = (self.df.isna().sum() / len(self.df) * 100)
            miss_pct = miss_pct[miss_pct > 0].sort_values(ascending=True)

            if miss_pct.empty:
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.text(0.5, 0.5, 'No missing values detected',
                        ha='center', va='center', fontsize=14,
                        transform=ax.transAxes)
                ax.set_title('Missing Data Analysis (n={})'.format(len(self.df)))
                self._save(fig, '01_missing_values.png')
                return

            fig, ax = plt.subplots(figsize=(10, max(5, len(miss_pct) * 0.35)))

            cmap = plt.cm.RdYlGn_r
            norm_vals = miss_pct.values / 100.0
            colors = [cmap(v) for v in norm_vals]

            bars = ax.barh(range(len(miss_pct)), miss_pct.values, color=colors,
                           edgecolor='white', linewidth=0.5)
            ax.set_yticks(range(len(miss_pct)))
            ax.set_yticklabels(miss_pct.index, fontsize=9)
            ax.set_xlabel('Missing (%)')
            ax.set_title('Missing Data Analysis (n={})'.format(len(self.df)))

            ax.axvline(x=30, color='#e67e22', linestyle='--', alpha=0.7,
                       linewidth=1.2, label='30% threshold')
            ax.axvline(x=50, color='#e74c3c', linestyle='--', alpha=0.7,
                       linewidth=1.2, label='50% threshold')

            for i, (val, name) in enumerate(zip(miss_pct.values, miss_pct.index)):
                ax.text(val + 0.5, i, '{:.1f}%'.format(val),
                        va='center', fontsize=8, color='#2c3e50')

            ax.legend(loc='lower right', fontsize=9)
            ax.set_xlim(0, min(105, miss_pct.max() + 10))
            fig.tight_layout()
            self._save(fig, '01_missing_values.png')

        except Exception as e:
            print('  WARNING: Could not generate 01_missing_values.png: {}'.format(e))

    def plot_02_numeric_distributions(self):
        """Grid of histograms/KDE for key numeric features."""
        try:
            priority_cols = [
                'Rice_Polish_Ratio', 'Duration_Days', 'Moromi_Duration_Days',
                'Moto_Duration_Days', 'Initial_Temperature_C',
                'Peak_Temperature_C', 'Final_Temperature_C',
                'Initial_Brix/Sugar', 'Peak_Brix', 'Final_Brix',
                'Initial_pH', 'Lowest_pH', 'Final_pH',
                'Water_Hardness_ppm', 'Koji_Incubation_Hours',
                'Pressing_Pressure_PSI',
            ]
            available = [c for c in priority_cols if c in self.df.columns
                         and self.df[c].dtype in ('int64', 'float64')]

            if not available:
                num_cols = self.df.select_dtypes('number').columns.tolist()
                available = [c for c in num_cols
                             if c not in config.EXCLUDE_FEATURES][:16]

            if not available:
                print('  WARNING: No numeric features for 02_numeric_distributions.png')
                return

            n_feats = min(16, len(available))
            ncols = 4
            nrows = int(np.ceil(n_feats / ncols))

            fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.5 * nrows))
            axes = np.array(axes).flatten()

            for i, col in enumerate(available[:n_feats]):
                ax = axes[i]
                data = self.df[col].dropna()
                if len(data) < 2:
                    ax.text(0.5, 0.5, 'Insufficient data',
                            ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(col, fontsize=9)
                    continue

                ax.hist(data, bins=min(10, len(data)), color='#3498db',
                        edgecolor='white', alpha=0.7, density=True)
                try:
                    data.plot.kde(ax=ax, color='#e74c3c', linewidth=1.5)
                except Exception:
                    pass

                mean_val = data.mean()
                ax.axvline(mean_val, color='#2c3e50', linestyle='--',
                           linewidth=1.2, alpha=0.8)
                ax.set_title(col, fontsize=9)
                ax.tick_params(labelsize=7)
                ax.set_ylabel('')

            for j in range(n_feats, len(axes)):
                axes[j].set_visible(False)

            fig.suptitle('Numeric Feature Distributions', fontsize=14, y=1.01)
            fig.tight_layout()
            self._save(fig, '02_numeric_distributions.png')

        except Exception as e:
            print('  WARNING: Could not generate 02_numeric_distributions.png: {}'.format(e))

    def plot_03_correlation_matrix(self):
        """Heatmap of feature-feature and feature-target correlations."""
        try:
            num_cols = self.df.select_dtypes('number').columns.tolist()
            keep = [c for c in num_cols if c != 'Batch_ID']
            if len(keep) < 3:
                print('  WARNING: Too few numeric columns for correlation matrix')
                return

            if len(keep) > 25:
                target_cols = [c for c in config.TARGET_VARIABLES.values()
                               if c in keep]
                process_cols = (
                    config.RICE_FEATURES + config.WATER_FEATURES
                    + config.KOJI_FEATURES + config.FERMENTATION_FEATURES
                    + config.CHEMISTRY_FEATURES + config.PROCESSING_FEATURES
                )
                process_available = [c for c in process_cols if c in keep]
                keep = list(dict.fromkeys(target_cols + process_available))[:25]

            corr = self.df[keep].corr()
            mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

            size = max(8, len(keep) * 0.5)
            fig, ax = plt.subplots(figsize=(size, size * 0.85))

            sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
                        cmap='RdBu_r', center=0, ax=ax, square=True,
                        linewidths=0.5, cbar_kws={'shrink': 0.8},
                        annot_kws={'fontsize': 7},
                        vmin=-1, vmax=1)
            ax.set_title('Feature Correlation Matrix')
            ax.tick_params(labelsize=8)
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            fig.tight_layout()
            self._save(fig, '03_correlation_matrix.png')

        except Exception as e:
            print('  WARNING: Could not generate 03_correlation_matrix.png: {}'.format(e))

    def plot_04_wset_scores(self):
        """WSET component scores visualization per specimen."""
        try:
            components = ['WSET_Appearance_Score', 'WSET_Nose_Score',
                          'WSET_Palate_Score']
            available = [c for c in components if c in self.df.columns]
            if not available:
                print('  WARNING: No WSET component columns for 04_wset_scores.png')
                return

            df_plot = self.df.copy()
            if 'WSET_Total_Score' in df_plot.columns:
                df_plot = df_plot.sort_values('WSET_Total_Score')

            labels = (df_plot['Batch_ID'].astype(str).values
                      if 'Batch_ID' in df_plot.columns
                      else ['Sp{}'.format(i+1) for i in range(len(df_plot))])

            fig, ax = plt.subplots(figsize=(12, 6))
            colors = ['#3498db', '#e74c3c', '#2ecc71']
            bottom = np.zeros(len(df_plot))

            for i, comp in enumerate(available):
                vals = df_plot[comp].fillna(0).values
                ax.bar(range(len(df_plot)), vals, bottom=bottom,
                       label=comp.replace('WSET_', '').replace('_', ' '),
                       color=colors[i % len(colors)], edgecolor='white',
                       linewidth=0.5)
                bottom += vals

            ax.set_xticks(range(len(df_plot)))
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
            ax.set_ylabel('Score')
            ax.set_title('WSET Component Scores by Specimen')
            ax.legend(loc='upper left', fontsize=9)

            if 'WSET_Total_Score' in df_plot.columns:
                totals = df_plot['WSET_Total_Score'].values
                for i, total in enumerate(totals):
                    if pd.notna(total):
                        ax.text(i, bottom[i] + 0.3, '{:.0f}'.format(total),
                                ha='center', va='bottom', fontsize=8,
                                fontweight='bold', color='#2c3e50')

            fig.tight_layout()
            self._save(fig, '04_wset_scores.png')

        except Exception as e:
            print('  WARNING: Could not generate 04_wset_scores.png: {}'.format(e))

    def plot_05_polish_vs_quality(self):
        """Scatter: Rice_Polish_Ratio vs WSET_Total_Score with regression."""
        try:
            x_col, y_col = 'Rice_Polish_Ratio', 'WSET_Total_Score'
            if x_col not in self.df.columns or y_col not in self.df.columns:
                print('  WARNING: Missing columns for 05_polish_vs_quality.png')
                return

            valid = self.df[[x_col, y_col]].dropna()
            if len(valid) < 3:
                print('  WARNING: Too few data points for 05_polish_vs_quality.png')
                return

            fig, ax = plt.subplots(figsize=(10, 7))

            tier_bins = [0, 35, 40, 45, 100]
            tier_labels = ['Below-standard', 'Standard', 'Premium', 'Super-premium']
            tier_colors = {'Below-standard': '#e74c3c', 'Standard': '#f39c12',
                           'Premium': '#3498db', 'Super-premium': '#2ecc71'}
            tiers = pd.cut(valid[y_col], bins=tier_bins, labels=tier_labels)

            for tier in tier_labels:
                mask = tiers == tier
                if mask.sum() == 0:
                    continue
                ax.scatter(valid.loc[mask, x_col], valid.loc[mask, y_col],
                           c=tier_colors[tier], s=100, label=tier,
                           edgecolors='white', linewidth=1.2, zorder=3)

            z = np.polyfit(valid[x_col], valid[y_col], 1)
            p = np.poly1d(z)
            x_line = np.linspace(valid[x_col].min() - 2, valid[x_col].max() + 2, 100)
            ax.plot(x_line, p(x_line), '--', color='#7f8c8d', linewidth=1.5,
                    alpha=0.8, label='Linear fit')

            r_val = valid[x_col].corr(valid[y_col])
            ax.text(0.05, 0.95, 'r = {:.3f}'.format(r_val),
                    transform=ax.transAxes, fontsize=12,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              alpha=0.8, edgecolor='#bdc3c7'))

            if 'Batch_ID' in self.df.columns:
                batch_ids = self.df.loc[valid.index, 'Batch_ID'].astype(str)
                for idx in valid.index:
                    ax.annotate(batch_ids[idx],
                                (valid.loc[idx, x_col], valid.loc[idx, y_col]),
                                textcoords='offset points', xytext=(6, 6),
                                fontsize=7, alpha=0.8, color='#2c3e50')

            ax.set_xlabel('Rice Polish Ratio (%)')
            ax.set_ylabel('WSET Total Score')
            ax.set_title('Rice Polishing vs Quality Score')
            ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
            fig.tight_layout()
            self._save(fig, '05_polish_vs_quality.png')

        except Exception as e:
            print('  WARNING: Could not generate 05_polish_vs_quality.png: {}'.format(e))

    def plot_06_temperature_profiles(self):
        """Temperature trajectory per specimen (Initial -> Peak -> Final)."""
        try:
            temp_cols = ['Initial_Temperature_C', 'Peak_Temperature_C',
                         'Final_Temperature_C']
            available = [c for c in temp_cols if c in self.df.columns]
            if len(available) < 2:
                print('  WARNING: Insufficient temperature columns for 06_temperature_profiles.png')
                return

            valid = self.df.dropna(subset=available)
            if len(valid) < 1:
                print('  WARNING: No complete temperature records for 06_temperature_profiles.png')
                return

            fig, ax = plt.subplots(figsize=(10, 6))
            stage_labels = ['Initial', 'Peak', 'Final'][:len(available)]
            x_pos = range(len(available))

            has_quality = 'WSET_Total_Score' in valid.columns
            if has_quality:
                scores = valid['WSET_Total_Score'].values
                score_min = np.nanmin(scores)
                score_max = np.nanmax(scores)
                score_range = score_max - score_min if score_max > score_min else 1.0
                cmap = plt.cm.viridis
            else:
                cmap = None

            for i, (_, row) in enumerate(valid.iterrows()):
                temps = [row[c] for c in available]
                label_text = str(row['Batch_ID']) if 'Batch_ID' in row.index else 'Sp{}'.format(i+1)

                if has_quality and pd.notna(row.get('WSET_Total_Score')):
                    norm_score = (row['WSET_Total_Score'] - score_min) / score_range
                    color = cmap(norm_score)
                else:
                    color = self.STYLE_PALETTE[i % len(self.STYLE_PALETTE)]

                ax.plot(x_pos, temps, 'o-', color=color, linewidth=2,
                        markersize=8, label=label_text, alpha=0.85)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(stage_labels, fontsize=11)
            ax.set_ylabel('Temperature (C)')
            ax.set_title('Fermentation Temperature Profiles')

            if has_quality:
                sm = plt.cm.ScalarMappable(
                    cmap=plt.cm.viridis,
                    norm=plt.Normalize(vmin=score_min, vmax=score_max))
                sm.set_array([])
                cbar = fig.colorbar(sm, ax=ax, pad=0.02)
                cbar.set_label('WSET Total Score')
            else:
                ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left',
                          fontsize=8, borderaxespad=0)

            fig.tight_layout()
            self._save(fig, '06_temperature_profiles.png')

        except Exception as e:
            print('  WARNING: Could not generate 06_temperature_profiles.png: {}'.format(e))

    def plot_07_duration_effects(self):
        """Scatter/panel showing duration variables vs quality."""
        try:
            panels = [
                ('Duration_Days', 'WSET_Total_Score'),
                ('Moromi_Duration_Days', 'WSET_Total_Score'),
                ('Moto_Duration_Days', 'WSET_Total_Score'),
                ('Duration_Days', 'Final_ABV_Percent'),
            ]
            panels = [(x, y) for x, y in panels
                      if x in self.df.columns and y in self.df.columns]

            if not panels:
                print('  WARNING: Insufficient columns for 07_duration_effects.png')
                return

            nrows = 2
            ncols = 2
            fig, axes = plt.subplots(nrows, ncols, figsize=(12, 10))
            axes = axes.flatten()

            for i, (x_col, y_col) in enumerate(panels[:4]):
                ax = axes[i]
                valid = self.df[[x_col, y_col]].dropna()
                if len(valid) < 3:
                    ax.text(0.5, 0.5, 'Insufficient data',
                            ha='center', va='center', transform=ax.transAxes)
                    ax.set_title('{} vs {}'.format(x_col, y_col), fontsize=10)
                    continue

                ax.scatter(valid[x_col], valid[y_col], c='#3498db', s=80,
                           edgecolors='white', linewidth=1, zorder=3)

                z = np.polyfit(valid[x_col], valid[y_col], 1)
                p = np.poly1d(z)
                x_line = np.linspace(valid[x_col].min(), valid[x_col].max(), 50)
                ax.plot(x_line, p(x_line), '--', color='#e74c3c',
                        linewidth=1.5, alpha=0.7)

                r = valid[x_col].corr(valid[y_col])
                ax.text(0.05, 0.95, 'r = {:.3f}'.format(r),
                        transform=ax.transAxes, fontsize=10,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                  alpha=0.8, edgecolor='#bdc3c7'))

                if 'Batch_ID' in self.df.columns:
                    batch_ids = self.df.loc[valid.index, 'Batch_ID'].astype(str)
                    for idx in valid.index:
                        ax.annotate(batch_ids[idx],
                                    (valid.loc[idx, x_col], valid.loc[idx, y_col]),
                                    textcoords='offset points', xytext=(5, 5),
                                    fontsize=6, alpha=0.7)

                ax.set_xlabel(x_col.replace('_', ' '))
                ax.set_ylabel(y_col.replace('_', ' '))
                ax.set_title('{} vs {}'.format(
                    x_col.replace('_', ' '), y_col.replace('_', ' ')),
                    fontsize=10)

            for j in range(len(panels), 4):
                axes[j].set_visible(False)

            fig.suptitle('Duration Effects on Fermentation Outcomes',
                         fontsize=14, y=1.01)
            fig.tight_layout()
            self._save(fig, '07_duration_effects.png')

        except Exception as e:
            print('  WARNING: Could not generate 07_duration_effects.png: {}'.format(e))

    # ---- Model plots (08-10) - need predictions ----

    def plot_08_predictions(self, target_name: str,
                            y_actual: np.ndarray,
                            y_predicted: np.ndarray,
                            batch_ids: Optional[List[str]] = None):
        """Predicted vs Actual scatter with 45-degree line."""
        try:
            y_actual = np.asarray(y_actual).flatten()
            y_predicted = np.asarray(y_predicted).flatten()

            residuals = y_actual - y_predicted
            rmse = np.sqrt(np.mean(residuals ** 2))
            ss_res = np.sum(residuals ** 2)
            ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

            fig, ax = plt.subplots(figsize=(8, 8))

            all_vals = np.concatenate([y_actual, y_predicted])
            pad = (all_vals.max() - all_vals.min()) * 0.1
            lo = all_vals.min() - pad
            hi = all_vals.max() + pad
            ax.plot([lo, hi], [lo, hi], '--', color='#7f8c8d', linewidth=1.5,
                    alpha=0.7, label='Perfect prediction')

            ax.scatter(y_actual, y_predicted, c='#3498db', s=100,
                       edgecolors='white', linewidth=1.2, zorder=3)

            if batch_ids is not None:
                n_ids = min(len(batch_ids), len(y_actual))
                for i in range(n_ids):
                    ax.annotate(str(batch_ids[i]),
                                (y_actual[i], y_predicted[i]),
                                textcoords='offset points', xytext=(6, 6),
                                fontsize=7, alpha=0.8, color='#2c3e50')

            stats_text = 'RMSE = {:.3f}\nR2 = {:.3f}\nn = {}'.format(
                rmse, r2, len(y_actual))
            ax.text(0.05, 0.95, stats_text,
                    transform=ax.transAxes, fontsize=11,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                              alpha=0.9, edgecolor='#bdc3c7'))

            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title('Predictions: {}'.format(target_name))
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect('equal', adjustable='box')
            ax.legend(loc='lower right', fontsize=9)
            fig.tight_layout()
            self._save(fig, '08_predictions_{}.png'.format(target_name))

        except Exception as e:
            print('  WARNING: Could not generate 08_predictions_{}.png: {}'.format(
                target_name, e))

    def plot_09_residuals(self, target_name: str,
                          y_actual: np.ndarray,
                          y_predicted: np.ndarray):
        """Residual analysis plot."""
        try:
            y_actual = np.asarray(y_actual).flatten()
            y_predicted = np.asarray(y_predicted).flatten()
            residuals = y_actual - y_predicted

            fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 8),
                                                  gridspec_kw={'height_ratios': [3, 2]})

            ax_top.scatter(y_predicted, residuals, c='#3498db', s=80,
                           edgecolors='white', linewidth=1, zorder=3)
            ax_top.axhline(y=0, color='#2c3e50', linewidth=1.5, linestyle='-')

            res_std = np.std(residuals)
            ax_top.axhline(y=res_std, color='#e74c3c', linewidth=1,
                           linestyle='--', alpha=0.6, label='+/- 1 SD')
            ax_top.axhline(y=-res_std, color='#e74c3c', linewidth=1,
                           linestyle='--', alpha=0.6)
            ax_top.fill_between(
                [y_predicted.min() - 1, y_predicted.max() + 1],
                -res_std, res_std, alpha=0.08, color='#3498db')

            ax_top.set_xlabel('Predicted')
            ax_top.set_ylabel('Residual (Actual - Predicted)')
            ax_top.set_title('Residual Analysis: {}'.format(target_name))
            ax_top.legend(fontsize=9)

            n_bins = max(5, len(residuals) // 2)
            ax_bot.hist(residuals, bins=n_bins, color='#3498db',
                        edgecolor='white', alpha=0.7, density=True)

            if len(residuals) > 2:
                x_norm = np.linspace(residuals.min() - res_std,
                                     residuals.max() + res_std, 100)
                from scipy.stats import norm as _norm_dist
                y_norm = _norm_dist.pdf(x_norm, loc=np.mean(residuals),
                                        scale=res_std)
                ax_bot.plot(x_norm, y_norm, color='#e74c3c', linewidth=2,
                            label='Normal fit')
                ax_bot.legend(fontsize=9)

            ax_bot.set_xlabel('Residual')
            ax_bot.set_ylabel('Density')
            ax_bot.set_title('Residual Distribution')

            fig.tight_layout()
            self._save(fig, '09_residuals_{}.png'.format(target_name))

        except Exception as e:
            print('  WARNING: Could not generate 09_residuals_{}.png: {}'.format(
                target_name, e))

    def plot_10_importance(self, target_name: str,
                           importance_dict: Dict[str, Any],
                           top_n: int = 15):
        """Horizontal bar chart of feature importance."""
        try:
            if not importance_dict:
                print('  WARNING: Empty importance dict for {}'.format(target_name))
                return

            features = []
            means = []
            stds = []
            for feat, val in importance_dict.items():
                features.append(feat)
                if isinstance(val, dict):
                    means.append(val.get('mean', 0.0))
                    stds.append(val.get('std', 0.0))
                else:
                    means.append(float(val))
                    stds.append(0.0)

            order = np.argsort(means)[::-1][:top_n]
            features = [features[i] for i in order]
            means = [means[i] for i in order]
            stds = [stds[i] for i in order]

            features = features[::-1]
            means = means[::-1]
            stds = stds[::-1]

            fig, ax = plt.subplots(figsize=(10, max(5, len(features) * 0.4)))

            max_mean = max(means) if max(means) > 0 else 1.0
            norm_vals = [m / max_mean for m in means]
            cmap = plt.cm.viridis
            colors = [cmap(v * 0.85) for v in norm_vals]

            has_std = any(s > 0 for s in stds)
            if has_std:
                ax.barh(range(len(features)), means, xerr=stds, color=colors,
                        edgecolor='white', linewidth=0.5, capsize=3,
                        error_kw={'ecolor': '#7f8c8d', 'linewidth': 1})
            else:
                ax.barh(range(len(features)), means, color=colors,
                        edgecolor='white', linewidth=0.5)

            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features, fontsize=9)
            ax.set_xlabel('Importance')
            ax.set_title('Feature Importance: {}'.format(target_name))

            for i, (m, s) in enumerate(zip(means, stds)):
                label = '{:.4f}'.format(m)
                ax.text(m + (s if has_std else 0) + max_mean * 0.01, i,
                        label, va='center', fontsize=7, color='#2c3e50')

            fig.tight_layout()
            self._save(fig, '10_importance_{}.png'.format(target_name))

        except Exception as e:
            print('  WARNING: Could not generate 10_importance_{}.png: {}'.format(
                target_name, e))

    # ---- Cross-target plots (11-15) ----

    def plot_11_specimen_similarity(self, X_scaled: np.ndarray,
                                    batch_ids: Optional[List[str]] = None,
                                    quality_scores: Optional[np.ndarray] = None):
        """PCA biplot showing specimen similarity."""
        try:
            X = np.asarray(X_scaled)
            if X.shape[0] < 3 or X.shape[1] < 2:
                print('  WARNING: Insufficient data for PCA in 11_specimen_similarity.png')
                return

            n_components = min(2, X.shape[1], X.shape[0])
            pca = PCA(n_components=n_components)
            X_pca = pca.fit_transform(X)

            fig, ax = plt.subplots(figsize=(10, 8))

            if quality_scores is not None:
                q = np.asarray(quality_scores).flatten()
                sc = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=q, cmap='viridis',
                                s=120, edgecolors='white', linewidth=1.5,
                                zorder=3)
                cbar = fig.colorbar(sc, ax=ax, pad=0.02)
                cbar.set_label('WSET Total Score')
            else:
                ax.scatter(X_pca[:, 0], X_pca[:, 1], c='#3498db', s=120,
                           edgecolors='white', linewidth=1.5, zorder=3)

            if batch_ids is not None:
                for i, bid in enumerate(batch_ids):
                    ax.annotate(str(bid),
                                (X_pca[i, 0], X_pca[i, 1]),
                                textcoords='offset points', xytext=(8, 8),
                                fontsize=8, fontweight='bold', color='#2c3e50',
                                bbox=dict(boxstyle='round,pad=0.2',
                                          facecolor='white', alpha=0.6,
                                          edgecolor='none'))

            var_explained = pca.explained_variance_ratio_
            ax.set_xlabel('PC1 ({:.1f}% variance)'.format(var_explained[0] * 100))
            if n_components >= 2:
                ax.set_ylabel('PC2 ({:.1f}% variance)'.format(var_explained[1] * 100))
            else:
                ax.set_ylabel('PC2')
            ax.set_title('Specimen Similarity (PCA)')
            ax.axhline(y=0, color='#bdc3c7', linewidth=0.8, linestyle='--', alpha=0.5)
            ax.axvline(x=0, color='#bdc3c7', linewidth=0.8, linestyle='--', alpha=0.5)

            fig.tight_layout()
            self._save(fig, '11_specimen_similarity.png')

        except Exception as e:
            print('  WARNING: Could not generate 11_specimen_similarity.png: {}'.format(e))

    def plot_12_target_correlations(self):
        """Heatmap of correlations between target variables."""
        try:
            target_cols = ['WSET_Total_Score', 'Consumer_Acceptability_Score',
                           'Final_ABV_Percent', 'Final_SMV',
                           'Final_Acidity', 'Amino_Acidity']
            available = [c for c in target_cols
                         if c in self.df.columns
                         and self.df[c].dtype in ('int64', 'float64')]

            if len(available) < 2:
                print('  WARNING: Too few target columns for 12_target_correlations.png')
                return

            corr = self.df[available].corr()
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r',
                        center=0, ax=ax, square=True, linewidths=1,
                        cbar_kws={'shrink': 0.8},
                        annot_kws={'fontsize': 11, 'fontweight': 'bold'},
                        vmin=-1, vmax=1)

            short_labels = [c.replace('_', '\n') for c in available]
            ax.set_xticklabels(short_labels, fontsize=9, rotation=45, ha='right')
            ax.set_yticklabels(short_labels, fontsize=9, rotation=0)
            ax.set_title('Target Variable Correlations')
            fig.tight_layout()
            self._save(fig, '12_target_correlations.png')

        except Exception as e:
            print('  WARNING: Could not generate 12_target_correlations.png: {}'.format(e))

    def plot_13_wset_radar_profiles(self):
        """Radar/spider chart of WSET sub-scores for top specimens."""
        try:
            radar_dims = [
                'WSET_Clarity', 'WSET_Intensity_Aroma',
                'WSET_Aroma_Development', 'WSET_Sweetness', 'WSET_Acidity',
                'WSET_Alcohol', 'WSET_Body', 'WSET_Flavor_Intensity',
                'WSET_Finish',
            ]
            available = [c for c in radar_dims if c in self.df.columns]
            if len(available) < 4:
                print('  WARNING: Too few WSET sub-score columns for 13_wset_radar_profiles.png')
                return

            df_plot = self.df.copy()
            if 'WSET_Total_Score' in df_plot.columns:
                df_plot = df_plot.sort_values('WSET_Total_Score', ascending=False)
            top = df_plot.head(min(5, len(df_plot)))

            n_dims = len(available)
            angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
            angles.append(angles[0])

            dim_labels = [c.replace('WSET_', '').replace('_', ' ') for c in available]

            fig, ax = plt.subplots(figsize=(10, 10),
                                   subplot_kw=dict(polar=True))

            colors = self.STYLE_PALETTE[:len(top)]
            for i, (_, row) in enumerate(top.iterrows()):
                values = [row[c] if pd.notna(row[c]) else 0 for c in available]
                values.append(values[0])

                label = str(row['Batch_ID']) if 'Batch_ID' in row.index else 'Sp{}'.format(i+1)
                if 'WSET_Total_Score' in row.index and pd.notna(row.get('WSET_Total_Score')):
                    label += ' ({:.0f})'.format(row['WSET_Total_Score'])

                ax.plot(angles, values, 'o-', linewidth=2, color=colors[i],
                        label=label, markersize=5)
                ax.fill(angles, values, alpha=0.1, color=colors[i])

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(dim_labels, fontsize=9)
            ax.set_title('WSET Sub-Score Radar Profiles (Top Specimens)',
                         pad=20, fontsize=13)
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1),
                      fontsize=9, framealpha=0.9)

            fig.tight_layout()
            self._save(fig, '13_wset_radar_profiles.png')

        except Exception as e:
            print('  WARNING: Could not generate 13_wset_radar_profiles.png: {}'.format(e))

    def plot_14_learning_curve(self, target_name: str,
                               sizes: List[int],
                               train_rmse: List[float],
                               cv_rmse: List[float]):
        """Learning curve: training size vs error."""
        try:
            sizes = list(sizes)
            train_rmse = list(train_rmse)
            cv_rmse = list(cv_rmse)

            if not sizes:
                print('  WARNING: Empty learning curve data for {}'.format(target_name))
                return

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.plot(sizes, train_rmse, 'o-', color='#2ecc71', linewidth=2,
                    markersize=7, label='Training RMSE')
            ax.plot(sizes, cv_rmse, 's-', color='#e74c3c', linewidth=2,
                    markersize=7, label='CV RMSE')

            ax.fill_between(sizes, train_rmse, alpha=0.1, color='#2ecc71')
            ax.fill_between(sizes, cv_rmse, alpha=0.1, color='#e74c3c')

            ax.set_xlabel('Training Set Size')
            ax.set_ylabel('RMSE')
            ax.set_title('Learning Curve: {}'.format(target_name))
            ax.legend(fontsize=11, framealpha=0.9)
            ax.set_xticks(sizes)
            ax.grid(True, alpha=0.3)

            if len(sizes) > 1:
                gap = [cv - tr for cv, tr in zip(cv_rmse, train_rmse)]
                ax.text(0.95, 0.95,
                        'Final gap: {:.3f}'.format(gap[-1]),
                        transform=ax.transAxes, fontsize=10,
                        verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                  alpha=0.8, edgecolor='#bdc3c7'))

            fig.tight_layout()
            self._save(fig, '14_learning_curve_{}.png'.format(target_name))

        except Exception as e:
            print('  WARNING: Could not generate 14_learning_curve_{}.png: {}'.format(
                target_name, e))

    def plot_15_multi_target_summary(self, target_results: Dict):
        """Summary of performance across all targets."""
        try:
            if not target_results:
                print('  WARNING: Empty target_results for 15_multi_target_summary.png')
                return

            targets = list(target_results.keys())
            n_targets = len(targets)

            fig = plt.figure(figsize=(14, 8))
            gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

            # Panel 1: Train R2 bars
            ax1 = fig.add_subplot(gs[0, 0])
            r2_vals = [target_results[t].get('train_r2', 0) for t in targets]
            bar_colors = ['#2ecc71' if v > 0.8 else '#f39c12' if v > 0.5
                          else '#e74c3c' for v in r2_vals]
            bars = ax1.bar(range(n_targets), r2_vals, color=bar_colors,
                           edgecolor='white', linewidth=0.8)
            ax1.set_xticks(range(n_targets))
            ax1.set_xticklabels([t.replace('_', '\n') for t in targets],
                                fontsize=8)
            ax1.set_ylabel('R2')
            ax1.set_title('Training R2')
            ax1.set_ylim(0, 1.05)
            ax1.axhline(y=0.8, color='#7f8c8d', linestyle='--', alpha=0.5)
            for i, v in enumerate(r2_vals):
                ax1.text(i, v + 0.02, '{:.3f}'.format(v), ha='center',
                         fontsize=9, fontweight='bold')

            # Panel 2: CV RMSE bars
            ax2 = fig.add_subplot(gs[0, 1])
            cv_vals = [target_results[t].get('cv_rmse', 0) for t in targets]
            ax2.bar(range(n_targets), cv_vals, color='#3498db',
                    edgecolor='white', linewidth=0.8)
            ax2.set_xticks(range(n_targets))
            ax2.set_xticklabels([t.replace('_', '\n') for t in targets],
                                fontsize=8)
            ax2.set_ylabel('RMSE')
            ax2.set_title('Cross-Validation RMSE')
            for i, v in enumerate(cv_vals):
                ax2.text(i, v + max(cv_vals) * 0.02, '{:.3f}'.format(v),
                         ha='center', fontsize=9, fontweight='bold')

            # Panel 3: Train RMSE vs CV RMSE comparison
            ax3 = fig.add_subplot(gs[1, 0])
            train_rmse_vals = [target_results[t].get('train_rmse', 0) for t in targets]
            x_pos = np.arange(n_targets)
            width = 0.35
            ax3.bar(x_pos - width / 2, train_rmse_vals, width, color='#2ecc71',
                    label='Train RMSE', edgecolor='white', linewidth=0.8)
            ax3.bar(x_pos + width / 2, cv_vals, width, color='#e74c3c',
                    label='CV RMSE', edgecolor='white', linewidth=0.8)
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels([t.replace('_', '\n') for t in targets],
                                fontsize=8)
            ax3.set_ylabel('RMSE')
            ax3.set_title('Train vs CV RMSE')
            ax3.legend(fontsize=9)

            # Panel 4: RMSE Ratio (overfitting indicator)
            ax4 = fig.add_subplot(gs[1, 1])
            ratio_vals = [target_results[t].get('rmse_ratio', 0) for t in targets]
            ratio_colors = ['#2ecc71' if v < 2.0 else '#f39c12' if v < 3.0
                            else '#e74c3c' for v in ratio_vals]
            ax4.bar(range(n_targets), ratio_vals, color=ratio_colors,
                    edgecolor='white', linewidth=0.8)
            ax4.set_xticks(range(n_targets))
            ax4.set_xticklabels([t.replace('_', '\n') for t in targets],
                                fontsize=8)
            ax4.set_ylabel('CV RMSE / Train RMSE')
            ax4.set_title('Overfitting Indicator (RMSE Ratio)')
            ax4.axhline(y=1.0, color='#7f8c8d', linestyle='--', alpha=0.5,
                        label='Ideal (ratio=1)')
            ax4.axhline(y=2.0, color='#e74c3c', linestyle='--', alpha=0.4,
                        label='Warning (ratio=2)')
            ax4.legend(fontsize=8)
            for i, v in enumerate(ratio_vals):
                ax4.text(i, v + max(ratio_vals) * 0.02, '{:.2f}'.format(v),
                         ha='center', fontsize=9, fontweight='bold')

            fig.suptitle('Multi-Target Model Performance Summary',
                         fontsize=15, fontweight='bold', y=1.02)
            fig.tight_layout()
            self._save(fig, '15_multi_target_summary.png')

        except Exception as e:
            print('  WARNING: Could not generate 15_multi_target_summary.png: {}'.format(e))

    # ---- Convenience method ----

    def generate_all_eda_plots(self):
        """Generate all data-only plots (01-07, 12, 13)."""
        print("Generating EDA visualizations...")
        self.plot_01_missing_values()
        self.plot_02_numeric_distributions()
        self.plot_03_correlation_matrix()
        self.plot_04_wset_scores()
        self.plot_05_polish_vs_quality()
        self.plot_06_temperature_profiles()
        self.plot_07_duration_effects()
        self.plot_12_target_correlations()
        self.plot_13_wset_radar_profiles()
        print("  Saved 9 EDA plots to {}".format(self.output_dir))
