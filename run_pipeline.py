#!/usr/bin/env python3
"""
Sake Fermentation Predictive Model - Main Pipeline
====================================================

Orchestrates:
  0. Exploratory Data Analysis (EDA) + visualisations (plots 01-07, 12, 13)
  1. Multi-target model training (WSET, Consumer, ABV)
  2. Per-target evaluation, importance, predictions (plots 08-10)
  3. Cross-target analysis (plots 11, 14, 15)
  4. Uncertainty quantification (GPR)
  5. Experimental recommendations
  6. Summary report + JSON export

Usage:
    python run_pipeline.py --train data/Sake_dataset_test.csv
    python run_pipeline.py --train data/train.csv --validate data/val.csv

Author: Palaka Fermentation Data Science
"""

import argparse
import sys
from pathlib import Path
import json
import warnings
import pickle

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
import joblib

from src.config import (
    PRIMARY_TARGET,
    TARGET_VARIABLES,
    OUTPUT_DIR,
    MODELS_DIR,
    RANDOM_SEED,
)
from src.preprocessing import SakeDataPreprocessor, create_engineered_features
from src.model import SakeModelTrainer, calculate_generalization_gap
from src.evaluation import (
    ModelEvaluator,
    QCMonitor,
    ExperimentalDesignAdvisor,
    generate_model_comparison_table,
    generate_learning_curves,
    save_results_to_json,
)
from src.eda import SakeEDA
from src.visualization import SakeVisualizer

MULTI_TARGETS = ['WSET_Total_Score', 'Consumer_Acceptability_Score', 'Final_ABV_Percent']


# =====================================================================
# CLI
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Sake Fermentation Predictive Modelling Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --train data/Sake_dataset_test.csv
  python run_pipeline.py --train data/train.csv --validate data/val.csv
  python run_pipeline.py --train data/train.csv --target Consumer_Acceptability_Score
        """,
    )
    parser.add_argument('--train', '-t', required=True,
                        help='Path to training CSV')
    parser.add_argument('--validate', '-v', default=None,
                        help='Path to validation CSV (optional)')
    parser.add_argument('--output', '-o', default='outputs',
                        help='Output directory (default: outputs/)')
    parser.add_argument('--target', default=PRIMARY_TARGET,
                        help='Primary target variable (default: {})'.format(PRIMARY_TARGET))
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress verbose output')
    return parser.parse_args()


def setup_output_directory(output_dir):
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    (p / 'models').mkdir(exist_ok=True)
    (p / 'reports').mkdir(exist_ok=True)
    (p / 'eda').mkdir(exist_ok=True)
    return p


# =====================================================================
# Train a single target
# =====================================================================
def train_single_target(df_eng, target_col, output_dir, verbose=True):
    """Train all models for one target variable. Returns results dict."""
    n_valid = df_eng[target_col].notna().sum()
    if n_valid < 5:
        if verbose:
            print("  Skipping {} -- only {} valid samples".format(target_col, n_valid))
        return None

    preprocessor = SakeDataPreprocessor(verbose=verbose)
    X, y = preprocessor.fit_transform(df_eng, target_col=target_col)

    trainer = SakeModelTrainer(verbose=verbose)
    model_results = trainer.train_all_models(X, y, preprocessor.get_feature_names())

    best_name, best_model = trainer.get_best_model()
    X_np = X.values if isinstance(X, pd.DataFrame) else X
    y_np = y.values if isinstance(y, pd.Series) else y
    y_pred = best_model.predict(X_np)

    perm_imp = trainer.compute_permutation_importance(
        X, y, model_name=best_name,
        feature_names=preprocessor.get_feature_names(),
    )

    best_result = model_results[best_name]
    gen_gap = calculate_generalization_gap(
        best_result.train_scores,
        {'r2': best_result.cv_scores.get('r2', []),
         'rmse': best_result.cv_scores.get('rmse', [])},
    )

    return {
        'preprocessor': preprocessor,
        'trainer': trainer,
        'model_results': model_results,
        'best_name': best_name,
        'best_result': best_result,
        'X': X, 'y': y,
        'y_actual': y_np,
        'y_pred': y_pred,
        'perm_imp': perm_imp,
        'gen_gap': gen_gap,
        'feature_names': preprocessor.get_feature_names(),
        'n_samples': len(X),
        'n_features': X.shape[1],
    }


# =====================================================================
# Validation on withheld data
# =====================================================================
def run_validation(trainer, preprocessor, val_path, output_dir, verbose=True):
    print("\n" + "=" * 60)
    print("VALIDATION ON WITHHELD DATA")
    print("=" * 60)

    val_results = {}
    df_val = preprocessor.load_data(val_path)
    df_val = create_engineered_features(df_val)
    X_val, y_val = preprocessor.transform(df_val)
    val_results['validation_samples'] = len(X_val)

    if y_val is None or y_val.isna().all():
        print("WARNING: No target values. Generating predictions only.")
        _, best_model = trainer.get_best_model()
        predictions = best_model.predict(X_val.values)
        val_results['predictions'] = predictions.tolist()
        val_results['has_targets'] = False
        print("\nPredictions:")
        for i, pred in enumerate(predictions):
            bid = (df_val['Batch_ID'].iloc[i]
                   if 'Batch_ID' in df_val.columns else "Sample_{}".format(i))
            print("  {}: {:.1f}".format(bid, pred))
    else:
        evaluator = ModelEvaluator(verbose=verbose)
        _, best_model = trainer.get_best_model()
        ev = evaluator.evaluate_on_validation(
            best_model, X_val, y_val, model_name=trainer.best_model_name
        )
        val_results['evaluation'] = ev
        val_results['has_targets'] = True
        comp = evaluator.compare_train_val_performance(
            trainer.results[trainer.best_model_name].train_scores, ev
        )
        val_results['train_val_comparison'] = comp
        with open(output_dir / 'reports' / 'validation_report.txt', 'w') as f:
            f.write(evaluator.generate_evaluation_report())

    return val_results


# =====================================================================
# Summary report
# =====================================================================
def generate_summary_report(all_target_results, primary_target, validation_results,
                            output_dir):
    lines = []
    lines.append("=" * 70)
    lines.append("SAKE FERMENTATION PREDICTIVE MODEL - EXECUTION SUMMARY")
    lines.append("=" * 70)

    primary = all_target_results.get(primary_target)
    if primary:
        lines.append("\n--- PRIMARY TARGET: {} ---".format(primary_target))
        lines.append("Samples:  {}".format(primary['n_samples']))
        lines.append("Features: {}".format(primary['n_features']))

        lines.append("\n--- MODEL PERFORMANCE ---")
        lines.append("Best Model: {}".format(primary['best_name']))
        lines.append("Training RMSE: {:.3f}".format(primary['best_result'].train_scores['rmse']))
        lines.append("Training R2:   {:.3f}".format(primary['best_result'].train_scores['r2']))
        gap = primary['gen_gap']
        lines.append("CV RMSE:       {:.3f}".format(gap['cv_rmse']))
        lines.append("RMSE ratio:    {:.1f}x".format(gap['rmse_ratio']))
        lines.append("\nGeneralisation: {}".format(gap['interpretation']))

    if validation_results:
        lines.append("\n--- VALIDATION RESULTS ---")
        lines.append("Validation samples: {}".format(validation_results['validation_samples']))
        if validation_results.get('has_targets') and 'evaluation' in validation_results:
            ev = validation_results['evaluation']
            lines.append("Validation RMSE: {:.3f}".format(ev['rmse']))
            lines.append("Validation MAE:  {:.3f}".format(ev['mae']))

    lines.append("\n--- MULTI-TARGET RESULTS ---")
    for tgt, res in all_target_results.items():
        if res is None:
            continue
        g = res['gen_gap']
        lines.append("  {}: Best={}, CV RMSE={:.3f}, Ratio={:.1f}x".format(
            tgt, res['best_name'], g['cv_rmse'], g['rmse_ratio']))

    if primary:
        perm = primary.get('perm_imp', {})
        if perm:
            lines.append("\n--- TOP FEATURES (Permutation Importance) ---")
            for i, (feat, vals) in enumerate(list(perm.items())[:5]):
                lines.append(
                    "  {}. {}: {:.4f} (+/-{:.4f})".format(
                        i + 1, feat, vals['mean'], vals['std'])
                )

    lines.append("\n--- KEY RECOMMENDATIONS ---")
    lines.append("1. Focus experiments on high-importance process parameters")
    lines.append("2. Collect daily fermentation trajectory data")
    lines.append("3. Use prediction intervals - not point estimates")
    lines.append("4. Monitor volatile acidity for QC alerts")
    lines.append("5. Add more batches to reduce prediction uncertainty")

    lines.append("\n" + "=" * 70)
    lines.append("END OF SUMMARY")
    lines.append("=" * 70)

    report_text = "\n".join(lines)
    with open(output_dir / 'reports' / 'summary_report.txt', 'w') as f:
        f.write(report_text)
    print(report_text)
    return report_text


# =====================================================================
# Main
# =====================================================================
def main():
    warnings.filterwarnings('ignore', category=FutureWarning)
    np.random.seed(RANDOM_SEED)
    args = parse_args()
    verbose = not args.quiet

    print("\n" + "#" * 70)
    print("# SAKE FERMENTATION PREDICTIVE MODELLING PIPELINE")
    print("# Palaka Fermentation - Proof of Concept Sprint")
    print("#" * 70)
    print("\nConfiguration:")
    print("  Training data:    {}".format(args.train))
    print("  Validation data:  {}".format(args.validate or 'Not provided'))
    print("  Primary target:   {}".format(args.target))
    print("  Output directory: {}".format(args.output))
    print("  Multi-targets:    {}".format(', '.join(MULTI_TARGETS)))

    output_dir = setup_output_directory(args.output)

    # ==================================================================
    # STEP 0: Load raw data and engineer features
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 0: DATA LOADING AND FEATURE ENGINEERING")
    print("=" * 60)

    df_raw = pd.read_csv(
        args.train,
        na_values=['NA', 'N/A', '', ' ', 'nan', 'NaN', 'NULL', 'null'],
        keep_default_na=True,
    )
    print("  Loaded {} samples with {} variables".format(len(df_raw), len(df_raw.columns)))

    df_eng = create_engineered_features(df_raw)
    print("  Engineered features added: {} total columns".format(len(df_eng.columns)))

    batch_ids = list(df_raw['Batch_ID']) if 'Batch_ID' in df_raw.columns else None

    # ==================================================================
    # STEP 1: EDA text report
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 1: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    eda = SakeEDA(df_raw, args.target, verbose=verbose)
    eda_report = eda.run_full_eda(str(output_dir))

    # ==================================================================
    # STEP 2: EDA visualisations (plots 01-07, 12, 13)
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 2: EDA VISUALISATIONS")
    print("=" * 60)

    viz = SakeVisualizer(df_raw, str(output_dir))
    viz.generate_all_eda_plots()

    # ==================================================================
    # STEP 3: Multi-target model training
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 3: MULTI-TARGET MODEL TRAINING")
    print("=" * 60)

    all_target_results = {}
    for target in MULTI_TARGETS:
        if target not in df_eng.columns:
            print("\n  [SKIP] {} not in data".format(target))
            continue

        print("\n" + "-" * 60)
        print("TARGET: {}".format(target))
        print("-" * 60)

        result = train_single_target(df_eng, target, output_dir, verbose=verbose)
        all_target_results[target] = result

        if result is None:
            continue

        # Save per-target feature importance CSV
        perm_df = pd.DataFrame([
            {'feature': k, 'importance_mean': v['mean'], 'importance_std': v['std']}
            for k, v in result['perm_imp'].items()
        ])
        perm_df.to_csv(
            output_dir / 'feature_importance_{}.csv'.format(target),
            index=False
        )

        # Per-target model-native importance CSV
        if result['best_result'].feature_importances:
            imp_df = pd.DataFrame([
                {'feature': k, 'importance': v}
                for k, v in result['best_result'].feature_importances.items()
            ])
            imp_df.to_csv(
                output_dir / 'reports' / 'feature_importance_{}.csv'.format(target),
                index=False
            )

        # Save models for primary target
        if target == args.target:
            result['trainer'].save_models(str(output_dir / 'models'))
            preprocessor_path = output_dir / 'models' / 'preprocessor.joblib'
            joblib.dump(result['preprocessor'], preprocessor_path)
            print("\n  Preprocessor saved to: {}".format(preprocessor_path))

        # Per-target print summary
        g = result['gen_gap']
        print("\n  Summary for {}:".format(target))
        print("    Best model:  {}".format(result['best_name']))
        print("    Train RMSE:  {:.3f}".format(result['best_result'].train_scores['rmse']))
        print("    CV RMSE:     {:.3f}".format(g['cv_rmse']))
        print("    RMSE ratio:  {:.1f}x ({})".format(g['rmse_ratio'], g['severity']))

    # ==================================================================
    # STEP 4: Per-target visualisations (plots 08-10)
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 4: MODEL VISUALISATIONS")
    print("=" * 60)

    for target, result in all_target_results.items():
        if result is None:
            continue
        print("  Generating plots for {}...".format(target))

        # Match batch_ids to samples that survived (non-null target)
        target_batch_ids = batch_ids
        if batch_ids is not None and target in df_eng.columns:
            valid_mask = df_eng[target].notna()
            target_batch_ids = [bid for bid, valid in zip(batch_ids, valid_mask) if valid]

        viz.plot_08_predictions(
            target, result['y_actual'], result['y_pred'],
            batch_ids=target_batch_ids,
        )
        viz.plot_09_residuals(target, result['y_actual'], result['y_pred'])
        viz.plot_10_importance(target, result['perm_imp'])

    # ==================================================================
    # STEP 5: Cross-target visualisations (plots 11, 14, 15)
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 5: CROSS-TARGET ANALYSIS")
    print("=" * 60)

    primary_result = all_target_results.get(args.target)

    # Plot 11: Specimen similarity (PCA on primary target features)
    if primary_result is not None:
        X_np = (primary_result['X'].values
                if isinstance(primary_result['X'], pd.DataFrame)
                else primary_result['X'])
        quality_scores = primary_result['y_actual']
        viz.plot_11_specimen_similarity(X_np, batch_ids=batch_ids,
                                        quality_scores=quality_scores)

    # Plot 14: Learning curves per target
    for target, result in all_target_results.items():
        if result is None:
            continue
        print("  Generating learning curve for {}...".format(target))
        _, best_model = result['trainer'].get_best_model()
        X_np = (result['X'].values
                if isinstance(result['X'], pd.DataFrame) else result['X'])
        y_np = (result['y'].values
                if isinstance(result['y'], pd.Series) else result['y'])

        lc = generate_learning_curves(
            best_model, X_np, y_np,
            output_dir=None, verbose=False,
        )
        viz.plot_14_learning_curve(
            target, lc['sizes'], lc['train_rmse'], lc['cv_rmse'],
        )

    # Plot 15: Multi-target summary
    summary_data = {}
    for target, result in all_target_results.items():
        if result is None:
            continue
        g = result['gen_gap']
        summary_data[target] = {
            'train_r2': result['best_result'].train_scores.get('r2', 0),
            'train_rmse': result['best_result'].train_scores.get('rmse', 0),
            'cv_rmse': g['cv_rmse'],
            'rmse_ratio': g['rmse_ratio'],
        }
    if summary_data:
        viz.plot_15_multi_target_summary(summary_data)

    # ==================================================================
    # STEP 6: Uncertainty quantification (primary target)
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 6: UNCERTAINTY QUANTIFICATION")
    print("=" * 60)

    if primary_result is not None:
        trainer = primary_result['trainer']
        X_train = primary_result['X']
        y_np = primary_result['y_actual']

        preds, lower, upper = trainer.predict_with_uncertainty(
            X_train, model_name='gaussian_process', confidence=0.95,
        )
        print("\nGPR predictions with 95% prediction intervals:")
        print("{:>8} {:>10} {:>8} {:>8}".format('Actual', 'Predicted', 'Lower', 'Upper'))
        for a, p, lo, hi in zip(y_np, preds, lower, upper):
            flag = ' ' if lo <= a <= hi else ' *'
            print("{:>8.1f} {:>10.1f} {:>8.1f} {:>8.1f}{}".format(a, p, lo, hi, flag))

    # ==================================================================
    # STEP 7: Experimental recommendations (primary target)
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 7: EXPERIMENTAL GUIDANCE")
    print("=" * 60)

    if primary_result is not None:
        advisor = ExperimentalDesignAdvisor(
            primary_result['model_results'],
            primary_result['perm_imp'],
        )
        recs = advisor.generate_experimental_recommendations()
        print(recs)
        nva = advisor.suggest_northern_virginia_optimization()
        print(nva)

        with open(output_dir / 'reports' / 'experimental_recommendations.txt', 'w') as f:
            f.write(recs)
            f.write("\n\n")
            f.write(nva)

    # ==================================================================
    # STEP 8: Save feature engineer and model comparison
    # ==================================================================
    print("\n" + "=" * 60)
    print("STEP 8: SAVING OUTPUTS")
    print("=" * 60)

    # Feature engineer pickle
    fe_data = {
        'engineered_feature_names': list(df_eng.columns),
        'raw_feature_count': len(df_raw.columns),
        'engineered_feature_count': len(df_eng.columns),
        'create_engineered_features': create_engineered_features,
    }
    fe_path = output_dir / 'feature_engineer.pkl'
    with open(fe_path, 'wb') as f:
        pickle.dump(fe_data, f)
    print("  Feature engineer saved to: {}".format(fe_path))

    # Model comparison table
    if primary_result is not None:
        comparison_df = generate_model_comparison_table(primary_result['model_results'])
        print("\n--- Model Comparison ({}) ---".format(args.target))
        print(comparison_df.to_string(index=False))

    # ==================================================================
    # STEP 9: Validation (optional)
    # ==================================================================
    validation_results = {}
    if args.validate and primary_result is not None:
        validation_results = run_validation(
            primary_result['trainer'],
            primary_result['preprocessor'],
            args.validate,
            output_dir,
            verbose=verbose,
        )

    # ==================================================================
    # STEP 10: Summary report + JSON export
    # ==================================================================
    generate_summary_report(all_target_results, args.target,
                            validation_results, output_dir)

    # JSON export
    results_json = {
        'training_samples': primary_result['n_samples'] if primary_result else 0,
        'training_features': primary_result['n_features'] if primary_result else 0,
        'best_model': primary_result['best_name'] if primary_result else '',
        'multi_target_results': {},
    }

    for target, result in all_target_results.items():
        if result is None:
            continue
        g = result['gen_gap']
        results_json['multi_target_results'][target] = {
            'best_model': result['best_name'],
            'n_samples': result['n_samples'],
            'train_r2': result['best_result'].train_scores.get('r2'),
            'train_rmse': result['best_result'].train_scores.get('rmse'),
            'cv_rmse': g['cv_rmse'],
            'rmse_ratio': g['rmse_ratio'],
            'severity': g['severity'],
        }

    if primary_result:
        results_json['permutation_importance'] = primary_result.get('perm_imp', {})
        results_json['feature_importance'] = primary_result['best_result'].feature_importances or {}
        results_json['generalization_gap'] = primary_result['gen_gap']

        if 'gaussian_process' in primary_result['trainer'].models:
            preds, lower, upper = primary_result['trainer'].predict_with_uncertainty(
                primary_result['X'], model_name='gaussian_process', confidence=0.95,
            )
            results_json['gpr_uncertainty'] = {
                'predictions': preds.tolist(),
                'lower_95': lower.tolist(),
                'upper_95': upper.tolist(),
            }

    results_json['model_comparison'] = (
        generate_model_comparison_table(primary_result['model_results']).to_dict()
        if primary_result else {}
    )

    if validation_results:
        results_json['validation'] = {
            'n_samples': validation_results['validation_samples'],
            'has_targets': validation_results.get('has_targets', False),
        }
        if 'evaluation' in validation_results:
            results_json['validation']['metrics'] = {
                'rmse': validation_results['evaluation']['rmse'],
                'mae': validation_results['evaluation']['mae'],
            }

    save_results_to_json(results_json, str(output_dir / 'reports' / 'results.json'))

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("Results saved to: {}".format(output_dir))
    print("=" * 70 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
