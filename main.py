"""Master runner for Stress-Induced Speech Analysis for Deception Probability Estimation.

Usage
-----
  python main.py                          # Full pipeline
  python main.py --skip-dataset           # Use existing audio files
  python main.py --skip-training          # Skip model training, use saved models
  python main.py --report-only            # Generate report from saved artefacts
  python main.py --no-dashboard           # Skip interactive dashboard
"""

import argparse
import sys
import traceback
from pathlib import Path

# Ensure project root is on PYTHONPATH
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import (
    METADATA_CSV,
    FEATURES_CSV,
    LSTM_SEQUENCES_NPY,
    MODELS_DIR,
    VISUALIZATIONS_DIR,
    REPORTS_DIR,
    RANDOM_SEED,
)
from utils.helpers import (
    print_section_header,
    format_results_table,
    set_random_seeds,
    ensure_dir,
)


# ---------------------------------------------------------------------------
# Pipeline step functions
# ---------------------------------------------------------------------------


def step_generate_dataset() -> None:
    """Step 1: Generate the synthetic audio dataset."""
    from dataset.generate_synthetic_dataset import generate_dataset
    generate_dataset()


def step_extract_features() -> None:
    """Step 2: Extract features from all audio files."""
    from features.feature_extractor import process_dataset
    process_dataset()


def step_train_classical() -> dict:
    """Step 3: Train and save all classical classifiers.

    Returns:
        Dict with 'models', 'results', 'data' keys.
    """
    from training.train_classical import run_classical_training
    return run_classical_training()


def step_train_lstm() -> dict:
    """Step 4: Train and save the LSTM model.

    Returns:
        Dict with 'model', 'results', 'history' keys.
    """
    from training.train_lstm import run_lstm_training
    return run_lstm_training()


def step_run_ensemble(
    classical_results: dict = None, lstm_results: dict = None
) -> dict:
    """Step 5: Run ensemble evaluation.

    Args:
        classical_results: Output from step_train_classical.
        lstm_results: Output from step_train_lstm.

    Returns:
        Ensemble evaluation metrics dict.
    """
    import numpy as np
    from models.ensemble_model import EnsembleModel

    X_test = np.load(str(MODELS_DIR / "X_test.npy"))
    y_test = np.load(str(MODELS_DIR / "y_test.npy"))

    if classical_results:
        classical = classical_results["models"]
    else:
        from models.classical_models import ClassicalModels
        classical = ClassicalModels()
        classical.load_models(MODELS_DIR)

    lstm = None
    X_test_seq = None
    lstm_path = MODELS_DIR / "lstm_model.h5"
    if lstm_path.exists():
        from models.lstm_model import LSTMModel
        lstm = LSTMModel()
        lstm.load(MODELS_DIR)
        seq_path = MODELS_DIR / "X_test_seq.npy"
        if seq_path.exists():
            X_test_seq = np.load(str(seq_path))

    ensemble = EnsembleModel(classical_models=classical, lstm_model=lstm)
    results = ensemble.evaluate(X_test, y_test, X_test_seq)
    print(
        f"\n  Ensemble  "
        f"Acc={results['accuracy']:.4f}  "
        f"F1={results['f1']:.4f}  "
        f"AUC={results['roc_auc']:.4f}"
    )
    return results


def step_evaluate() -> dict:
    """Step 6: Full evaluation — ROC curves, confusion matrices, SHAP.

    Returns:
        Evaluation output dict.
    """
    from training.evaluate import run_full_evaluation
    return run_full_evaluation()


def step_feature_plots() -> None:
    """Step 7: Generate all feature visualisation plots."""
    from visualization.plot_features import generate_all_feature_plots
    generate_all_feature_plots()


def step_results_plots(eval_results: dict = None) -> None:
    """Step 8: Generate results visualisation plots.

    Args:
        eval_results: Evaluation results dict from step_evaluate.
    """
    import joblib
    from visualization.plot_results import generate_results_plots

    feature_names = []
    fn_path = MODELS_DIR / "feature_names.pkl"
    if fn_path.exists():
        feature_names = joblib.load(str(fn_path))

    results = {}
    if eval_results and "results" in eval_results:
        results = eval_results["results"]

    generate_results_plots(results, feature_names)


def step_dashboard(eval_results: dict = None) -> None:
    """Step 9: Build the interactive Plotly dashboard.

    Args:
        eval_results: Evaluation results dict.
    """
    import joblib
    import numpy as np
    from visualization.stress_analysis_dashboard import build_dashboard

    results = {}
    feature_names = []
    importances = None

    if eval_results and "results" in eval_results:
        results = eval_results["results"]

    fn_path = MODELS_DIR / "feature_names.pkl"
    if fn_path.exists():
        feature_names = joblib.load(str(fn_path))

    for mname in ["XGBoost", "RandomForest"]:
        mpath = MODELS_DIR / f"{mname}.pkl"
        if mpath.exists():
            try:
                model = joblib.load(str(mpath))
                if hasattr(model, "feature_importances_"):
                    importances = model.feature_importances_
                    break
            except Exception:
                pass

    build_dashboard(
        results=results,
        feature_names=feature_names,
        importances=importances,
        open_browser=False,  # Don't auto-open in headless envs
    )


def step_generate_report(eval_results: dict = None) -> None:
    """Step 10: Generate the PDF report.

    Args:
        eval_results: Evaluation results dict.
    """
    from reports.generate_report import generate_report

    results = None
    if eval_results and "results" in eval_results:
        results = eval_results["results"]

    generate_report(results=results)


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------


def print_final_summary(eval_results: dict = None) -> None:
    """Print a final summary table with deception probability estimates.

    Args:
        eval_results: Evaluation results dict.
    """
    import numpy as np

    print_section_header("FINAL RESULTS SUMMARY")

    if eval_results is None or "results" not in eval_results:
        print("  No evaluation results available.")
        return

    results = eval_results["results"]
    print(format_results_table(results))

    # Show deception probability estimates on a few test samples
    print("\n  Sample Deception Probability Estimates (first 10 test samples)")
    print(f"  {'Sample':>8}  {'True Label':>12}  {'Est. Prob':>10}  {'Verdict':>12}")
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}  {'-'*12}")

    from utils.helpers import get_deception_label

    # Use best-available model for sample predictions
    for mname in ["Ensemble", "XGBoost", "RandomForest", "SVM"]:
        if mname in results and results[mname].get("y_proba"):
            y_proba = np.array(results[mname]["y_proba"])
            y_true = np.array(
                results[mname].get("y_pred", np.round(y_proba).astype(int))
            )
            try:
                y_true_loaded = np.load(str(MODELS_DIR / "y_test.npy"))
            except Exception:
                y_true_loaded = y_true

            for i in range(min(10, len(y_proba))):
                prob = y_proba[i]
                true_lbl = "Truthful" if y_true_loaded[i] == 0 else "Deceptive"
                verdict = get_deception_label(prob)
                print(f"  {i:>8}  {true_lbl:>12}  {prob:>10.4f}  {verdict:>12}")
            break

    if "best_model" in (eval_results or {}):
        print(f"\n  Best model: {eval_results['best_model']}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed namespace with flags.
    """
    parser = argparse.ArgumentParser(
        description="Stress-Induced Speech Analysis — Full ML Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--skip-dataset",
        action="store_true",
        help="Skip synthetic dataset generation (use existing audio files).",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training; load saved models from disk.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate PDF report and dashboard from saved artefacts only.",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Skip the interactive Plotly dashboard generation.",
    )
    parser.add_argument(
        "--no-lstm",
        action="store_true",
        help="Skip LSTM training (faster run for testing).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Orchestrate the full end-to-end pipeline."""
    args = parse_args()
    set_random_seeds(RANDOM_SEED)

    ensure_dir(VISUALIZATIONS_DIR)
    ensure_dir(REPORTS_DIR)
    ensure_dir(MODELS_DIR)

    eval_results = None
    classical_output = None
    lstm_output = None

    # ------------------------------------------------------------------
    # REPORT-ONLY shortcut
    # ------------------------------------------------------------------
    if args.report_only:
        print_section_header("REPORT-ONLY MODE")
        try:
            eval_results = step_evaluate()
        except Exception as exc:
            print(f"  Evaluation failed: {exc}")
        if not args.no_dashboard:
            try:
                step_dashboard(eval_results)
            except Exception as exc:
                print(f"  Dashboard failed: {exc}")
        step_generate_report(eval_results)
        print_final_summary(eval_results)
        return

    # ------------------------------------------------------------------
    # STEP 1: DATASET GENERATION
    # ------------------------------------------------------------------
    if not args.skip_dataset:
        print_section_header("STEP 1 / 10 — GENERATING SYNTHETIC DATASET")
        step_generate_dataset()
    else:
        print_section_header("STEP 1 / 10 — DATASET GENERATION (SKIPPED)")
        if not Path(METADATA_CSV).exists():
            print("  ERROR: metadata.csv not found. Cannot skip dataset generation.")
            sys.exit(1)

    # ------------------------------------------------------------------
    # STEP 2: FEATURE EXTRACTION
    # ------------------------------------------------------------------
    print_section_header("STEP 2 / 10 — EXTRACTING FEATURES")
    if Path(FEATURES_CSV).exists() and args.skip_dataset:
        print(f"  Features CSV already exists: {FEATURES_CSV} — skipping.")
    else:
        step_extract_features()

    if not Path(FEATURES_CSV).exists():
        print("  ERROR: Feature extraction failed. Exiting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # STEP 3 & 4: TRAINING
    # ------------------------------------------------------------------
    if not args.skip_training:
        print_section_header("STEP 3 / 10 — TRAINING CLASSICAL MODELS")
        try:
            classical_output = step_train_classical()
        except Exception as exc:
            print(f"  Classical training error: {exc}")
            traceback.print_exc()

        if not args.no_lstm and Path(LSTM_SEQUENCES_NPY).exists():
            print_section_header("STEP 4 / 10 — TRAINING LSTM MODEL")
            try:
                lstm_output = step_train_lstm()
            except Exception as exc:
                print(f"  LSTM training error (non-fatal): {exc}")
        else:
            print_section_header("STEP 4 / 10 — LSTM TRAINING (SKIPPED)")
    else:
        print_section_header("STEPS 3-4 / 10 — TRAINING (SKIPPED)")
        if not (MODELS_DIR / "SVM.pkl").exists():
            print("  WARNING: No saved models found. Results may be empty.")

    # ------------------------------------------------------------------
    # STEP 5: ENSEMBLE
    # ------------------------------------------------------------------
    print_section_header("STEP 5 / 10 — RUNNING ENSEMBLE")
    try:
        step_run_ensemble(classical_output, lstm_output)
    except Exception as exc:
        print(f"  Ensemble step error (non-fatal): {exc}")

    # ------------------------------------------------------------------
    # STEP 6: FULL EVALUATION
    # ------------------------------------------------------------------
    print_section_header("STEP 6 / 10 — FULL EVALUATION")
    try:
        eval_results = step_evaluate()
    except Exception as exc:
        print(f"  Evaluation error: {exc}")
        traceback.print_exc()

    # ------------------------------------------------------------------
    # STEP 7: FEATURE PLOTS
    # ------------------------------------------------------------------
    print_section_header("STEP 7 / 10 — FEATURE VISUALISATIONS")
    try:
        step_feature_plots()
    except Exception as exc:
        print(f"  Feature plots error (non-fatal): {exc}")

    # ------------------------------------------------------------------
    # STEP 8: RESULTS PLOTS
    # ------------------------------------------------------------------
    print_section_header("STEP 8 / 10 — RESULTS VISUALISATIONS")
    try:
        step_results_plots(eval_results)
    except Exception as exc:
        print(f"  Results plots error (non-fatal): {exc}")

    # ------------------------------------------------------------------
    # STEP 9: DASHBOARD
    # ------------------------------------------------------------------
    if not args.no_dashboard:
        print_section_header("STEP 9 / 10 — INTERACTIVE DASHBOARD")
        try:
            step_dashboard(eval_results)
        except Exception as exc:
            print(f"  Dashboard error (non-fatal): {exc}")
    else:
        print_section_header("STEP 9 / 10 — DASHBOARD (SKIPPED)")

    # ------------------------------------------------------------------
    # STEP 10: PDF REPORT
    # ------------------------------------------------------------------
    print_section_header("STEP 10 / 10 — PDF REPORT")
    try:
        step_generate_report(eval_results)
    except Exception as exc:
        print(f"  Report generation error (non-fatal): {exc}")

    # ------------------------------------------------------------------
    # FINAL SUMMARY
    # ------------------------------------------------------------------
    print_final_summary(eval_results)
    print_section_header("PIPELINE COMPLETE")
    print(f"  Visualisations : {VISUALIZATIONS_DIR}")
    print(f"  Models         : {MODELS_DIR}")
    print(f"  Reports        : {REPORTS_DIR}")
    print(f"  Dashboard      : {REPORTS_DIR / 'stress_analysis_dashboard.html'}")
    print(f"  PDF Report     : {REPORTS_DIR / 'deception_analysis_report.pdf'}")


if __name__ == "__main__":
    main()
