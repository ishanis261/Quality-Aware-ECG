"""Restore only the missing report-configured PTB-XL Random Forest artifact."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.inference_pipeline import analyze_ecg_signal
from deployment.predict import CLASS_NAMES, ECGModelBundle
from evaluation.metrics import compute_multilabel_metrics
from models.random_forest import RandomForestECGModel
from models.xgboost_model import XGBoostECGModel
from preprocessing.prepare_labels import DIAGNOSTIC_CLASSES, extract_multilabel_targets
from src.ecg_loader import load_ptbxl_record
from training.train_ml import load_feature_splits
from training.train_ml_tuned import fit_and_select_rf, metrics_at_thresholds


def _metrics_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_metrics_equal(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_metrics_equal(left, right) for left, right in zip(actual, expected))
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(actual, (int, float)) and bool(
            np.isclose(float(actual), float(expected), rtol=0.0, atol=1e-12)
        )
    return actual == expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ml_features" / "ptbxl_full_features_rf_restore.partial.csv",
    )
    parser.add_argument("--saved-models-dir", type=Path, default=PROJECT_ROOT / "saved_models")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "random_forest_report.json")
    parser.add_argument(
        "--validation-tuning-only",
        action="store_true",
        help="Run and report validation tuning without final refit, test evaluation, or artifact save.",
    )
    args = parser.parse_args()

    artifact_path = args.saved_models_dir / "random_forest.joblib"
    if artifact_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing trained model: {artifact_path}")
    if tuple(DIAGNOSTIC_CLASSES) != CLASS_NAMES:
        raise ValueError(f"Training class order does not match inference: {DIAGNOSTIC_CLASSES}")

    started = time.perf_counter()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    train_df, val_df, test_df, feature_names = load_feature_splits(args.features_csv)
    if len(feature_names) != 183 or feature_names != report.get("feature_names"):
        raise ValueError("Extracted feature count/order does not match the saved Random Forest report.")
    if report.get("feature_count") != len(feature_names):
        raise ValueError("Saved Random Forest report feature_count does not match its feature list.")
    expected_splits = report.get("split_sizes", {})
    actual_splits = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
    if actual_splits != expected_splits:
        raise ValueError(f"PTB-XL patient-wise split sizes differ from the report: {actual_splits}")

    xgb_path = args.saved_models_dir / "xgboost_model.joblib"
    baseline = XGBoostECGModel.load(xgb_path)
    if list(baseline.feature_names or []) != feature_names:
        raise ValueError("Extracted feature ordering does not match the existing XGBoost inference contract.")
    if list(baseline.class_names or []) != list(CLASS_NAMES):
        raise ValueError("Existing XGBoost class order does not match the report classes.")
    print(
        f"Preflight passed: features={len(feature_names)}, splits={actual_splits}; "
        f"duration_seconds={time.perf_counter() - started:.2f}",
        flush=True,
    )

    x_train = train_df[feature_names].to_numpy(dtype=np.float32)
    x_val = val_df[feature_names].to_numpy(dtype=np.float32)
    x_test = test_df[feature_names].to_numpy(dtype=np.float32)
    y_train = extract_multilabel_targets(train_df)
    y_val = extract_multilabel_targets(val_df)
    y_test = extract_multilabel_targets(test_df)
    tuning_started = time.perf_counter()
    best, tuning = fit_and_select_rf(
        x_train,
        y_train,
        x_val,
        y_val,
        feature_names,
        seed=42,
    )
    expected_tuning = report.get("validation_tuning", [])
    diagnostics = []
    for index, actual in enumerate(tuning):
        expected = expected_tuning[index] if index < len(expected_tuning) else {}
        expected_thresholds = [
            entry["threshold"]
            for entry in expected.get("threshold_tuning", {}).get("per_class", [])
        ]
        actual_thresholds = actual["thresholds"]
        diagnostics.append(
            {
                "candidate": index + 1,
                "actual_params": actual["params"],
                "expected_params": expected.get("params"),
                "actual_validation_macro_f1": actual["validation_macro_f1"],
                "expected_validation_macro_f1": expected.get("validation_macro_f1"),
                "validation_macro_f1_difference": (
                    actual["validation_macro_f1"] - expected["validation_macro_f1"]
                    if "validation_macro_f1" in expected
                    else None
                ),
                "actual_thresholds": actual_thresholds,
                "expected_thresholds": expected_thresholds,
                "threshold_differences": (
                    [
                        actual_value - expected_value
                        for actual_value, expected_value in zip(
                            actual_thresholds, expected_thresholds
                        )
                    ]
                    if len(actual_thresholds) == len(expected_thresholds)
                    else None
                ),
            }
        )
    print(
        json.dumps(
            {
                "validation_tuning_diagnostics": diagnostics,
                "selected_params": best["params"],
                "report_selected_params": report.get("selected_params"),
            },
            indent=2,
        ),
        flush=True,
    )
    if best["params"] != report.get("selected_params"):
        raise ValueError(f"Selected Random Forest parameters differ from the report: {best['params']}")
    if len(tuning) != len(expected_tuning):
        raise ValueError("Number of Random Forest tuning candidates differs from the report.")
    for actual, expected in zip(tuning, expected_tuning):
        if actual["params"] != expected.get("params"):
            raise ValueError("Random Forest tuning candidate order differs from the report.")
        if not np.isclose(
            actual["validation_macro_f1"],
            expected.get("validation_macro_f1", np.nan),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("Validation macro F1 does not reproduce the saved report.")
        if not np.allclose(
            actual["thresholds"],
            [entry["threshold"] for entry in expected.get("threshold_tuning", {}).get("per_class", [])],
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("Validation-selected thresholds do not reproduce the saved report.")

    report_thresholds = np.asarray(
        [report["selected_thresholds"][name] for name in CLASS_NAMES],
        dtype=float,
    )
    if not np.allclose(best["thresholds"], report_thresholds, rtol=0.0, atol=1e-12):
        raise ValueError("Selected validation thresholds differ from the thresholds used by inference.")
    print(
        f"Two-candidate tuning passed: params={best['params']}; thresholds={report_thresholds.tolist()}; "
        f"duration_seconds={time.perf_counter() - tuning_started:.2f}",
        flush=True,
    )
    if args.validation_tuning_only:
        print("Validation-tuning-only mode complete; final refit and artifact save skipped.", flush=True)
        return

    refit_started = time.perf_counter()
    x_fit = np.concatenate([x_train, x_val])
    y_fit = np.concatenate([y_train, y_val])
    final_model = RandomForestECGModel(
        **best["params"],
        random_state=42,
        n_jobs=2,
        feature_names=feature_names,
        class_names=CLASS_NAMES,
    )
    final_model.fit(x_fit, y_fit)
    test_probabilities = final_model.predict_proba(x_test)
    test_metrics = metrics_at_thresholds(y_test, test_probabilities, report_thresholds)
    metrics_reproduced = _metrics_equal(test_metrics, report.get("test_metrics"))
    print(
        f"Train+validation refit and untouched fold-10 evaluation passed: "
        f"macro_f1={test_metrics['macro_f1']:.12f}; macro_auroc={test_metrics['macro_auroc']:.12f}; "
        f"all_report_metrics_reproduced={metrics_reproduced}; "
        f"duration_seconds={time.perf_counter() - refit_started:.2f}",
        flush=True,
    )
    if not metrics_reproduced:
        raise ValueError("Fold-10 test metrics do not reproduce the archived Random Forest report.")

    if list(final_model.feature_names or []) != feature_names:
        raise ValueError("Trained Random Forest feature metadata changed during refit.")
    if list(final_model.class_names or []) != list(CLASS_NAMES):
        raise ValueError("Trained Random Forest class metadata changed during refit.")
    if final_model.classifier.n_outputs_ != len(CLASS_NAMES):
        raise ValueError("Trained Random Forest does not have five output classes.")
    if any(not np.array_equal(estimator.classes_, np.array([0, 1])) for estimator in final_model.classifier.estimators_):
        raise ValueError("A Random Forest output estimator does not contain binary classes [0, 1].")
    if test_probabilities.shape != (len(test_df), len(CLASS_NAMES)) or not np.isfinite(test_probabilities).all():
        raise ValueError("Fold-10 Random Forest predictions have an invalid shape or non-finite values.")

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    if artifact_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing trained model: {artifact_path}")
    save_started = time.perf_counter()
    final_model.save(artifact_path)
    loaded_model = RandomForestECGModel.load(artifact_path)
    if list(loaded_model.feature_names or []) != feature_names:
        raise ValueError("Reloaded Random Forest feature names/order are incorrect.")
    if list(loaded_model.class_names or []) != list(CLASS_NAMES):
        raise ValueError("Reloaded Random Forest class order is incorrect.")
    if loaded_model.imputer.n_features_in_ != 183:
        raise ValueError("Reloaded Random Forest does not accept exactly 183 input features.")
    if not np.allclose(
        loaded_model.predict_proba(x_test[:1]),
        test_probabilities[:1],
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("Reloaded Random Forest predictions differ from the trained model.")
    print(
        f"Artifact saved and reloaded: {artifact_path}; duration_seconds={time.perf_counter() - save_started:.2f}",
        flush=True,
    )

    inference_started = time.perf_counter()
    raw_signal, sampling_rate, lead_names, units = load_ptbxl_record("records500/00000/00001_hr")
    if not all(unit.strip().lower() == "mv" for unit in units):
        raise ValueError("PTB-XL inference record is not in physical millivolt units.")
    analysis = analyze_ecg_signal(raw_signal, sampling_rate, lead_names, record_id="PTB-XL ECG 00001")
    bundle = ECGModelBundle()
    if bundle.random_forest is None:
        raise RuntimeError("ECGModelBundle did not load the newly trained Random Forest.")
    if not np.allclose(bundle.thresholds["random_forest"], report_thresholds, rtol=0.0, atol=1e-12):
        raise ValueError("ECGModelBundle did not preserve the saved Random Forest thresholds.")
    predictions = bundle.predict_all(
        analysis.model_features,
        analysis.raw_signal,
        analysis.sampling_rate,
        reliability_score=analysis.reliability_score,
    )
    rf_result = predictions["random_forest"]
    probabilities = rf_result["probabilities"][0]
    if tuple(probabilities) != CLASS_NAMES or not all(
        np.isfinite(value) and 0.0 <= value <= 1.0 for value in probabilities.values()
    ):
        raise ValueError("Real PTB-XL Random Forest inference returned invalid class probabilities.")
    print(
        f"ECGModelBundle real-record inference passed: classes={list(probabilities)}; "
        f"probabilities={probabilities}; classifications={rf_result['predictions'][0]}; "
        f"duration_seconds={time.perf_counter() - inference_started:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
