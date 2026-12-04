"""Validation-tuned Random Forest and XGBoost training for PTB-XL features.

The test fold is read only for the final evaluation after model and threshold
selection. The implementation reuses the project's loaders, wrappers, and
metric/reporting functions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_multilabel_metrics, format_metrics_summary, save_confusion_matrices_plot, save_metrics_json, save_per_label_csv
from models.random_forest import RandomForestECGModel
from models.xgboost_model import XGBoostECGModel
from preprocessing.prepare_labels import DIAGNOSTIC_CLASSES, extract_multilabel_targets
from training.train_ml import load_feature_splits


def tune_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    grid = np.arange(0.10, 0.91, 0.02)
    thresholds = np.full(y_true.shape[1], 0.5, dtype=float)
    details: list[dict[str, Any]] = []
    for idx, name in enumerate(DIAGNOSTIC_CLASSES):
        best = None
        for threshold in grid:
            pred = (probabilities[:, idx] >= threshold).astype(int)
            score = float(f1_score(y_true[:, idx], pred, zero_division=0))
            candidate = (score, float(threshold))
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        assert best is not None
        thresholds[idx] = best[1]
        details.append({"class": name, "threshold": best[1], "validation_f1": best[0]})
    return thresholds, {"grid": [float(x) for x in grid], "per_class": details}


def metrics_at_thresholds(y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray) -> dict[str, Any]:
    predictions = (probabilities >= thresholds[None, :]).astype(int)
    return compute_multilabel_metrics(y_true, predictions, probabilities, class_names=DIAGNOSTIC_CLASSES)


def fit_and_select_rf(X_train, y_train, X_val, y_val, feature_names, seed):
    candidates = [
        {"n_estimators": 300, "max_depth": 18, "min_samples_split": 4, "min_samples_leaf": 2},
        {"n_estimators": 400, "max_depth": 14, "min_samples_split": 4, "min_samples_leaf": 2},
    ]
    best = None
    tuning = []
    for params in candidates:
        model = RandomForestECGModel(**params, random_state=seed, n_jobs=2, feature_names=feature_names, class_names=DIAGNOSTIC_CLASSES)
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)
        thresholds, threshold_info = tune_thresholds(y_val, val_prob)
        val_metrics = metrics_at_thresholds(y_val, val_prob, thresholds)
        entry = {"params": params, "validation_macro_f1": val_metrics["macro_f1"], "thresholds": thresholds.tolist(), "threshold_tuning": threshold_info}
        tuning.append(entry)
        if best is None or entry["validation_macro_f1"] > best["validation_macro_f1"]:
            best = {"model": model, **entry}
    assert best is not None
    return best, tuning


def fit_and_select_xgb(X_train, y_train, X_val, y_val, feature_names, seed):
    candidates = [
        {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85},
        {"n_estimators": 500, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.90, "colsample_bytree": 0.90},
    ]
    best = None
    tuning = []
    for params in candidates:
        model = XGBoostECGModel(**params, random_state=seed, n_jobs=2, feature_names=feature_names, class_names=DIAGNOSTIC_CLASSES)
        model.fit(X_train, y_train, X_val=X_val, Y_val=y_val, early_stopping_rounds=30, verbose=False)
        val_prob = model.predict_proba(X_val)
        thresholds, threshold_info = tune_thresholds(y_val, val_prob)
        val_metrics = metrics_at_thresholds(y_val, val_prob, thresholds)
        entry = {"params": params, "validation_macro_f1": val_metrics["macro_f1"], "thresholds": thresholds.tolist(), "threshold_tuning": threshold_info}
        tuning.append(entry)
        if best is None or entry["validation_macro_f1"] > best["validation_macro_f1"]:
            best = {"model": model, **entry}
    assert best is not None
    return best, tuning


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--scp-statements", type=Path, required=True)
    parser.add_argument("--saved-models-dir", type=Path, default=PROJECT_ROOT / "saved_models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df, val_df, test_df, feature_cols = load_feature_splits(args.features_csv, args.scp_statements)
    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = extract_multilabel_targets(train_df)
    y_val = extract_multilabel_targets(val_df)
    y_test = extract_multilabel_targets(test_df)
    print(f"Features={len(feature_cols)}; train={len(train_df)}; val={len(val_df)}; test={len(test_df)}", flush=True)

    rf_best, rf_tuning = fit_and_select_rf(X_train, y_train, X_val, y_val, feature_cols, args.seed)
    rf_thresholds = np.asarray(rf_best["thresholds"], dtype=float)
    # Refit the selected RF on train+validation only; test remains untouched.
    X_fit = np.concatenate([X_train, X_val]); y_fit = np.concatenate([y_train, y_val])
    rf_final = RandomForestECGModel(**rf_best["params"], random_state=args.seed, n_jobs=2, feature_names=feature_cols, class_names=DIAGNOSTIC_CLASSES)
    rf_final.fit(X_fit, y_fit)
    rf_test_prob = rf_final.predict_proba(X_test)
    rf_test_metrics = metrics_at_thresholds(y_test, rf_test_prob, rf_thresholds)
    rf_path = rf_final.save(args.saved_models_dir / "random_forest.joblib")
    rf_report = {"model": "random_forest_multilabel", "artifact_path": str(rf_path), "feature_count": len(feature_cols), "feature_names": feature_cols, "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}, "selected_params": rf_best["params"], "validation_tuning": rf_tuning, "selected_thresholds": dict(zip(DIAGNOSTIC_CLASSES, rf_thresholds.tolist())), "test_metrics": rf_test_metrics, "top_features": rf_final.get_feature_importance(top_k=20)}
    save_metrics_json(rf_report, args.reports_dir / "random_forest_report.json")
    save_per_label_csv(rf_test_metrics, args.reports_dir / "random_forest_per_label_metrics.csv")
    save_confusion_matrices_plot(rf_test_metrics, "Random Forest", args.reports_dir / "random_forest_confusion_matrices.png")
    print(format_metrics_summary("Random Forest (Fold 10 Test)", rf_test_metrics), flush=True)

    xgb_best, xgb_tuning = fit_and_select_xgb(X_train, y_train, X_val, y_val, feature_cols, args.seed)
    xgb_thresholds = np.asarray(xgb_best["thresholds"], dtype=float)
    xgb_final = XGBoostECGModel(**xgb_best["params"], random_state=args.seed, n_jobs=2, feature_names=feature_cols, class_names=DIAGNOSTIC_CLASSES)
    xgb_final.fit(X_fit, y_fit, X_val=None, Y_val=None, early_stopping_rounds=None, verbose=False)
    xgb_test_prob = xgb_final.predict_proba(X_test)
    xgb_test_metrics = metrics_at_thresholds(y_test, xgb_test_prob, xgb_thresholds)
    xgb_path = xgb_final.save(args.saved_models_dir / "xgboost_model.joblib")
    xgb_report = {"model": "xgboost_multilabel", "artifact_path": str(xgb_path), "feature_count": len(feature_cols), "feature_names": feature_cols, "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}, "selected_params": xgb_best["params"], "validation_tuning": xgb_tuning, "selected_thresholds": dict(zip(DIAGNOSTIC_CLASSES, xgb_thresholds.tolist())), "test_metrics": xgb_test_metrics, "top_features": xgb_final.get_feature_importance(top_k=20)}
    save_metrics_json(xgb_report, args.reports_dir / "xgboost_report.json")
    save_per_label_csv(xgb_test_metrics, args.reports_dir / "xgboost_per_label_metrics.csv")
    save_confusion_matrices_plot(xgb_test_metrics, "XGBoost", args.reports_dir / "xgboost_confusion_matrices.png")
    print(format_metrics_summary("XGBoost (Fold 10 Test)", xgb_test_metrics), flush=True)

    cnn_report_path = args.reports_dir / "cnn_training_report.json"
    cnn_report = json.loads(cnn_report_path.read_text(encoding="utf-8")) if cnn_report_path.is_file() else {}
    comparison = {"scope": "Final fold-10 evaluation; RF/XGBoost tuning used train folds 1-8 and validation fold 9 only.", "models": {"1d_cnn": {"test_metrics": cnn_report.get("test_metrics"), "artifact_path": cnn_report.get("artifact_path")}, "random_forest": rf_report, "xgboost": xgb_report}}
    save_metrics_json(comparison, args.reports_dir / "ml_model_comparison_report.json")
    lines = ["# CNN, Random Forest, and XGBoost comparison", "", "Test metrics are evaluated on untouched PTB-XL fold 10. RF/XGBoost hyperparameters and class thresholds were selected using folds 1–8 plus fold 9 only.", "", "| Model | Macro F1 | Micro F1 | Macro precision | Macro recall | Macro AUROC | Macro sensitivity | Macro specificity |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, payload in comparison["models"].items():
        m = payload.get("test_metrics") or {}
        lines.append(f"| {name} | {m.get('macro_f1', 'n/a'):.4f} | {m.get('micro_f1', 'n/a'):.4f} | {m.get('macro_precision', 'n/a'):.4f} | {m.get('macro_recall', 'n/a'):.4f} | {m.get('macro_auroc', 'n/a'):.4f} | {m.get('macro_sensitivity', 'n/a'):.4f} | {m.get('macro_specificity', 'n/a'):.4f} |" if isinstance(m.get('macro_f1'), (int, float)) else f"| {name} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
    lines.extend(["", "These are dataset evaluation metrics, not clinical accuracy claims."])
    (args.reports_dir / "ml_model_comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
