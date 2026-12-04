"""Train and evaluate a fully tuned reliability-guided XGBoost model.

This runner joins the completed record-level reliability scores to the existing
numerical feature table by ``ecg_id``. It uses PTB-XL folds 1-8 for training,
fold 9 for validation, and fold 10 once for final evaluation. Hyperparameters
and per-label thresholds are selected on train/validation data only.

All output filenames are dedicated to this full reliability run; existing
models, reports, and datasets are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    compute_multilabel_metrics,
    format_metrics_summary,
    save_confusion_matrices_plot,
    save_metrics_json,
    save_per_label_csv,
)
from models.xgboost_model import XGBoostECGModel
from preprocessing.prepare_labels import DIAGNOSTIC_CLASSES, extract_multilabel_targets
from training.train_ml import load_feature_splits


RELIABILITY_COLUMN = "reliability_score"


def tune_thresholds(
    y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select per-label thresholds using validation F1 only."""
    grid = np.arange(0.10, 0.91, 0.02)
    thresholds = np.full(y_true.shape[1], 0.5, dtype=float)
    details: list[dict[str, Any]] = []
    for idx, name in enumerate(DIAGNOSTIC_CLASSES):
        best: tuple[float, float] | None = None
        for threshold in grid:
            predictions = (probabilities[:, idx] >= threshold).astype(int)
            score = float(f1_score(y_true[:, idx], predictions, zero_division=0))
            candidate = (score, float(threshold))
            if best is None or candidate > best:
                best = candidate
        assert best is not None
        thresholds[idx] = best[1]
        details.append({"class": name, "threshold": best[1], "validation_f1": best[0]})
    return thresholds, {"grid": [float(value) for value in grid], "per_class": details}


def metrics_at_thresholds(
    y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray
) -> dict[str, Any]:
    predictions = (probabilities >= thresholds[None, :]).astype(int)
    return compute_multilabel_metrics(
        y_true, predictions, probabilities, class_names=DIAGNOSTIC_CLASSES
    )


def load_reliability_splits(
    features_csv: Path,
    reliability_csv: Path,
    scp_statements_path: Path | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Load all feature rows and join real reliability scores by ECG ID."""
    train_df, val_df, test_df, feature_cols = load_feature_splits(
        features_csv=features_csv,
        scp_statements_path=scp_statements_path,
    )
    reliability = pd.read_csv(reliability_csv)
    required = {"ecg_id", RELIABILITY_COLUMN}
    missing = required - set(reliability.columns)
    if missing:
        raise ValueError(f"Reliability CSV is missing required columns: {sorted(missing)}")
    if reliability["ecg_id"].duplicated().any():
        raise ValueError("Reliability CSV contains duplicate ecg_id values.")
    if not np.isfinite(reliability[RELIABILITY_COLUMN]).all():
        raise ValueError("Reliability scores contain non-finite values.")
    if not reliability[RELIABILITY_COLUMN].between(0.0, 1.0).all():
        raise ValueError("Reliability scores must be within [0, 1].")

    rel_map = reliability.set_index("ecg_id")[RELIABILITY_COLUMN]
    joined_parts: list[pd.DataFrame] = []
    reliability_arrays: list[np.ndarray] = []
    for part in (train_df, val_df, test_df):
        if "ecg_id" not in part.columns:
            raise ValueError("Feature table is missing ecg_id required for reliability join.")
        joined = part.copy()
        mapped = joined["ecg_id"].map(rel_map)
        if mapped.isna().any():
            raise ValueError(
                f"Missing reliability scores for {int(mapped.isna().sum())} feature rows."
            )
        joined[RELIABILITY_COLUMN] = mapped.to_numpy(dtype=np.float32)
        joined_parts.append(joined)
        reliability_arrays.append(joined[RELIABILITY_COLUMN].to_numpy(dtype=np.float32))

    return (
        joined_parts[0],
        joined_parts[1],
        joined_parts[2],
        list(feature_cols),
        (reliability_arrays[0], reliability_arrays[1], reliability_arrays[2]),
    )


def fit_and_select_xgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    reliability_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidates = [
        {
            "n_estimators": 400,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
        },
        {
            "n_estimators": 500,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
        },
    ]
    best: dict[str, Any] | None = None
    tuning: list[dict[str, Any]] = []
    for params in candidates:
        model = XGBoostECGModel(
            **params,
            random_state=seed,
            n_jobs=2,
            feature_names=feature_names,
            class_names=DIAGNOSTIC_CLASSES,
        )
        model.fit(
            x_train,
            y_train,
            X_val=x_val,
            Y_val=y_val,
            sample_weight=reliability_train,
            early_stopping_rounds=30,
            verbose=False,
        )
        val_probabilities = model.predict_proba(x_val)
        thresholds, threshold_info = tune_thresholds(y_val, val_probabilities)
        val_metrics = metrics_at_thresholds(y_val, val_probabilities, thresholds)
        entry = {
            "params": params,
            "validation_macro_f1": val_metrics["macro_f1"],
            "thresholds": thresholds.tolist(),
            "threshold_tuning": threshold_info,
        }
        tuning.append(entry)
        if best is None or entry["validation_macro_f1"] > best["validation_macro_f1"]:
            best = {"model": model, **entry}
    assert best is not None
    return best, tuning


def train_full_reliability_model(
    features_csv: Path,
    reliability_csv: Path,
    saved_models_dir: Path,
    reports_dir: Path,
    scp_statements_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    train_df, val_df, test_df, base_features, reliability_arrays = load_reliability_splits(
        features_csv, reliability_csv, scp_statements_path
    )
    model_features = [name for name in base_features if name != RELIABILITY_COLUMN]
    model_features.append(RELIABILITY_COLUMN)

    x_train = train_df[model_features].to_numpy(dtype=np.float32)
    x_val = val_df[model_features].to_numpy(dtype=np.float32)
    x_test = test_df[model_features].to_numpy(dtype=np.float32)
    y_train = extract_multilabel_targets(train_df)
    y_val = extract_multilabel_targets(val_df)
    y_test = extract_multilabel_targets(test_df)
    rel_train, rel_val, rel_test = reliability_arrays

    print(
        f"Features={len(model_features)}; train={len(train_df)}; "
        f"val={len(val_df)}; test={len(test_df)}",
        flush=True,
    )

    best, tuning = fit_and_select_xgb(
        x_train, y_train, rel_train, x_val, y_val, model_features, seed
    )
    thresholds = np.asarray(best["thresholds"], dtype=float)

    x_fit = np.concatenate([x_train, x_val])
    y_fit = np.concatenate([y_train, y_val])
    reliability_fit = np.concatenate([rel_train, rel_val])
    final_model = XGBoostECGModel(
        **best["params"],
        random_state=seed,
        n_jobs=2,
        feature_names=model_features,
        class_names=DIAGNOSTIC_CLASSES,
    )
    final_model.fit(
        x_fit,
        y_fit,
        sample_weight=reliability_fit,
        X_val=None,
        Y_val=None,
        early_stopping_rounds=None,
        verbose=False,
    )
    test_probabilities = final_model.predict_proba(x_test)
    test_metrics = metrics_at_thresholds(y_test, test_probabilities, thresholds)

    saved_models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = final_model.save(saved_models_dir / "reliability_guided_xgboost_full.joblib")
    report = {
        "model": "reliability_guided_xgboost_full",
        "artifact_path": str(model_path),
        "features_csv": str(features_csv),
        "reliability_csv": str(reliability_csv),
        "feature_count": len(model_features),
        "feature_names": model_features,
        "reliability_feature": RELIABILITY_COLUMN,
        "reliability_weighting": "sample_weight=real reliability_score, clipped nowhere",
        "split_protocol": "patient-wise PTB-XL folds 1-8 train, 9 validation, 10 test",
        "split_sizes": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "selected_params": best["params"],
        "validation_tuning": tuning,
        "selected_thresholds": dict(zip(DIAGNOSTIC_CLASSES, thresholds.tolist())),
        "test_metrics": test_metrics,
        "top_features": final_model.get_feature_importance(top_k=20),
    }
    report_path = reports_dir / "reliability_guided_full_report.json"
    save_metrics_json(report, report_path)
    save_per_label_csv(
        test_metrics, reports_dir / "reliability_guided_full_per_label_metrics.csv"
    )
    save_confusion_matrices_plot(
        test_metrics,
        "Reliability-Guided XGBoost (Full Reliability)",
        reports_dir / "reliability_guided_full_confusion_matrices.png",
    )

    existing_reports = {
        "1d_cnn": reports_dir / "cnn_training_report.json",
        "random_forest": reports_dir / "random_forest_report.json",
        "xgboost": reports_dir / "xgboost_report.json",
    }
    comparison_models: dict[str, Any] = {}
    for name, path in existing_reports.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing baseline report: {path}")
        baseline = json.loads(path.read_text(encoding="utf-8"))
        comparison_models[name] = {
            "artifact_path": baseline.get("artifact_path"),
            "test_metrics": baseline.get("test_metrics"),
        }
    comparison_models["reliability_guided_full_xgboost"] = {
        "artifact_path": str(model_path),
        "test_metrics": test_metrics,
    }
    comparison = {
        "scope": "Fold-10 test evaluation; reliability model tuning uses folds 1-8 and fold 9 only.",
        "models": comparison_models,
    }
    save_metrics_json(comparison, reports_dir / "reliability_guided_full_model_comparison.json")
    lines = [
        "# Full Reliability-Guided Model Comparison",
        "",
        comparison["scope"],
        "",
        "| Model | Macro F1 | Micro F1 | Macro AUROC | Macro sensitivity | Macro specificity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, payload in comparison_models.items():
        metrics = payload.get("test_metrics") or {}
        lines.append(
            f"| {name} | {metrics.get('macro_f1', float('nan')):.4f} | "
            f"{metrics.get('micro_f1', float('nan')):.4f} | "
            f"{metrics.get('macro_auroc', float('nan')):.4f} | "
            f"{metrics.get('macro_sensitivity', float('nan')):.4f} | "
            f"{metrics.get('macro_specificity', float('nan')):.4f} |"
        )
    (reports_dir / "reliability_guided_full_model_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(format_metrics_summary("Full Reliability-Guided XGBoost (Fold 10 Test)", test_metrics))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--reliability-csv", type=Path, required=True)
    parser.add_argument("--scp-statements", type=Path, default=None)
    parser.add_argument("--saved-models-dir", type=Path, default=PROJECT_ROOT / "saved_models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_full_reliability_model(
        features_csv=args.features_csv,
        reliability_csv=args.reliability_csv,
        saved_models_dir=args.saved_models_dir,
        reports_dir=args.reports_dir,
        scp_statements_path=args.scp_statements,
        seed=args.seed,
    )
