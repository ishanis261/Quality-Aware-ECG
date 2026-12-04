"""Train multi-label Random Forest and XGBoost on extracted numerical ECG features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    compute_multilabel_metrics,
    format_metrics_summary,
    save_confusion_matrices_plot,
    save_metrics_json,
    save_per_label_csv,
)
from models.random_forest import RandomForestECGModel
from models.xgboost_model import XGBoostECGModel
from preprocessing.prepare_labels import (
    DEFAULT_RAW_DATASET_DIR,
    DIAGNOSTIC_CLASSES,
    extract_multilabel_targets,
    prepare_multilabel_dataframe,
)
from preprocessing.split_dataset import split_by_ptbxl_folds

NON_FEATURE_COLS = {
    "record_id",
    "ecg_id",
    "ptbxl_ecg_id",
    "patient_id",
    "strat_fold",
    "scp_codes",
    "scp_codes_original",
    "diagnostic_superclasses",
    "diagnostic_codes_json",
    "diagnostic_labels_json",
    "num_diagnostic_labels",
    "diagnostic_label_count",
    "filename_hr",
    "filename_lr",
    "record_path",
    "lead_count",
    "sampling_frequency_hz",
    "duration_seconds",
    "processed_path",
    "signal_index",
    "sample_index",
    "fs",
    *DIAGNOSTIC_CLASSES,
}


def load_feature_splits(
    features_csv: Path,
    scp_statements_path: Optional[Path] = None,
    record_ids: Optional[set[int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Load labeled numerical ECG feature table and split using PTB-XL folds 1-8/9/10."""
    if not features_csv.is_file():
        raise FileNotFoundError(
            f"Missing extracted numerical ECG feature table: {features_csv}. "
            "Run feature extraction first or provide --features-csv."
        )

    df = pd.read_csv(features_csv)

    if record_ids is not None:
        if "ecg_id" not in df.columns:
            raise ValueError("Feature table is missing 'ecg_id'; cannot filter requested records.")
        df = df[df["ecg_id"].isin(record_ids)].copy()
        if df.empty:
            raise ValueError("Filtering the feature table by requested record IDs produced no rows.")

    # Attach multi-label columns if only scp_codes was provided
    missing_targets = [cls for cls in DIAGNOSTIC_CLASSES if cls not in df.columns]
    if missing_targets:
        scp_path = scp_statements_path or (DEFAULT_RAW_DATASET_DIR / "scp_statements.csv")
        if "scp_codes" in df.columns and scp_path.is_file():
            df = prepare_multilabel_dataframe(df, scp_statements_path=scp_path)
        else:
            raise ValueError(
                f"Feature table {features_csv} is missing multi-label target column(s): {missing_targets}."
            )

    feature_cols = [
        col for col in df.columns
        if col not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not feature_cols:
        raise ValueError(
            f"No numerical ECG feature columns found in {features_csv} "
            f"(excluding metadata/target columns)."
        )

    splits = split_by_ptbxl_folds(df)
    return splits["train"], splits["val"], splits["test"], feature_cols


def train_and_evaluate_ml(
    features_csv: Path,
    saved_models_dir: Path,
    reports_dir: Path,
    scp_statements_path: Optional[Path] = None,
    models_to_train: Tuple[str, ...] = ("random_forest", "xgboost"),
    threshold: float = 0.5,
    seed: int = 42,
) -> Dict[str, Dict[str, object]]:
    """Train multi-label Random Forest and XGBoost models and save artifacts & reports."""
    train_df, val_df, test_df, feature_cols = load_feature_splits(
        features_csv=features_csv,
        scp_statements_path=scp_statements_path,
    )

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    Y_train = extract_multilabel_targets(train_df)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    Y_val = extract_multilabel_targets(val_df)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    Y_test = extract_multilabel_targets(test_df)

    print(
        f"Loaded {len(feature_cols)} numerical features | "
        f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    results: Dict[str, Dict[str, object]] = {}

    if "random_forest" in models_to_train:
        rf_model = RandomForestECGModel(
            random_state=seed,
            feature_names=feature_cols,
            class_names=DIAGNOSTIC_CLASSES,
        )
        rf_model.fit(X_train, Y_train)
        rf_path = rf_model.save(saved_models_dir / "random_forest.joblib")

        rf_proba = rf_model.predict_proba(X_test)
        rf_pred = (rf_proba >= threshold).astype(int)
        rf_metrics = compute_multilabel_metrics(
            Y_test, rf_pred, rf_proba, class_names=DIAGNOSTIC_CLASSES
        )
        rf_report = {
            "model": "random_forest_multilabel",
            "artifact_path": str(rf_path),
            "feature_count": len(feature_cols),
            "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "test_metrics": rf_metrics,
            "top_features": rf_model.get_feature_importance(top_k=20),
        }
        save_metrics_json(rf_report, reports_dir / "random_forest_report.json")
        save_per_label_csv(rf_metrics, reports_dir / "random_forest_per_label_metrics.csv")
        save_confusion_matrices_plot(
            rf_metrics, "Random Forest", reports_dir / "random_forest_confusion_matrices.png"
        )
        print(format_metrics_summary("Random Forest (Fold 10 Test)", rf_metrics))
        results["random_forest"] = rf_report

    if "xgboost" in models_to_train:
        xgb_model = XGBoostECGModel(
            num_classes=len(DIAGNOSTIC_CLASSES),
            random_state=seed,
            feature_names=feature_cols,
            class_names=DIAGNOSTIC_CLASSES,
        )
        xgb_model.fit(X_train, Y_train, X_val=X_val, Y_val=Y_val)
        xgb_path = xgb_model.save(saved_models_dir / "xgboost_model.joblib")

        xgb_proba = xgb_model.predict_proba(X_test)
        xgb_pred = (xgb_proba >= threshold).astype(int)
        xgb_metrics = compute_multilabel_metrics(
            Y_test, xgb_pred, xgb_proba, class_names=DIAGNOSTIC_CLASSES
        )
        xgb_report = {
            "model": "xgboost_multilabel",
            "artifact_path": str(xgb_path),
            "feature_count": len(feature_cols),
            "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "test_metrics": xgb_metrics,
            "top_features": xgb_model.get_feature_importance(top_k=20),
        }
        save_metrics_json(xgb_report, reports_dir / "xgboost_report.json")
        save_per_label_csv(xgb_metrics, reports_dir / "xgboost_per_label_metrics.csv")
        save_confusion_matrices_plot(
            xgb_metrics, "XGBoost", reports_dir / "xgboost_confusion_matrices.png"
        )
        print(format_metrics_summary("XGBoost (Fold 10 Test)", xgb_metrics))
        results["xgboost"] = xgb_report

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train multi-label Random Forest and XGBoost models on extracted ECG features."
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ecg_features.csv",
        help="Path to labeled numerical ECG feature table CSV.",
    )
    parser.add_argument(
        "--scp-statements",
        type=Path,
        default=DEFAULT_RAW_DATASET_DIR / "scp_statements.csv",
        help="Optional path to scp_statements.csv if labels are not yet expanded.",
    )
    parser.add_argument("--saved-models-dir", type=Path, default=PROJECT_ROOT / "saved_models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["random_forest", "xgboost"],
        default=["random_forest", "xgboost"],
        help="Which tabular ML models to train.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_and_evaluate_ml(
        features_csv=args.features_csv,
        saved_models_dir=args.saved_models_dir,
        reports_dir=args.reports_dir,
        scp_statements_path=args.scp_statements,
        models_to_train=tuple(args.models),
        threshold=args.threshold,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
