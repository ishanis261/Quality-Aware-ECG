"""Reliability-guided multi-label ECG training pipeline (activates only with real reliability scores)."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
from models.xgboost_model import XGBoostECGModel
from preprocessing.prepare_labels import (
    DEFAULT_RAW_DATASET_DIR,
    DIAGNOSTIC_CLASSES,
    extract_multilabel_targets,
)
from training.train_ml import load_feature_splits

RELIABILITY_CANDIDATE_FUNCTIONS = (
    "compute_reliability_scores",
    "calculate_reliability_scores",
    "compute_signal_reliability",
    "get_reliability_scores",
    "score_reliability",
)


def inspect_src_reliability() -> Optional[Callable[..., object]]:
    """Inspect ``src/reliability.py`` for an implemented reliability scoring function."""
    try:
        mod = importlib.import_module("src.reliability")
    except Exception:
        return None

    for fn_name in RELIABILITY_CANDIDATE_FUNCTIONS:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn
    return None


def load_real_reliability_scores(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    reliability_col: str = "reliability_score",
    reliability_csv: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real reliability scores from ``reliability_col`` or ``reliability_csv``.

    Never fabricates scores: raises an explicit error if real reliability scores are missing.
    """
    if reliability_csv is not None:
        if not reliability_csv.is_file():
            raise FileNotFoundError(
                f"Specified reliability CSV does not exist: {reliability_csv}"
            )
        rel_df = pd.read_csv(reliability_csv)
        if "ecg_id" not in rel_df.columns or reliability_col not in rel_df.columns:
            raise ValueError(
                f"Reliability CSV {reliability_csv} must contain 'ecg_id' and '{reliability_col}'."
            )
        rel_map = rel_df.set_index("ecg_id")[reliability_col].to_dict()
        splits_out = []
        for part in (train_df, val_df, test_df):
            if "ecg_id" not in part.columns:
                raise ValueError("Feature table is missing 'ecg_id' required to join reliability scores.")
            mapped = part["ecg_id"].map(rel_map)
            if mapped.isna().any():
                raise ValueError(
                    f"Missing reliability scores in {reliability_csv} for {int(mapped.isna().sum())} records."
                )
            splits_out.append(mapped.to_numpy(dtype=np.float32))
        return splits_out[0], splits_out[1], splits_out[2]

    # Otherwise check if reliability_col already exists in the feature table
    missing_in = [
        name for name, part in (("train", train_df), ("val", val_df), ("test", test_df))
        if reliability_col not in part.columns
    ]
    if missing_in:
        src_fn = inspect_src_reliability()
        if src_fn is None:
            raise RuntimeError(
                "Reliability-guided model training skipped: no real reliability scores are available.\n"
                f"  - Column '{reliability_col}' is missing in the feature table.\n"
                "  - src/reliability.py has no implemented reliability scoring function yet.\n"
                "Provide real scores via --reliability-csv / --reliability-col or implement src/reliability.py."
            )
        raise RuntimeError(
            f"Found {src_fn.__name__} in src/reliability.py, but '{reliability_col}' is missing from "
            "the feature table. Export real reliability scores before training."
        )

    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if part[reliability_col].isna().any():
            raise ValueError(
                f"Reliability column '{reliability_col}' contains NaN values in {name} split."
            )

    return (
        train_df[reliability_col].to_numpy(dtype=np.float32),
        val_df[reliability_col].to_numpy(dtype=np.float32),
        test_df[reliability_col].to_numpy(dtype=np.float32),
    )


def train_reliability_guided_model(
    features_csv: Path,
    saved_models_dir: Path,
    reports_dir: Path,
    reliability_col: str = "reliability_score",
    reliability_csv: Optional[Path] = None,
    scp_statements_path: Optional[Path] = None,
    min_reliability_weight: float = 0.1,
    threshold: float = 0.5,
    seed: int = 42,
    allow_reliability_subset: bool = False,
) -> Dict[str, object]:
    """Train a reliability-weighted multi-label XGBoost model when real reliability scores exist."""
    reliability_ids: Optional[set[int]] = None
    if allow_reliability_subset:
        if reliability_csv is None:
            raise ValueError("--allow-reliability-subset requires --reliability-csv.")
        rel_ids = pd.read_csv(reliability_csv, usecols=["ecg_id"])
        reliability_ids = set(pd.to_numeric(rel_ids["ecg_id"], errors="raise").astype(int))

    train_df, val_df, test_df, feature_cols = load_feature_splits(
        features_csv=features_csv,
        scp_statements_path=scp_statements_path,
        record_ids=reliability_ids,
    )

    rel_train, rel_val, rel_test = load_real_reliability_scores(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        reliability_col=reliability_col,
        reliability_csv=reliability_csv,
    )

    # Ensure reliability score is included as a feature and used for sample weighting
    model_features = list(feature_cols)
    if reliability_col not in model_features:
        model_features.append(reliability_col)
        train_df = train_df.copy()
        val_df = val_df.copy()
        test_df = test_df.copy()
        train_df[reliability_col] = rel_train
        val_df[reliability_col] = rel_val
        test_df[reliability_col] = rel_test

    X_train = train_df[model_features].to_numpy(dtype=np.float32)
    Y_train = extract_multilabel_targets(train_df)
    X_val = val_df[model_features].to_numpy(dtype=np.float32)
    Y_val = extract_multilabel_targets(val_df)
    X_test = test_df[model_features].to_numpy(dtype=np.float32)
    Y_test = extract_multilabel_targets(test_df)

    sample_weights = np.clip(rel_train, min_reliability_weight, 1.0)

    model = XGBoostECGModel(
        num_classes=len(DIAGNOSTIC_CLASSES),
        random_state=seed,
        feature_names=model_features,
        class_names=DIAGNOSTIC_CLASSES,
    )
    model.fit(
        X_train,
        Y_train,
        X_val=X_val,
        Y_val=Y_val,
        sample_weight=sample_weights,
    )

    artifact_path = model.save(saved_models_dir / "reliability_guided_xgboost.joblib")
    y_proba = model.predict_proba(X_test)
    y_pred = (y_proba >= threshold).astype(int)

    metrics = compute_multilabel_metrics(
        Y_test, y_pred, y_proba, class_names=DIAGNOSTIC_CLASSES
    )

    # Also report metrics on high-reliability vs lower-reliability real test subsets
    stratified: Dict[str, object] = {}
    high_mask = rel_test >= 0.7
    low_mask = rel_test < 0.7
    if np.any(high_mask):
        stratified["high_reliability (>=0.70)"] = compute_multilabel_metrics(
            Y_test[high_mask], y_pred[high_mask], y_proba[high_mask], class_names=DIAGNOSTIC_CLASSES
        )
    if np.any(low_mask):
        stratified["lower_reliability (<0.70)"] = compute_multilabel_metrics(
            Y_test[low_mask], y_pred[low_mask], y_proba[low_mask], class_names=DIAGNOSTIC_CLASSES
        )

    report = {
        "model": "reliability_guided_xgboost",
        "artifact_path": str(artifact_path),
        "reliability_column": reliability_col,
        "reliability_subset_mode": allow_reliability_subset,
        "reliability_record_count": int(len(train_df) + len(val_df) + len(test_df)),
        "test_metrics": metrics,
        "reliability_stratified": stratified,
        "top_features": model.get_feature_importance(top_k=20),
    }
    save_metrics_json(report, reports_dir / "reliability_guided_report.json")
    save_per_label_csv(metrics, reports_dir / "reliability_guided_per_label_metrics.csv")
    save_confusion_matrices_plot(
        metrics, "Reliability-Guided XGBoost", reports_dir / "reliability_guided_confusion_matrices.png"
    )
    print(format_metrics_summary("Reliability-Guided XGBoost (Fold 10 Test)", metrics))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train reliability-guided multi-label ECG model (requires real reliability scores)."
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ecg_features.csv",
        help="Path to labeled numerical ECG feature table CSV.",
    )
    parser.add_argument(
        "--reliability-csv",
        type=Path,
        default=None,
        help="Optional CSV mapping ecg_id to real reliability scores.",
    )
    parser.add_argument(
        "--reliability-col",
        type=str,
        default="reliability_score",
        help="Column name containing real reliability scores.",
    )
    parser.add_argument(
        "--scp-statements",
        type=Path,
        default=DEFAULT_RAW_DATASET_DIR / "scp_statements.csv",
    )
    parser.add_argument("--saved-models-dir", type=Path, default=PROJECT_ROOT / "saved_models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-reliability-subset",
        action="store_true",
        help="Train only on feature rows covered by --reliability-csv; never fabricates missing scores.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_reliability_guided_model(
        features_csv=args.features_csv,
        saved_models_dir=args.saved_models_dir,
        reports_dir=args.reports_dir,
        reliability_col=args.reliability_col,
        reliability_csv=args.reliability_csv,
        scp_statements_path=args.scp_statements,
        threshold=args.threshold,
        seed=args.seed,
        allow_reliability_subset=args.allow_reliability_subset,
    )


if __name__ == "__main__":
    main()
