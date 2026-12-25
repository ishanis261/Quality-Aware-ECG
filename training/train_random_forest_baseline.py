"""Train a new, independently evaluated PTB-XL Random Forest baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.predict import CLASS_NAMES
from models.random_forest import RandomForestECGModel
from models.xgboost_model import XGBoostECGModel
from preprocessing.prepare_labels import (
    DIAGNOSTIC_CLASSES,
    extract_multilabel_targets,
    prepare_multilabel_dataframe,
)
from preprocessing.split_dataset import split_by_ptbxl_folds
from training.train_ml import load_feature_splits
from training.train_ml_tuned import fit_and_select_rf, metrics_at_thresholds

EXPECTED_RECORDS = 21_388
EXPECTED_SPLIT_SIZES = {"train": 17_084, "val": 2_146, "test": 2_158}
RANDOM_SEED = 42
N_JOBS = 2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_split_contract(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: Sequence[str],
    eligible_ids: set[int],
    expected_split_sizes: dict[str, int] = EXPECTED_SPLIT_SIZES,
) -> dict[str, Any]:
    split_frames = {"train": train_df, "val": val_df, "test": test_df}
    actual_sizes = {name: len(frame) for name, frame in split_frames.items()}
    if actual_sizes != expected_split_sizes:
        raise ValueError(
            f"PTB-XL split sizes differ from the expected totals: {actual_sizes}"
        )
    if len(feature_names) != 183 or len(set(feature_names)) != 183:
        raise ValueError("The model input must contain exactly 183 unique features.")

    all_rows = pd.concat(list(split_frames.values()), ignore_index=True)
    if all_rows["ecg_id"].isna().any() or all_rows["ecg_id"].duplicated().any():
        raise ValueError("Feature splits contain missing or duplicate ECG IDs.")
    if all_rows["patient_id"].isna().any():
        raise ValueError("Feature splits contain missing patient IDs.")
    actual_ids = set(pd.to_numeric(all_rows["ecg_id"], errors="raise").astype(int))
    if actual_ids != eligible_ids:
        raise ValueError(
            "Feature CSV ECG IDs do not exactly match eligible PTB-XL records "
            f"(missing={len(eligible_ids - actual_ids)}, unexpected={len(actual_ids - eligible_ids)})."
        )
    expected_record_count = sum(expected_split_sizes.values())
    if len(actual_ids) != expected_record_count:
        raise ValueError(
            f"Expected {expected_record_count} unique ECG IDs across splits, got {len(actual_ids)}."
        )

    # Reapply the project splitter to the combined rows to enforce patient isolation.
    rechecked = split_by_ptbxl_folds(all_rows)
    for name, frame in split_frames.items():
        if set(rechecked[name]["ecg_id"]) != set(frame["ecg_id"]):
            raise ValueError(f"PTB-XL fold assignment changed while validating {name}.")

    patient_sets = {
        name: set(frame["patient_id"].unique())
        for name, frame in split_frames.items()
    }
    overlaps = {
        "train_val": len(patient_sets["train"] & patient_sets["val"]),
        "train_test": len(patient_sets["train"] & patient_sets["test"]),
        "val_test": len(patient_sets["val"] & patient_sets["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"Patient overlap detected across splits: {overlaps}.")
    return {
        "split_sizes": actual_sizes,
        "patient_counts": {
            name: int(frame["patient_id"].nunique())
            for name, frame in split_frames.items()
        },
        "patient_overlap_counts": overlaps,
    }


def _validate_saved_model(
    model: RandomForestECGModel,
    feature_names: Sequence[str],
    validation_sample: np.ndarray,
) -> None:
    if list(model.feature_names or []) != list(feature_names):
        raise ValueError("Saved Random Forest feature names/order are incorrect.")
    if list(model.class_names or []) != list(CLASS_NAMES):
        raise ValueError("Saved Random Forest class order is incorrect.")
    if model.imputer.n_features_in_ != 183 or model.imputer.statistics_.shape != (183,):
        raise ValueError("Saved Random Forest imputer does not preserve 183 features.")
    if model.imputer.strategy != "median":
        raise ValueError("Saved Random Forest does not use median imputation.")
    probabilities = model.predict_proba(validation_sample)
    if probabilities.shape != (len(validation_sample), len(CLASS_NAMES)):
        raise ValueError(f"Saved Random Forest produced an invalid probability shape: {probabilities.shape}.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Saved Random Forest produced non-finite probabilities.")


def _baseline_report(
    *,
    feature_csv: Path,
    artifact_path: Path,
    feature_names: Sequence[str],
    feature_sha256: str,
    split_info: dict[str, Any],
    tuning: list[dict[str, Any]],
    selected_params: dict[str, Any],
    selected_thresholds: np.ndarray,
    test_metrics: dict[str, Any],
    estimator_configuration: dict[str, Any],
) -> dict[str, Any]:
    try:
        report_artifact_path = artifact_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        report_artifact_path = artifact_path.resolve().as_posix()
    return {
        "model": "random_forest_multilabel",
        "baseline_type": "new_independent_baseline",
        "archived_report_reproduced": False,
        "statement": (
            "This is a newly trained baseline using the completed feature dataset; "
            "it does not claim to reproduce reports/random_forest_report.json."
        ),
        "artifact_path": report_artifact_path,
        "features_csv": feature_csv.resolve().as_posix(),
        "features_csv_sha256": feature_sha256,
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "class_names": list(CLASS_NAMES),
        "split_protocol": {
            "train_folds": list(range(1, 9)),
            "validation_fold": 9,
            "test_fold": 10,
        },
        **split_info,
        "random_seed": RANDOM_SEED,
        "estimator_configuration": estimator_configuration,
        "candidate_configurations": tuning,
        "selected_params": selected_params,
        "selected_thresholds": {
            name: float(selected_thresholds[index])
            for index, name in enumerate(CLASS_NAMES)
        },
        "test_metrics": test_metrics,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }


def _stage_path(target: Path) -> Path:
    descriptor, path = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    os.close(descriptor)
    return Path(path)


def _publish_output_pair(
    staged_artifact: Path,
    staged_report: Path,
    artifact_path: Path,
    report_path: Path,
) -> None:
    if artifact_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing model artifact: {artifact_path}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing baseline report: {report_path}")

    published: list[Path] = []
    complete = False
    try:
        os.rename(staged_artifact, artifact_path)
        published.append(artifact_path)
        os.rename(staged_report, report_path)
        published.append(report_path)
        complete = True
    finally:
        if not complete:
            for path in reversed(published):
                path.unlink(missing_ok=True)


def train_baseline(
    feature_csv: Path,
    raw_dataset_dir: Path,
    xgboost_artifact: Path,
    artifact_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    if tuple(DIAGNOSTIC_CLASSES) != CLASS_NAMES:
        raise ValueError(f"Training and inference class order differ: {DIAGNOSTIC_CLASSES}.")
    if artifact_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing model artifact: {artifact_path}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing baseline report: {report_path}")
    if not feature_csv.is_file():
        raise FileNotFoundError(f"Feature CSV not found: {feature_csv}")

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    input_sha256 = _sha256(feature_csv)

    train_df, val_df, test_df, feature_names = load_feature_splits(feature_csv)
    xgb_contract = XGBoostECGModel.load(xgboost_artifact)
    if list(xgb_contract.feature_names or []) != feature_names:
        raise ValueError("Feature CSV ordering differs from the existing XGBoost contract.")
    if list(xgb_contract.class_names or []) != list(CLASS_NAMES):
        raise ValueError("Existing XGBoost class order differs from the baseline class order.")

    raw_metadata = pd.read_csv(raw_dataset_dir / "ptbxl_database.csv", dtype={"scp_codes": str})
    eligible = prepare_multilabel_dataframe(
        raw_metadata,
        scp_statements_path=raw_dataset_dir / "scp_statements.csv",
        drop_unlabeled=True,
    )
    eligible_ids = set(pd.to_numeric(eligible["ecg_id"], errors="raise").astype(int))
    if len(eligible_ids) != EXPECTED_RECORDS:
        raise ValueError(f"Expected {EXPECTED_RECORDS} eligible PTB-XL records, got {len(eligible_ids)}.")
    split_info = _validate_split_contract(
        train_df,
        val_df,
        test_df,
        feature_names,
        eligible_ids,
    )

    x_train = train_df[feature_names].to_numpy(dtype=np.float32)
    x_val = val_df[feature_names].to_numpy(dtype=np.float32)
    x_test = test_df[feature_names].to_numpy(dtype=np.float32)
    if any(np.isinf(values).any() for values in (x_train, x_val, x_test)):
        raise ValueError("Feature data contains infinite values; refusing to train.")
    y_train = extract_multilabel_targets(train_df)
    y_val = extract_multilabel_targets(val_df)
    y_test = extract_multilabel_targets(test_df)

    best, tuning = fit_and_select_rf(
        x_train,
        y_train,
        x_val,
        y_val,
        feature_names,
        seed=RANDOM_SEED,
    )
    selected_thresholds = np.asarray(best["thresholds"], dtype=float)

    # The test fold is used only here, after all selection is complete.
    x_fit = np.concatenate([x_train, x_val])
    y_fit = np.concatenate([y_train, y_val])
    final_model = RandomForestECGModel(
        **best["params"],
        random_state=RANDOM_SEED,
        n_jobs=N_JOBS,
        feature_names=feature_names,
        class_names=CLASS_NAMES,
    )
    final_model.fit(x_fit, y_fit)
    test_probabilities = final_model.predict_proba(x_test)
    if test_probabilities.shape != (len(test_df), len(CLASS_NAMES)):
        raise ValueError(f"Fold-10 probability shape is invalid: {test_probabilities.shape}.")
    if not np.isfinite(test_probabilities).all():
        raise ValueError("Fold-10 predictions contain non-finite probabilities.")
    test_metrics = metrics_at_thresholds(y_test, test_probabilities, selected_thresholds)

    if _sha256(feature_csv) != input_sha256:
        raise RuntimeError("Feature CSV changed during training; refusing to publish outputs.")
    report = _baseline_report(
        feature_csv=feature_csv,
        artifact_path=artifact_path,
        feature_names=feature_names,
        feature_sha256=input_sha256,
        split_info=split_info,
        tuning=tuning,
        selected_params=best["params"],
        selected_thresholds=selected_thresholds,
        test_metrics=test_metrics,
        estimator_configuration={
            "random_forest": final_model.classifier.estimators_[0].get_params(deep=False),
            "multi_output_n_jobs": final_model.classifier.n_jobs,
            "imputer_strategy": final_model.imputer.strategy,
        },
    )

    staged_artifact = _stage_path(artifact_path)
    staged_report = _stage_path(report_path)
    published = False
    complete = False
    try:
        final_model.save(staged_artifact)
        staged_model = RandomForestECGModel.load(staged_artifact)
        _validate_saved_model(staged_model, feature_names, x_val[:1])
        with staged_report.open("w", encoding="utf-8", newline="\n") as report_file:
            json.dump(report, report_file, indent=2, allow_nan=False)
            report_file.write("\n")
            report_file.flush()
            os.fsync(report_file.fileno())

        _publish_output_pair(staged_artifact, staged_report, artifact_path, report_path)
        published = True
        saved_model = RandomForestECGModel.load(artifact_path)
        _validate_saved_model(saved_model, feature_names, x_val[:1])
        complete = True
    finally:
        if published and not complete:
            artifact_path.unlink(missing_ok=True)
            report_path.unlink(missing_ok=True)
        staged_artifact.unlink(missing_ok=True)
        staged_report.unlink(missing_ok=True)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "ml_features"
        / "ptbxl_full_features_rf_restore.partial.csv",
    )
    parser.add_argument(
        "--raw-dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "ptb-xl",
    )
    parser.add_argument(
        "--xgboost-artifact",
        type=Path,
        default=PROJECT_ROOT / "saved_models" / "xgboost_model.joblib",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=PROJECT_ROOT / "saved_models" / "random_forest.joblib",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "random_forest_baseline_report.json",
    )
    args = parser.parse_args()

    report = train_baseline(
        feature_csv=args.features_csv,
        raw_dataset_dir=args.raw_dataset_dir,
        xgboost_artifact=args.xgboost_artifact,
        artifact_path=args.artifact,
        report_path=args.report,
    )
    print(
        json.dumps(
            {
                "artifact_path": str(args.artifact),
                "report_path": str(args.report),
                "split_sizes": report["split_sizes"],
                "selected_params": report["selected_params"],
                "selected_thresholds": report["selected_thresholds"],
                "test_macro_f1": report["test_metrics"]["macro_f1"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
