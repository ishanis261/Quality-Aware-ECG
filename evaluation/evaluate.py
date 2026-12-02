"""Evaluate trained multi-label ECG models (1D CNN, Random Forest, XGBoost, Reliability-guided)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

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
from models.cnn_model import load_cnn_checkpoint
from models.random_forest import RandomForestECGModel
from models.xgboost_model import XGBoostECGModel
from preprocessing.prepare_labels import DIAGNOSTIC_CLASSES, extract_multilabel_targets
from preprocessing.split_dataset import split_by_ptbxl_folds
from training.train_cnn import ECGWaveformDataset, load_preprocessed_waveforms_for_splits
from training.train_ml import load_feature_splits


def _build_markdown_summary(results: Dict[str, Dict[str, Any]]) -> str:
    """Create a Markdown comparison table across all evaluated models."""
    lines: List[str] = [
        "# Multi-Label ECG Evaluation Summary",
        "",
        "| Model | Macro F1 | Macro AUROC | Macro Sensitivity | Macro Specificity | Exact Match Acc. |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, payload in results.items():
        m = payload["test_metrics"]
        auc_s = f"{m['macro_auroc']:.4f}" if m.get("macro_auroc") is not None else "N/A"
        sens_s = f"{m['macro_sensitivity']:.4f}" if m.get("macro_sensitivity") is not None else "N/A"
        spec_s = f"{m['macro_specificity']:.4f}" if m.get("macro_specificity") is not None else "N/A"
        lines.append(
            f"| {name} | {m['macro_f1']:.4f} | {auc_s} | {sens_s} | {spec_s} | {m['exact_match_accuracy']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _record_and_save_model_eval(
    model_key: str,
    display_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    reports_dir: Path,
) -> Dict[str, Any]:
    metrics = compute_multilabel_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        class_names=DIAGNOSTIC_CLASSES,
    )
    save_metrics_json(metrics, reports_dir / f"{model_key}_eval_metrics.json")
    save_per_label_csv(metrics, reports_dir / f"{model_key}_per_label_metrics.csv")
    save_confusion_matrices_plot(
        metrics,
        model_name=display_name,
        path=reports_dir / f"{model_key}_confusion_matrices.png",
    )
    print(format_metrics_summary(display_name, metrics))
    return {"test_metrics": metrics}


def evaluate_all_models(
    saved_models_dir: Path,
    reports_dir: Path,
    features_csv: Optional[Path],
    metadata_csv: Optional[Path],
    processed_dir: Path,
    raw_dataset_dir: Optional[Path] = None,
    threshold: float = 0.5,
    batch_size: int = 32,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate any trained models present in ``saved_models_dir`` on fold-10 test data."""
    results: Dict[str, Dict[str, Any]] = {}

    # 1. Evaluate Random Forest and XGBoost if feature table and saved artifacts exist
    rf_path = saved_models_dir / "random_forest.joblib"
    xgb_path = saved_models_dir / "xgboost_model.joblib"
    if (rf_path.exists() or xgb_path.exists()) and features_csv is not None:
        if not features_csv.is_file():
            raise FileNotFoundError(
                f"Missing extracted feature table required for ML evaluation: {features_csv}"
            )
        _, _, test_df, feature_cols = load_feature_splits(features_csv)
        X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
        Y_test = extract_multilabel_targets(test_df)

        if rf_path.exists():
            rf_model = RandomForestECGModel.load(rf_path)
            rf_proba = rf_model.predict_proba(X_test)
            rf_pred = (rf_proba >= threshold).astype(int)
            results["random_forest"] = _record_and_save_model_eval(
                "random_forest", "Random Forest", Y_test, rf_pred, rf_proba, reports_dir
            )

        if xgb_path.exists():
            xgb_model = XGBoostECGModel.load(xgb_path)
            xgb_proba = xgb_model.predict_proba(X_test)
            xgb_pred = (xgb_proba >= threshold).astype(int)
            results["xgboost"] = _record_and_save_model_eval(
                "xgboost", "XGBoost", Y_test, xgb_pred, xgb_proba, reports_dir
            )

        rel_path = saved_models_dir / "reliability_guided_xgboost.joblib"
        if rel_path.exists():
            rel_model = XGBoostECGModel.load(rel_path)
            rel_features = rel_model.feature_names or feature_cols
            missing_rel_cols = [col for col in rel_features if col not in test_df.columns]
            if missing_rel_cols:
                raise ValueError(
                    f"Reliability-guided model requires missing feature column(s): {missing_rel_cols}"
                )
            X_test_rel = test_df[rel_features].to_numpy(dtype=np.float32)
            rel_proba = rel_model.predict_proba(X_test_rel)
            rel_pred = (rel_proba >= threshold).astype(int)
            results["reliability_guided_xgboost"] = _record_and_save_model_eval(
                "reliability_guided_xgboost",
                "Reliability-Guided XGBoost",
                Y_test,
                rel_pred,
                rel_proba,
                reports_dir,
            )

    # 2. Evaluate 1D CNN if checkpoint and waveform inputs exist
    cnn_path = saved_models_dir / "cnn_model.pt"
    if cnn_path.exists():
        if metadata_csv is None or not metadata_csv.is_file():
            raise FileNotFoundError(
                f"Missing multi-label metadata CSV required for CNN evaluation: {metadata_csv}"
            )
        meta_df = pd.read_csv(metadata_csv)
        test_df = split_by_ptbxl_folds(meta_df)["test"]
        signals_test, _ = load_preprocessed_waveforms_for_splits(
            split_df=test_df,
            processed_dir=processed_dir,
            raw_dataset_dir=raw_dataset_dir,
        )
        Y_test_cnn = extract_multilabel_targets(test_df)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cnn_model, _ = load_cnn_checkpoint(cnn_path, device=device)
        test_ds = ECGWaveformDataset(signals_test, Y_test_cnn)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for x_batch, _ in test_loader:
                logits = cnn_model(x_batch.to(device))
                probs_list.append(torch.sigmoid(logits).cpu().numpy())

        cnn_proba = np.concatenate(probs_list, axis=0)
        cnn_pred = (cnn_proba >= threshold).astype(int)
        results["1d_cnn"] = _record_and_save_model_eval(
            "1d_cnn", "1D CNN", Y_test_cnn, cnn_pred, cnn_proba, reports_dir
        )

    if not results:
        raise FileNotFoundError(
            f"No trained model artifacts found in {saved_models_dir}. "
            "Train at least one model before running evaluation/evaluate.py."
        )

    save_metrics_json(results, reports_dir / "evaluation_summary.json")
    (reports_dir / "evaluation_summary.md").write_text(_build_markdown_summary(results), encoding="utf-8")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained multi-label ECG models on PTB-XL fold 10.")
    parser.add_argument("--saved-models-dir", type=Path, default=PROJECT_ROOT / "saved_models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ecg_features.csv",
        help="Path to labeled numerical ECG feature table CSV.",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ptbxl_multilabel.csv",
        help="Path to multi-label PTB-XL metadata CSV.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing preprocessed waveform files (.npz or .npy).",
    )
    parser.add_argument(
        "--raw-dataset-dir",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "raw"
        / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1",
        help="Optional PTB-XL raw WFDB directory if preprocessing on the fly.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_all_models(
        saved_models_dir=args.saved_models_dir,
        reports_dir=args.reports_dir,
        features_csv=args.features_csv,
        metadata_csv=args.metadata_csv,
        processed_dir=args.processed_dir,
        raw_dataset_dir=args.raw_dataset_dir,
        threshold=args.threshold,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
