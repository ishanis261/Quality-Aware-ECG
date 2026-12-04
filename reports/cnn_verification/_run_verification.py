"""Read-only verification of the completed PTB-XL CNN run.

This script writes only to its own directory and never trains or changes model
artifacts. It uses the official PTB-XL CSV metadata and raw records.
"""
from __future__ import annotations

import ast
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy import signal as sp_signal

PROJECT = Path(__file__).resolve().parents[2]
RAW = Path(r"D:\miniproject\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
OUT = PROJECT / "reports" / "cnn_verification"
sys.path.insert(0, str(PROJECT))
from models.cnn_model import load_cnn_checkpoint
from preprocessing.prepare_labels import DIAGNOSTIC_CLASSES


def parse_codes(value: object) -> dict[str, float]:
    return {str(k): float(v) for k, v in ast.literal_eval(str(value)).items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    classes = list(DIAGNOSTIC_CLASSES)
    db = pd.read_csv(RAW / "ptbxl_database.csv")
    scp = pd.read_csv(RAW / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]
    mapping = {
        str(code): str(row["diagnostic_class"]).strip()
        for code, row in diag.iterrows()
        if pd.notna(row["diagnostic_class"]) and str(row["diagnostic_class"]).strip() in classes
    }

    def labels(value: object) -> list[str]:
        codes = parse_codes(value)
        return [c for c in classes if any(str(k) in mapping and mapping[str(k)] == c and float(v) >= 0 for k, v in codes.items())]

    db["diagnostic_superclasses_verified"] = db["scp_codes"].map(labels)
    excluded = db[db["diagnostic_superclasses_verified"].map(len) == 0].copy()
    excluded["scp_codes"] = excluded["scp_codes"].astype(str)
    excluded["exclusion_reason"] = "No SCP code maps to one of NORM, MI, STTC, HYP, CD in official scp_statements.csv"
    excluded[["ecg_id", "patient_id", "strat_fold", "filename_hr", "filename_lr", "scp_codes", "exclusion_reason"]].to_csv(OUT / "excluded_records.csv", index=False)

    fold_all = db["strat_fold"].value_counts().sort_index().to_dict()
    kept = db[db["diagnostic_superclasses_verified"].map(len) > 0].copy()
    fold_kept = kept["strat_fold"].value_counts().sort_index().to_dict()
    splits = {"train": kept[kept.strat_fold.isin(range(1, 9))], "val": kept[kept.strat_fold == 9], "test": kept[kept.strat_fold == 10]}
    patient_sets = {name: set(part.patient_id.dropna()) for name, part in splits.items()}
    overlaps = {"train_val": len(patient_sets["train"] & patient_sets["val"]), "train_test": len(patient_sets["train"] & patient_sets["test"]), "val_test": len(patient_sets["val"] & patient_sets["test"])}

    ckpt_path = PROJECT / "saved_models" / "cnn_model.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, info = load_cnn_checkpoint(ckpt_path)
    report = json.loads((PROJECT / "reports" / "cnn_training_report.json").read_text(encoding="utf-8"))
    checkpoint_match = {
        "class_names_match": info["class_names"] == classes == report["test_metrics"]["class_names"],
        "sampling_rate_match": float(info["sampling_rate"]) == float(report["sampling_rate_hz"]) == 500.0,
        "num_samples_match": int(info["num_samples"]) == int(report["signal_shape"][1]) == 5000,
        "split_sizes_match": report["split_sizes"] == {k: len(v) for k, v in splits.items()},
        "best_epoch_metadata_matches_report": checkpoint.get("metadata", {}).get("epoch") == 8 and np.isclose(checkpoint.get("metadata", {}).get("best_val_macro_f1"), report["best_val_macro_f1"]),
        "architecture": checkpoint.get("model_config"),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
    }

    # Validation-only inference and threshold sweep for HYP. Raw records are loaded
    # one at a time, filtered identically to the training fallback, then batched.
    val = splits["val"].reset_index(drop=True)
    y_val = np.asarray([[int(c in row.diagnostic_superclasses_verified) for c in classes] for _, row in val.iterrows()], dtype=int)
    probs = []
    sos = sp_signal.butter(4, [0.5, 40.0], btype="bandpass", fs=500.0, output="sos")
    with torch.no_grad():
        for start in range(0, len(val), 32):
            batch = []
            for _, row in val.iloc[start:start + 32].iterrows():
                record = RAW / str(row.filename_hr)
                raw, fields = wfdb.rdsamp(str(record))
                fs = float(fields["fs"])
                assert fs == 500.0 and raw.shape == (5000, 12)
                filtered = sp_signal.sosfiltfilt(sos, raw, axis=0).astype(np.float32).T
                mean = filtered.mean(axis=-1, keepdims=True)
                std = filtered.std(axis=-1, keepdims=True) + 1e-6
                batch.append((filtered - mean) / std)
            probs.append(torch.sigmoid(model(torch.from_numpy(np.stack(batch)))).numpy())
    val_probs = np.concatenate(probs, axis=0)
    thresholds = np.arange(0.10, 0.91, 0.01)
    hyp_scores = []
    for threshold in thresholds:
        pred = (val_probs[:, 3] >= threshold).astype(int)
        tp = int(((pred == 1) & (y_val[:, 3] == 1)).sum())
        fp = int(((pred == 1) & (y_val[:, 3] == 0)).sum())
        fn = int(((pred == 0) & (y_val[:, 3] == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        hyp_scores.append({"threshold": round(float(threshold), 2), "f1": f1, "precision": precision, "sensitivity": recall, "tp": tp, "fp": fp, "fn": fn})
    best_hyp = max(hyp_scores, key=lambda x: x["f1"])
    with (OUT / "validation_hyp_threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(hyp_scores[0])); writer.writeheader(); writer.writerows(hyp_scores)

    history = report["history"]
    summary = {
        "scope": "Read-only verification; no retraining; no test-data tuning",
        "dataset": {"path": str(RAW), "metadata_records": len(db), "records_with_at_least_one_target": len(kept), "excluded_records": len(excluded), "excluded_reason_counts": {"non_diagnostic_or_unmapped_scp_codes": len(excluded)}, "excluded_by_fold": {str(k): int(v) for k, v in excluded.strat_fold.value_counts().sort_index().items()}, "excluded_code_frequency": Counter(k for value in excluded.scp_codes for k in parse_codes(value)).most_common()},
        "official_folds": {"train_folds": list(range(1, 9)), "validation_fold": 9, "test_fold": 10, "all_metadata_counts_by_fold": {str(k): int(v) for k, v in fold_all.items()}, "included_counts_by_fold": {str(k): int(v) for k, v in fold_kept.items()}, "split_sizes": {k: len(v) for k, v in splits.items()}, "patient_counts": {k: int(v.patient_id.nunique()) for k, v in splits.items()}, "patient_overlap_counts": overlaps, "metadata_patient_fold_conflicts": int(db.groupby("patient_id").strat_fold.nunique().gt(1).sum())},
        "checkpoint_verification": checkpoint_match,
        "report_csv_consistency": {"report_test_macro_f1": report["test_metrics"]["macro_f1"], "report_test_macro_auroc": report["test_metrics"]["macro_auroc"], "csv_labels": list(pd.read_csv(PROJECT / "reports" / "1d_cnn_per_label_metrics.csv")["label"])},
        "validation_only_hyp_threshold_audit": {"records": len(val), "default_threshold": 0.5, "default_f1": next(x["f1"] for x in hyp_scores if x["threshold"] == 0.5), "best_grid_threshold": best_hyp, "warning": "Candidate threshold is validation-derived and must be fixed before any final test evaluation."},
        "overfitting_evidence": {"train_loss_first": history[0]["train_loss"], "train_loss_last": history[-1]["train_loss"], "best_val_macro_f1": max(x["val_macro_f1"] for x in history), "best_val_macro_f1_epoch": max(history, key=lambda x: x["val_macro_f1"])["epoch"], "val_loss_at_best_f1": max(history, key=lambda x: x["val_macro_f1"])["val_loss"], "interpretation": "Training loss decreases throughout 10 epochs while validation macro-F1 peaks at epoch 8; this is compatible with mild overfitting, but train-vs-validation metric gaps cannot be quantified because train F1/AUROC were not saved."},
    }
    (OUT / "cnn_verification_summary.json").write_text(json.dumps(summary, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value)), encoding="utf-8")
    (OUT / "cnn_evaluation_report.md").write_text("# CNN verification report\n\nSee `cnn_verification_summary.json` for machine-readable evidence. The 411 excluded records have no official diagnostic superclass among the five targets; their exact IDs and codes are in `excluded_records.csv`. Validation-only HYP threshold candidates are in `validation_hyp_threshold_sweep.csv`.\n", encoding="utf-8")
    print(json.dumps({"metadata": len(db), "kept": len(kept), "excluded": len(excluded), "overlaps": overlaps, "best_validation_hyp": best_hyp}, indent=2))


if __name__ == "__main__":
    main()
