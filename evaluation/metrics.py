"""Multi-label ECG evaluation metrics, confusion matrices, and reporting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_div(num: float, den: float) -> Optional[float]:
    return float(num / den) if den > 0 else None


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Sequence[str] = ("NORM", "MI", "STTC", "HYP", "CD"),
) -> Dict[str, Any]:
    """Compute multi-label classification metrics, per-label stats, and 2x2 confusion matrices.

    Computes macro-F1, per-label F1, AUROC (macro & per-label), sensitivity, specificity,
    precision, subset accuracy, Hamming loss, and per-label 2x2 confusion matrices.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if y_t.ndim != 2 or y_p.ndim != 2 or y_t.shape != y_p.shape:
        raise ValueError(f"Expected matching 2D arrays (N, C), got {y_t.shape} and {y_p.shape}.")

    n_classes = y_t.shape[1]
    if len(class_names) != n_classes:
        raise ValueError(f"class_names length ({len(class_names)}) != y_true columns ({n_classes}).")

    y_prob_arr: Optional[np.ndarray] = None
    if y_proba is not None:
        y_prob_arr = np.asarray(y_proba, dtype=float)
        if y_prob_arr.shape != y_t.shape:
            raise ValueError(f"Expected y_proba shape {y_t.shape}, got {y_prob_arr.shape}.")

    per_label: Dict[str, Dict[str, Any]] = {}
    confusion_matrices: Dict[str, List[List[int]]] = {}
    sensitivities: List[float] = []
    specificities: List[float] = []
    aurocs: List[float] = []

    for idx, label_name in enumerate(class_names):
        yt_col = y_t[:, idx]
        yp_col = y_p[:, idx]
        cm = confusion_matrix(yt_col, yp_col, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        sensitivity = _safe_div(tp, tp + fn)
        specificity = _safe_div(tn, tn + fp)
        precision = float(precision_score(yt_col, yp_col, zero_division=0))
        f1_val = float(f1_score(yt_col, yp_col, zero_division=0))

        if sensitivity is not None:
            sensitivities.append(sensitivity)
        if specificity is not None:
            specificities.append(specificity)

        auroc_val: Optional[float] = None
        if y_prob_arr is not None and len(np.unique(yt_col)) == 2:
            try:
                auroc_val = float(roc_auc_score(yt_col, y_prob_arr[:, idx]))
                aurocs.append(auroc_val)
            except ValueError:
                auroc_val = None

        cm_list = cm.tolist()
        confusion_matrices[label_name] = cm_list
        per_label[label_name] = {
            "f1": f1_val,
            "precision": precision,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "auroc": auroc_val,
            "positive_support": int(np.sum(yt_col == 1)),
            "negative_support": int(np.sum(yt_col == 0)),
            "confusion_matrix": {
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "matrix": cm_list,
            },
        }

    metrics: Dict[str, Any] = {
        "num_samples": int(len(y_t)),
        "class_names": list(class_names),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_t, y_p, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_t, y_p, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_t, y_p, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
        "samples_f1": float(f1_score(y_t, y_p, average="samples", zero_division=0)),
        "macro_auroc": float(np.mean(aurocs)) if aurocs else None,
        "macro_sensitivity": float(np.mean(sensitivities)) if sensitivities else None,
        "macro_specificity": float(np.mean(specificities)) if specificities else None,
        "exact_match_accuracy": float(accuracy_score(y_t, y_p)),
        "hamming_loss": float(hamming_loss(y_t, y_p)),
        "per_label": per_label,
        "confusion_matrices": confusion_matrices,
    }
    return metrics


def format_metrics_summary(model_name: str, metrics: Dict[str, Any]) -> str:
    """Format concise multi-label evaluation metrics for console output."""
    auc_str = f"{metrics['macro_auroc']:.4f}" if metrics.get("macro_auroc") is not None else "N/A"
    sens_str = f"{metrics['macro_sensitivity']:.4f}" if metrics.get("macro_sensitivity") is not None else "N/A"
    spec_str = f"{metrics['macro_specificity']:.4f}" if metrics.get("macro_specificity") is not None else "N/A"
    lines = [
        f"Model: {model_name} (n={metrics['num_samples']})",
        f"  Macro F1          : {metrics['macro_f1']:.4f}",
        f"  Macro AUROC       : {auc_str}",
        f"  Macro Sensitivity : {sens_str}",
        f"  Macro Specificity : {spec_str}",
        f"  Exact Match Acc.  : {metrics['exact_match_accuracy']:.4f}",
        "  Per-label breakdown:",
    ]
    for cls, stats in metrics["per_label"].items():
        c_auc = f"{stats['auroc']:.4f}" if stats.get("auroc") is not None else "N/A"
        c_sens = f"{stats['sensitivity']:.4f}" if stats.get("sensitivity") is not None else "N/A"
        c_spec = f"{stats['specificity']:.4f}" if stats.get("specificity") is not None else "N/A"
        lines.append(
            f"    {cls:5s} | F1={stats['f1']:.4f} | AUROC={c_auc} | "
            f"Sens={c_sens} | Spec={c_spec} | Pos={stats['positive_support']}"
        )
    return "\n".join(lines)


def save_metrics_json(payload: Dict[str, Any], path: Path | str) -> Path:
    """Write metrics dictionary as formatted JSON."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def save_per_label_csv(metrics: Dict[str, Any], path: Path | str) -> Path:
    """Export per-label F1, AUROC, sensitivity, specificity, and confusion counts to CSV."""
    rows: List[Dict[str, Any]] = []
    for label_name, stats in metrics["per_label"].items():
        cm = stats["confusion_matrix"]
        rows.append(
            {
                "label": label_name,
                "f1": stats["f1"],
                "precision": stats["precision"],
                "sensitivity": stats["sensitivity"],
                "specificity": stats["specificity"],
                "auroc": stats["auroc"],
                "positive_support": stats["positive_support"],
                "negative_support": stats["negative_support"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
            }
        )
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest, index=False)
    return dest


def save_confusion_matrices_plot(
    metrics: Dict[str, Any],
    model_name: str,
    path: Path | str,
) -> Path:
    """Plot and save per-label 2x2 confusion matrices in a single figure."""
    class_names = metrics["class_names"]
    n_labels = len(class_names)
    fig, axes = plt.subplots(1, n_labels, figsize=(3.6 * n_labels, 3.4), constrained_layout=True)
    if n_labels == 1:
        axes = [axes]

    for ax, label_name in zip(axes, class_names):
        cm = np.asarray(metrics["confusion_matrices"][label_name], dtype=int)
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(label_name, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10,
                    fontweight="bold",
                )

    fig.suptitle(f"{model_name} — Per-Label Confusion Matrices", fontsize=12, fontweight="bold")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest
