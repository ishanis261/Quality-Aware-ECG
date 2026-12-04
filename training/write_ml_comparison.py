"""Write the CNN/RF/XGBoost comparison from existing reports only."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def fmt(value: object) -> str:
    return f"{float(value):.4f}" if isinstance(value, (int, float)) else "n/a"


def metrics_with_legacy_fields(payload: dict) -> dict:
    metrics = dict(payload.get("test_metrics") or {})
    per_label = metrics.get("per_label") or {}
    if "macro_precision" not in metrics and per_label:
        metrics["macro_precision"] = sum(float(v["precision"]) for v in per_label.values()) / len(per_label)
    if "macro_recall" not in metrics and per_label:
        metrics["macro_recall"] = sum(float(v["sensitivity"]) for v in per_label.values()) / len(per_label)
    return metrics


def main() -> None:
    cnn = json.loads((REPORTS / "cnn_training_report.json").read_text(encoding="utf-8"))
    rf = json.loads((REPORTS / "random_forest_report.json").read_text(encoding="utf-8"))
    xgb = json.loads((REPORTS / "xgboost_report.json").read_text(encoding="utf-8"))
    models = {"1d_cnn": cnn, "random_forest": rf, "xgboost": xgb}
    comparison = {"scope": "Final fold-10 evaluation; RF/XGBoost tuning used train folds 1-8 and validation fold 9 only.", "models": {name: {"test_metrics": metrics_with_legacy_fields(payload), "artifact_path": payload.get("artifact_path")} for name, payload in models.items()}}
    (REPORTS / "ml_model_comparison_report.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    headers = ["macro_f1", "micro_f1", "macro_precision", "macro_recall", "macro_auroc", "macro_sensitivity", "macro_specificity"]
    lines = ["# CNN, Random Forest, and XGBoost comparison", "", "Test metrics are evaluated on untouched PTB-XL fold 10. RF/XGBoost hyperparameters and class thresholds were selected using folds 1–8 plus fold 9 only.", "", "| Model | Macro F1 | Micro F1 | Macro precision | Macro recall | Macro AUROC | Macro sensitivity | Macro specificity |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, payload in comparison["models"].items():
        metrics = payload.get("test_metrics") or {}
        lines.append("| " + name + " | " + " | ".join(fmt(metrics.get(key)) for key in headers) + " |")
    lines.extend(["", "These are dataset evaluation metrics, not clinical accuracy claims."])
    (REPORTS / "ml_model_comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
