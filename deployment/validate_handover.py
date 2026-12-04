"""Read-only held-out smoke test for the deployment handover package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.predict import ECGModelBundle
from src.ecg_loader import load_ecg_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ml_features" / "ptbxl_full_features.csv",
    )
    parser.add_argument(
        "--reliability-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ml_reliability_full" / "record_reliability.csv",
    )
    args = parser.parse_args()

    features = pd.read_csv(args.features_csv)
    fold10 = features[features["strat_fold"] == 10].sort_values("ecg_id").iloc[0]
    reliability = pd.read_csv(args.reliability_csv, usecols=["ecg_id", "reliability_score"])
    score = float(reliability.loc[reliability["ecg_id"] == fold10.ecg_id, "reliability_score"].iloc[0])
    raw, fs, _lead_names = load_ecg_record(fold10["filename_hr"], dataset_dir=args.raw_dataset_dir)

    bundle = ECGModelBundle(PROJECT_ROOT)
    predictions = bundle.predict_all(fold10.to_dict(), raw, fs, reliability_score=score)
    summary = {
        "ecg_id": int(fold10["ecg_id"]),
        "record_id": str(fold10["record_id"]),
        "fold": int(fold10["strat_fold"]),
        "reliability_score": score,
        "models_loaded": sorted(predictions),
        "class_names": list(bundle.config["class_names"]),
        "probabilities_calibrated": all(
            output["probabilities_calibrated"] for output in predictions.values()
        ),
        "probability_shapes": {
            name: len(next(iter(output["probabilities"])))
            for name, output in predictions.items()
        },
        "prediction_rows": {
            name: len(output["predictions"]) for name, output in predictions.items()
        },
    }
    if summary["probabilities_calibrated"]:
        raise AssertionError("Handover must not claim unperformed probability calibration.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
