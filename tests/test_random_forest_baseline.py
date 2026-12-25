"""Focused tests for baseline split validation and output safety."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from training.train_random_forest_baseline import (
    _baseline_report,
    _publish_output_pair,
    _validate_split_contract,
)


class RandomForestBaselineSafetyTests(unittest.TestCase):
    def _split_frames(self, share_patient: bool = False) -> tuple[pd.DataFrame, ...]:
        return (
            pd.DataFrame({"ecg_id": [1], "patient_id": [10], "strat_fold": [1]}),
            pd.DataFrame(
                {
                    "ecg_id": [2],
                    "patient_id": [10 if share_patient else 20],
                    "strat_fold": [9],
                }
            ),
            pd.DataFrame({"ecg_id": [3], "patient_id": [30], "strat_fold": [10]}),
        )

    def test_split_validation_checks_patient_isolation_and_id_coverage(self) -> None:
        train, val, test = self._split_frames()
        info = _validate_split_contract(
            train,
            val,
            test,
            [f"feature_{index}" for index in range(183)],
            {1, 2, 3},
            {"train": 1, "val": 1, "test": 1},
        )

        self.assertEqual(info["split_sizes"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(info["patient_overlap_counts"], {
            "train_val": 0,
            "train_test": 0,
            "val_test": 0,
        })

    def test_split_validation_rejects_patient_overlap(self) -> None:
        train, val, test = self._split_frames(share_patient=True)
        with self.assertRaisesRegex(ValueError, "Patient leakage detected"):
            _validate_split_contract(
                train,
                val,
                test,
                [f"feature_{index}" for index in range(183)],
                {1, 2, 3},
                {"train": 1, "val": 1, "test": 1},
            )

    def test_split_validation_rejects_incomplete_eligible_ids(self) -> None:
        train, val, test = self._split_frames()
        with self.assertRaisesRegex(ValueError, "do not exactly match eligible"):
            _validate_split_contract(
                train,
                val,
                test,
                [f"feature_{index}" for index in range(183)],
                {1, 2, 3, 4},
                {"train": 1, "val": 1, "test": 1},
            )

    def test_output_publication_never_overwrites_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged_artifact = root / "staged-model"
            staged_report = root / "staged-report"
            artifact = root / "model.joblib"
            report = root / "baseline.json"
            staged_artifact.write_bytes(b"new model")
            staged_report.write_text("new report", encoding="utf-8")
            report.write_text("preserve existing report", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                _publish_output_pair(staged_artifact, staged_report, artifact, report)

            self.assertFalse(artifact.exists())
            self.assertEqual(report.read_text(encoding="utf-8"), "preserve existing report")

    def test_output_publication_rolls_back_if_second_rename_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged_artifact = root / "staged-model"
            staged_report = root / "staged-report"
            artifact = root / "model.joblib"
            report = root / "baseline.json"
            staged_artifact.write_bytes(b"new model")
            staged_report.write_text("new report", encoding="utf-8")
            real_rename = __import__("os").rename

            def fail_report_rename(source: Path, destination: Path) -> None:
                if Path(destination) == report:
                    raise OSError("simulated report publication failure")
                real_rename(source, destination)

            with patch("training.train_random_forest_baseline.os.rename", side_effect=fail_report_rename):
                with self.assertRaisesRegex(OSError, "simulated"):
                    _publish_output_pair(staged_artifact, staged_report, artifact, report)

            self.assertFalse(artifact.exists())
            self.assertFalse(report.exists())

    def test_report_marks_new_baseline_and_records_contract(self) -> None:
        feature_names = [f"feature_{index}" for index in range(183)]
        thresholds = np.asarray([0.4, 0.5, 0.6, 0.7, 0.8])
        report = _baseline_report(
            feature_csv=Path("features.csv"),
            artifact_path=Path("saved_models") / "random_forest.joblib",
            feature_names=feature_names,
            feature_sha256="abc123",
            split_info={
                "split_sizes": {"train": 1, "val": 1, "test": 1},
                "patient_counts": {"train": 1, "val": 1, "test": 1},
                "patient_overlap_counts": {
                    "train_val": 0,
                    "train_test": 0,
                    "val_test": 0,
                },
            },
            tuning=[{"params": {"n_estimators": 1}, "validation_macro_f1": 0.5}],
            selected_params={"n_estimators": 1},
            selected_thresholds=thresholds,
            test_metrics={"macro_f1": 0.5},
            estimator_configuration={"imputer_strategy": "median"},
        )

        self.assertFalse(report["archived_report_reproduced"])
        self.assertEqual(report["feature_count"], 183)
        self.assertEqual(report["feature_names"], feature_names)
        self.assertEqual(report["features_csv_sha256"], "abc123")
        self.assertEqual(report["selected_thresholds"]["CD"], 0.8)
        self.assertEqual(
            report["split_protocol"],
            {"train_folds": list(range(1, 9)), "validation_fold": 9, "test_fold": 10},
        )


if __name__ == "__main__":
    unittest.main()
