"""Focused tests for ECG upload validation and saved model loading."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from deployment.inference_pipeline import (
    MODEL_LEADS,
    load_uploaded_ecg,
    validate_ecg_signal,
)
from deployment.predict import ECGModelBundle


class ECGInputValidationTests(unittest.TestCase):
    def test_csv_leads_are_reordered_to_training_contract(self) -> None:
        columns = list(reversed(MODEL_LEADS))
        frame = pd.DataFrame(
            np.tile(np.arange(len(columns), dtype=float), (5000, 1)),
            columns=columns,
        )
        signal, fs, leads = load_uploaded_ecg(
            frame.to_csv(index=False).encode("utf-8"),
            "record.csv",
            sampling_rate_hz=500,
        )

        self.assertEqual(fs, 500)
        self.assertEqual(leads, MODEL_LEADS)
        self.assertEqual(signal[0].tolist(), list(reversed(range(12))))

    def test_npz_requires_explicit_millivolt_units(self) -> None:
        archive = BytesIO()
        np.savez(
            archive,
            raw_signal=np.zeros((5000, 12)),
            fs=np.asarray(500),
            lead_names=np.asarray(MODEL_LEADS),
        )

        with self.assertRaisesRegex(ValueError, "units"):
            load_uploaded_ecg(archive.getvalue(), "record.npz")

    def test_valid_npz_upload_reorders_leads_and_preserves_units(self) -> None:
        reversed_leads = tuple(reversed(MODEL_LEADS))
        signal = np.tile(np.arange(12, dtype=float), (5000, 1))
        archive = BytesIO()
        np.savez(
            archive,
            raw_signal=signal,
            fs=np.asarray(500),
            lead_names=np.asarray(reversed_leads),
            units=np.asarray(["mV"] * 12),
        )

        loaded, fs, leads = load_uploaded_ecg(archive.getvalue(), "record.npz")

        self.assertEqual(loaded.shape, (5000, 12))
        self.assertEqual(fs, 500.0)
        self.assertEqual(leads, MODEL_LEADS)
        self.assertEqual(loaded[0].tolist(), list(reversed(range(12))))

    def test_input_rejects_non_training_sampling_rate(self) -> None:
        with self.assertRaisesRegex(ValueError, "500 Hz"):
            validate_ecg_signal(
                np.zeros((5000, 12)),
                250,
                MODEL_LEADS,
            )

    def test_report_models_load_and_random_forest_contract_matches(self) -> None:
        bundle = ECGModelBundle()

        self.assertEqual(len(bundle.baseline_feature_names), 183)
        self.assertEqual(len(bundle.reliability_feature_names), 184)
        self.assertEqual(
            bundle.reliability_feature_names[-1],
            "reliability_score",
        )
        if bundle.random_forest is None:
            self.assertIn(
                "saved_models/random_forest.joblib",
                bundle.unavailable_models["random_forest"],
            )
            return

        self.assertEqual(bundle.random_forest.feature_names, bundle.baseline_feature_names)
        self.assertEqual(bundle.random_forest.class_names, ["NORM", "MI", "STTC", "HYP", "CD"])
        self.assertEqual(bundle.random_forest.imputer.n_features_in_, 183)
        report_path = (
            Path(__file__).resolve().parents[1]
            / "reports"
            / "random_forest_baseline_report.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        expected_thresholds = np.asarray(
            [report["selected_thresholds"][name] for name in ("NORM", "MI", "STTC", "HYP", "CD")]
        )
        np.testing.assert_allclose(bundle.thresholds["random_forest"], expected_thresholds)
        np.testing.assert_allclose(
            bundle.thresholds["random_forest"],
            [0.46, 0.34, 0.32, 0.28, 0.34],
            rtol=0.0,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
