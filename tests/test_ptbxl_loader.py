"""Tests for on-demand PTB-XL record loading and live inference integration."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from deployment.inference_pipeline import MODEL_LEADS, analyze_ecg_signal
from deployment.predict import ECGModelBundle
from streamlit.testing.v1 import AppTest
from src.ecg_loader import (
    DEFAULT_PTBXL_DATASET_DIR,
    load_ptbxl_metadata,
    load_ptbxl_record,
    resolve_ptbxl_record_path,
    search_ptbxl_metadata,
)
from ui.dashboard import (
    _build_research_report_payload,
    _predict_analysis,
)
from ui.report_serialization import _json_safe
from ui.risk_assessment import EXPECTED_MODELS, build_risk_assessment


KNOWN_RECORD = "records500/00000/00001_hr"
KNOWN_RECORD_HEADER = DEFAULT_PTBXL_DATASET_DIR / f"{KNOWN_RECORD}.hea"
MODEL_ARTIFACTS = (
    Path(__file__).resolve().parents[1] / "saved_models" / "xgboost_model.joblib",
    Path(__file__).resolve().parents[1] / "saved_models" / "random_forest.joblib",
    Path(__file__).resolve().parents[1]
    / "saved_models"
    / "reliability_guided_xgboost.joblib",
    Path(__file__).resolve().parents[1]
    / "saved_models"
    / "reliability_guided_xgboost_full.joblib",
    Path(__file__).resolve().parents[1] / "saved_models" / "cnn_model.pt",
)


class PTBXLLoaderTests(unittest.TestCase):
    def test_metadata_search_is_bounded_and_prefers_exact_ecg_id(self) -> None:
        metadata = pd.DataFrame(
            {
                "ecg_id": [1, 10, 11],
                "patient_id": [101, 110, 111],
                "filename_hr": [
                    "records500/00000/00001_hr",
                    "records500/00000/00010_hr",
                    "records500/00000/00011_hr",
                ],
                "scp_codes": ["{'NORM': 100.0}", "{'MI': 100.0}", "{'HYP': 100.0}"],
            }
        )

        result = search_ptbxl_metadata(metadata, "1", limit=1)

        self.assertEqual(len(result), 1)
        self.assertEqual(int(result.iloc[0]["ecg_id"]), 1)

    def test_metadata_filename_resolves_to_existing_wfdb_record(self) -> None:
        if not KNOWN_RECORD_HEADER.is_file():
            self.skipTest("The local PTB-XL records500 dataset is not installed.")
        metadata = load_ptbxl_metadata()
        row = metadata.loc[metadata["ecg_id"].eq(1)].iloc[0]

        resolved = resolve_ptbxl_record_path(row["filename_hr"])

        self.assertEqual(resolved, KNOWN_RECORD_HEADER.with_suffix(""))
        self.assertTrue(resolved.with_suffix(".dat").is_file())

    def test_load_known_record_preserves_shape_frequency_leads_and_units(self) -> None:
        if not KNOWN_RECORD_HEADER.is_file():
            self.skipTest("The local PTB-XL records500 dataset is not installed.")

        signal, sampling_rate, lead_names, units = load_ptbxl_record(KNOWN_RECORD)

        self.assertEqual(signal.shape, (5000, 12))
        self.assertEqual(sampling_rate, 500.0)
        self.assertEqual(tuple(lead_names), MODEL_LEADS)
        self.assertEqual(len(units), 12)
        self.assertTrue(all(unit.strip().lower() == "mv" for unit in units))
        self.assertTrue(np.isfinite(signal).all())

    def test_missing_wfdb_files_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_record = "records500/99999/99999_hr"

            with self.assertRaisesRegex(FileNotFoundError, "Missing WFDB"):
                load_ptbxl_record(missing_record, dataset_dir=temporary_directory)

    def test_invalid_wfdb_header_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            record_base = Path(temporary_directory) / "records500" / "99999" / "99999_hr"
            record_base.parent.mkdir(parents=True)
            record_base.with_suffix(".hea").write_text("not a WFDB header\n", encoding="utf-8")
            record_base.with_suffix(".dat").write_bytes(b"")

            with self.assertRaisesRegex(RuntimeError, "Failed to load WFDB record"):
                load_ptbxl_record(
                    "records500/99999/99999_hr",
                    dataset_dir=temporary_directory,
                )

    def test_record_path_cannot_escape_records500(self) -> None:
        with self.assertRaisesRegex(ValueError, "relative records500"):
            resolve_ptbxl_record_path("../outside/record", dataset_dir=".")

    @unittest.skipUnless(
        KNOWN_RECORD_HEADER.is_file() and all(path.is_file() for path in MODEL_ARTIFACTS),
        "The local PTB-XL dataset and saved model artifacts are required.",
    )
    def test_known_record_runs_analysis_and_all_available_models(self) -> None:
        raw_signal, sampling_rate, lead_names, units = load_ptbxl_record(KNOWN_RECORD)
        self.assertTrue(all(unit.strip().lower() == "mv" for unit in units))

        analysis = analyze_ecg_signal(
            raw_signal,
            sampling_rate,
            lead_names,
            record_id="1",
        )
        predictions = ECGModelBundle().predict_all(
            analysis.model_features,
            analysis.raw_signal,
            analysis.sampling_rate,
            reliability_score=analysis.reliability_score,
        )
        report_predictions = _predict_analysis(analysis)

        expected_models = {
            "cnn",
            "random_forest",
            "xgboost",
            "reliability_guided_xgboost_full",
        }
        available_report_models = expected_models.intersection(report_predictions)
        self.assertEqual(available_report_models, expected_models)
        self.assertIn("reliability_guided_xgboost", predictions)
        self.assertIn("random_forest", predictions)
        self.assertEqual(set(report_predictions), expected_models)
        self.assertEqual(analysis.raw_signal.shape, (5000, 12))
        self.assertTrue(0.0 <= analysis.reliability_score <= 1.0)
        lead_scores = dict(
            zip(
                analysis.lead_reliability["lead"].astype(str),
                analysis.lead_reliability[
                    "normalized_lead_reliability_score"
                ].to_numpy(),
            )
        )
        assessment = build_risk_assessment(
            report_predictions,
            analysis.reliability_score,
            lead_scores,
            analysis.lead_names,
        )
        self.assertEqual(set(EXPECTED_MODELS), expected_models)
        self.assertTrue(assessment["model_outputs_complete"])
        self.assertEqual(len(assessment["model_evidence"]), 20)

        record_metadata = (
            load_ptbxl_metadata()
            .loc[lambda frame: frame["ecg_id"].eq(1)]
            .iloc[0]
            .to_dict()
        )
        self.assertTrue(any(pd.isna(value) for value in record_metadata.values()))
        report = _json_safe(
            _build_research_report_payload(
                analysis,
                "PTB-XL ECG 00001",
                record_metadata,
            )
        )
        exported_report = json.loads(
            json.dumps(report, indent=2, allow_nan=False, default=str)
        )
        self.assertIsNone(exported_report["record"]["metadata"]["height"])
        self.assertTrue(
            any(
                value is None
                for measurement in exported_report["interval_measurements"]
                for value in measurement.values()
            )
        )
        self.assertNotIn("saved_model_outputs", exported_report)
        self.assertNotIn("model_features", exported_report)

        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=120,
        )
        app.session_state["ecg_analysis"] = analysis
        app.session_state["ecg_predictions"] = report_predictions
        app.session_state["analysis_record_name"] = "PTB-XL ECG 00001"
        app.session_state["analysis_record_metadata"] = record_metadata
        app.session_state["dashboard_navigation"] = "Dashboard"
        app.run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertNotIn("Model Results", app.sidebar.radio(key="dashboard_navigation").options)
        metric_labels = {metric.label for metric in app.metric}
        self.assertTrue(
            {
                "Heart Rate",
                "PR Interval",
                "QRS Duration",
                "QT Interval",
                "QTc Interval",
                "Signal Quality",
                "ECG Reliability Score",
            }.issubset(metric_labels),
            metric_labels,
        )
        visible_text = "\n".join(
            str(element.value)
            for element in (
                *app.title,
                *app.header,
                *app.subheader,
                *app.caption,
                *app.markdown,
            )
        ).lower()
        disclaimer_stripped_text = (
            visible_text.replace("not disease probability or model confidence", "")
            .replace("not diagnostic confidence or disease probability", "")
            .replace("raw uncalibrated probabilities are not shown.", "")
        )
        # Phase 10B intentionally exposes friendly model names only inside the
        # collapsed "Per-model threshold results" expander (no raw probabilities
        # or internal snake_case model keys anywhere on the Dashboard).
        for hidden_value in (
            "1d cnn",
            "random forest",
            "xgboost",
            "random_forest",
            "reliability_guided_xgboost_full",
            "classification",
            "model outputs",
        ):
            self.assertNotIn(hidden_value, visible_text)
        self.assertNotIn("probability", disclaimer_stripped_text)
        self.assertNotIn("probabilities", disclaimer_stripped_text)
        self.assertIn(
            "Per-model threshold results",
            [exp.label for exp in app.expander],
        )
        app.sidebar.radio(key="dashboard_navigation").set_value("Clinical Summary")
        app.run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(
            {
                "Heart Rate",
                "PR Interval",
                "QRS Duration",
                "QT Interval",
                "QTc Interval",
                "Signal Quality",
                "ECG Reliability Score",
            }.issubset({metric.label for metric in app.metric})
        )
        app.sidebar.radio(key="dashboard_navigation").set_value("Reports")
        app.session_state["dashboard_navigation"] = "Reports"
        app.run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        report_downloads = [
            button
            for button in app.download_button
            if button.key == "download_research_report"
        ]
        self.assertEqual(len(report_downloads), 1)
        download_keys = {button.key for button in app.download_button}
        self.assertTrue(
            {
                "download_research_report_pdf",
                "download_research_report_png",
                "download_research_report_csv",
                "download_research_report",
            }.issubset(download_keys)
        )
        for model_name in available_report_models:
            self.assertEqual(
                set(report_predictions[model_name]["probabilities"][0]),
                {"NORM", "MI", "STTC", "HYP", "CD"},
            )
            probabilities = list(
                report_predictions[model_name]["probabilities"][0].values()
            )
            self.assertTrue(np.isfinite(probabilities).all())
            probability_array = np.asarray(probabilities)
            self.assertTrue(
                ((probability_array >= 0.0) & (probability_array <= 1.0)).all()
            )


if __name__ == "__main__":
    unittest.main()
