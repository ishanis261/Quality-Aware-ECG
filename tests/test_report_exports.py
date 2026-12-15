"""Tests for branded PDF/PNG report rendering from session report data."""

from __future__ import annotations

from io import BytesIO
import json
import unittest

from PIL import Image
import pypdfium2 as pdfium

from ui.report_exports import (
    build_csv_report,
    build_pdf_report,
    build_png_summary,
    build_waveform_png,
)
from ui.report_serialization import serialize_research_report
import numpy as np


def _report() -> dict:
    return {
        "report_type": "Quality-Aware ECG research analysis",
        "research_only": True,
        "record_id": "record-42",
        "record": {
            "id": "record-42",
            "name": "record-42.csv",
            "metadata": {"source": "Upload ECG"},
            "sampling_rate_hz": 500,
            "sample_count": 5000,
            "duration_seconds": 10,
            "units": "mV",
        },
        "summary_features": {
            "heart_rate_bpm": None,
            "pr_interval_ms": 150.0,
            "qrs_duration_ms": None,
            "qt_interval_ms": 400.0,
            "qtc_bazett_ms": float("nan"),
        },
        "record_reliability": [{"record_reliability_score": 0.8}],
        "lead_reliability": [
            {"lead": "I", "normalized_lead_reliability_score": 0.8},
        ],
        "feature_reliability": [
            {"feature_name": "lead_I_mean_amplitude_mv", "feature_reliability_score": 0.8},
        ],
        "saved_model_outputs": {
            "xgboost": {
                "class_names": ["NORM", "MI"],
                "probabilities": [{"NORM": 0.7, "MI": 0.2}],
                "predictions": [{"NORM": True, "MI": False}],
                "thresholds": {"NORM": 0.5, "MI": 0.4},
            }
        },
        "risk_assessment": {
            "category": "Inconclusive",
            "decision_reason": "Only available model evidence is shown.",
            "follow_up_guidance": "Discuss concerns with a healthcare professional.",
            "detected_patterns": [],
            "model_evidence": [
                {
                    "model": "xgboost",
                    "class_code": "NORM",
                    "score": 0.7,
                    "saved_threshold": 0.5,
                    "status": "Threshold positive",
                }
            ],
        },
        "interpretation_note": "Uncalibrated research outputs; not a diagnosis.",
    }


class ReportExportTests(unittest.TestCase):
    def test_pdf_generation_includes_report_pages_and_record_identifier(self) -> None:
        pdf_bytes = build_pdf_report(_report())

        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        with pdfium.PdfDocument(pdf_bytes) as document:
            self.assertGreaterEqual(len(document), 3)
            first_page_text = document[0].get_textpage().get_text_range()
        self.assertIn("record-42", first_page_text)
        self.assertIn("Not available", first_page_text)
        self.assertNotIn("Not available ms", first_page_text)
        self.assertNotIn("Not available bpm", first_page_text)

    def test_pdf_includes_waveform_and_image_reconstruction_warnings_without_model_outputs(self) -> None:
        report = _report()
        report["image_reconstruction"] = {
            "calibration_confirmed": True,
            "reconstruction_confidence": 0.91,
            "digitization_method": "Grid-calibrated pixel-center tracing",
            "warnings": ["Lead V1 had minor baseline drift."],
        }
        signal = np.zeros((5000, 12), dtype=float)
        waveform_png = build_waveform_png(
            signal,
            ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"],
            500.0,
        )
        pdf_bytes = build_pdf_report(report, waveform_png=waveform_png)
        with pdfium.PdfDocument(pdf_bytes) as document:
            full_text = "\n".join(
                page.get_textpage().get_text_range() for page in document
            )
        self.assertIn("ECG waveform visualization", full_text)
        self.assertIn("Lead V1 had minor baseline drift.", full_text)
        self.assertNotIn("xgboost", full_text.lower())
        self.assertNotIn("probability", full_text.lower())
        self.assertNotIn("classification", full_text.lower())

    def test_png_summary_is_high_resolution_and_readable(self) -> None:
        png_bytes = build_png_summary(_report())

        with Image.open(BytesIO(png_bytes)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (1800, 2400))
            self.assertEqual(image.info["dpi"], (299.9994, 299.9994))

    def test_json_export_is_strict_and_sanitizes_missing_values(self) -> None:
        json_bytes = serialize_research_report(_report())
        payload = json.loads(json_bytes.decode("utf-8"))

        self.assertIsNone(payload["summary_features"]["heart_rate_bpm"])
        self.assertIsNone(payload["summary_features"]["qtc_bazett_ms"])
        self.assertNotIn(b"NaN", json_bytes)
        json.dumps(payload, allow_nan=False)

    def test_csv_export_contains_measurements_and_reliability_without_model_outputs(self) -> None:
        import csv
        from io import StringIO

        rows = list(csv.DictReader(StringIO(build_csv_report(_report()).decode("utf-8"))))

        pr_row = next(row for row in rows if row["name"] == "PR interval (ms)")
        self.assertEqual(pr_row["value"], "150")
        self.assertEqual(
            {row["name"] for row in rows},
            {
                "Heart rate (bpm)",
                "PR interval (ms)",
                "QRS duration (ms)",
                "QT interval (ms)",
                "QTc interval (ms)",
                "Overall signal quality",
                "record_reliability_score",
            },
        )
        self.assertEqual(set(rows[0]), {"record_id", "section", "name", "value"})
        self.assertNotIn("xgboost", build_csv_report(_report()).decode("utf-8").lower())


if __name__ == "__main__":
    unittest.main()
