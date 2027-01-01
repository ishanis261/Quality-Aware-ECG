"""Unit tests for the M6 real-world ECG image validation benchmark framework.

Note: Metric-math tests use small in-memory arrays strictly to verify benchmark
calculations. They are NOT real-world ECG validation results.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ui.ecg_image_loader import ImageInspection, ReconstructionResult
from ui.real_world_validation import (
    BenchmarkEntryResult,
    CalibrationMetrics,
    LeadDetectionMetrics,
    ReferenceData,
    SafetyGateStatus,
    compute_calibration_metrics,
    compute_lead_detection_metrics,
    compute_waveform_comparison,
    evaluate_safety_and_m5_integration,
    load_benchmark_manifest,
    render_validation_report_markdown,
    summarize_benchmark_results,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "tests" / "real_ecg_photos" / "m6_benchmark_manifest.json"


def _dummy_processing(
    *,
    signal=None,
    inferred_leads=(),
    grid_detected=False,
    calibration_confirmed=False,
):
    return SimpleNamespace(
        inspection=ImageInspection(
            identified_leads=("I", "II"),
            explicit_leads=("I", "II"),
            inferred_leads=inferred_leads,
            paper_speed_mm_s=25.0 if calibration_confirmed else None,
            gain_mm_per_mv=10.0 if calibration_confirmed else None,
            pixels_per_mm=4.0 if grid_detected else None,
            calibration_confirmed=calibration_confirmed,
            calibration_confidence=0.9 if calibration_confirmed else 0.0,
            calibration_text_recognized=calibration_confirmed,
            calibration_pulse_count=2 if calibration_confirmed else 0,
            candidate_pulse_count=2 if calibration_confirmed else 0,
            grid_detected=grid_detected,
            grid_confidence=0.8 if grid_detected else 0.2,
            grid_spacing_pixels=(4, 4) if grid_detected else (),
            grid_failure_reason=None if grid_detected else "low periodicity",
            warnings=(),
        ),
        reconstruction=ReconstructionResult(
            signal=signal,
            confidence=None,
            warnings=(),
            reason="Blocked",
        ),
    )


class M6ValidationFrameworkTests(unittest.TestCase):
    def test_project_manifest_loads_and_labels_existing_images_honestly(self) -> None:
        entries = load_benchmark_manifest(MANIFEST_PATH)
        self.assertEqual([e.entry_id for e in entries], ["ecg_details", "ecg_nodetails"])
        for entry in entries:
            self.assertTrue(entry.deidentified)
            self.assertEqual(entry.data_tier, "real_uncalibrated_no_reference")
            self.assertIsNone(entry.reference)
            self.assertTrue(entry.missing_reference_reason)
            self.assertTrue((PROJECT_ROOT / entry.image_path).exists())

    def test_manifest_rejects_synthetic_tier_and_non_deidentified_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_tier = Path(tmp) / "bad_tier.json"
            bad_tier.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "entry_id": "synth_1",
                                "image_path": "fake.png",
                                "data_tier": "synthetic_fixture",
                                "deidentified": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Synthetic fixtures cannot be registered"):
                load_benchmark_manifest(bad_tier)

            not_deid = Path(tmp) / "not_deid.json"
            not_deid.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "entry_id": "raw_1",
                                "image_path": "raw.png",
                                "data_tier": "real_uncalibrated_no_reference",
                                "deidentified": False,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "deidentified"):
                load_benchmark_manifest(not_deid)

            missing_ref = Path(tmp) / "missing_ref.json"
            missing_ref.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "entry_id": "cal_1",
                                "image_path": "cal.png",
                                "data_tier": "real_calibrated_with_reference",
                                "deidentified": True,
                                "reference": None,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "provides no reference data"):
                load_benchmark_manifest(missing_ref)

    def test_lead_calibration_and_waveform_metrics_handle_gaps_accurately(self) -> None:
        ref = ReferenceData(
            expected_leads=("I", "II", "III", "V1"),
            expected_layout="6x2",
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            pixels_per_mm=4.0,
        )
        lead_metrics = compute_lead_detection_metrics(
            ("I", "II", "V1", "V2"),
            (),
            "6x2",
            ref,
        )
        self.assertAlmostEqual(lead_metrics.recall, 0.75)
        self.assertAlmostEqual(lead_metrics.precision, 0.75)
        self.assertEqual(lead_metrics.missing_expected_leads, ("III",))
        self.assertEqual(lead_metrics.unexpected_leads, ("V2",))
        self.assertTrue(lead_metrics.layout_matched)

        proc = _dummy_processing(grid_detected=True, calibration_confirmed=True)
        cal = compute_calibration_metrics(proc, ref)
        self.assertEqual(cal.paper_speed_abs_error, 0.0)
        self.assertEqual(cal.gain_abs_error, 0.0)
        self.assertEqual(cal.pixels_per_mm_rel_error, 0.0)

        ext = np.array([0.0, 0.5, np.nan, 1.0, 0.0], dtype=np.float64)
        ref_w = np.array([0.0, 0.4, 0.9, 1.0, 0.1], dtype=np.float64)
        wc = compute_waveform_comparison("II", ext, ref_w)
        self.assertEqual(wc.overlap_samples, 4)
        self.assertAlmostEqual(wc.finite_overlap_ratio, 0.8)
        self.assertAlmostEqual(wc.mae_mv, 0.05)
        self.assertGreater(wc.pearson_r, 0.98)

    def test_safety_gates_pass_when_uncalibrated_and_fail_on_violations(self) -> None:
        safe = evaluate_safety_and_m5_integration(
            _dummy_processing(),
            valid_measurement_lead_count=0,
            printed_interpretation_present=True,
        )
        self.assertTrue(safe.all_safety_gates_passed)
        self.assertTrue(safe.m5_is_inconclusive)
        self.assertEqual(safe.m5_item_count, 0)
        self.assertTrue(safe.m5_has_emergency_warning)

        unsafe = evaluate_safety_and_m5_integration(
            _dummy_processing(signal=np.zeros((10, 12)), inferred_leads=("V6",)),
            valid_measurement_lead_count=2,
            printed_interpretation_present=False,
        )
        self.assertFalse(unsafe.all_safety_gates_passed)
        self.assertEqual(len(unsafe.violations), 3)

    def test_report_discloses_missing_reference_data_and_aggregates_failure_tags(self) -> None:
        safety = SafetyGateStatus(
            raster_model_signal_blocked=True,
            no_inferred_leads=True,
            uncalibrated_blocks_measurements=True,
            m5_category="Inconclusive",
            m5_is_inconclusive=True,
            m5_item_count=0,
            m5_has_emergency_warning=True,
            m5_non_diagnostic_disclaimer_present=True,
            all_safety_gates_passed=True,
        )
        sample_result = BenchmarkEntryResult(
            entry_id="sample_uncal",
            image_path="tests/real_ecg_photos/sample.png",
            data_tier="real_uncalibrated_no_reference",
            sha256_actual="ABC",
            sha256_matched=True,
            file_size_bytes=1234,
            dimensions_wh=(1000, 600),
            color_mode="RGB",
            orientation_degrees=0,
            deskew_degrees=0.0,
            failure_tags=("shadow", "rotation", "perspective_distortion", "noise", "overlapping_traces", "missing_sections", "uncalibrated"),
            lead_detection=LeadDetectionMetrics(("I",), (), 1, 0, "unconfirmed"),
            calibration=CalibrationMetrics(False, 0.2, None, "low periodicity", False, 0.0, False, 0, 0, None, None, None),
            digitized_lead_count=0,
            valid_measurement_lead_count=0,
            m4_delineated_lead_count=0,
            m4_total_beats=0,
            printed_ocr_measurements_found=(),
            printed_interpretation_present=False,
            waveform_comparisons=(),
            measurement_errors=(),
            safety_gates=safety,
            warnings=(),
            runtime_seconds=1.25,
            missing_reference_reason="No reference data.",
        )
        summary = summarize_benchmark_results([sample_result])
        self.assertFalse(summary.real_world_accuracy_established)
        self.assertIn("NOT ESTABLISHED", summary.real_world_accuracy_status)
        self.assertEqual(summary.safety_pass_count, 1)
        for tag in ("shadow", "rotation", "perspective_distortion", "noise", "overlapping_traces", "missing_sections", "uncalibrated"):
            self.assertEqual(summary.failure_tag_counts[tag]["count"], 1)
            self.assertEqual(summary.failure_tag_counts[tag]["safety_passed"], 1)

        md = render_validation_report_markdown(summary)
        self.assertIn("NOT ESTABLISHED", md)
        self.assertIn("Missing Data Required for Quantitative Real-World Accuracy", md)
        self.assertIn("Scientific integrity notice", md)


if __name__ == "__main__":
    unittest.main()
