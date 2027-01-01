"""Focused regression tests for Phase 8 lead-wise ECG image waveform analysis."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from deployment.inference_pipeline import MODEL_LEADS
from ui.ecg_image_loader import (
    ECGImagePage,
    ECGImagePageProcessing,
    ImageInspection,
    ReconstructionResult,
    process_ecg_image_page,
)
from ui.ecg_image_processing import DigitizationResult
from ui.ecg_printed_report import PrintedECGReport, PrintedOCRField, printed_report_as_dict
from ui.lead_wise_image_analysis import (
    IMAGE_DERIVED_PROVENANCE,
    LEAD_WISE_DISCLAIMER,
    NATIVE_DIGITAL_PROVENANCE,
    PRINTED_OCR_PROVENANCE,
    analyze_lead_wise_image_processing,
    lead_wise_analysis_as_dict,
    lead_wise_table_frame,
    m4_delineation_beat_frame,
    m4_delineation_table_frame,
)


def _synthetic_calibrated_ecg_strip(
    duration_seconds: float = 5.0,
    fs: float = 500.0,
    bpm: float = 75.0,
) -> np.ndarray:
    """Create a clean 1-D synthetic ECG-like waveform in mV with P/QRS/T deflections."""
    n = int(round(duration_seconds * fs))
    t = np.arange(n, dtype=np.float64) / fs
    period = 60.0 / bpm
    phase = np.mod(t, period)
    p_wave = 0.12 * np.exp(-((phase - 0.16) / 0.025) ** 2)
    q_wave = -0.10 * np.exp(-((phase - 0.285) / 0.008) ** 2)
    r_wave = 1.15 * np.exp(-((phase - 0.305) / 0.011) ** 2)
    s_wave = -0.22 * np.exp(-((phase - 0.328) / 0.010) ** 2)
    t_wave = 0.30 * np.exp(-((phase - 0.56) / 0.045) ** 2)
    return p_wave + q_wave + r_wave + s_wave + t_wave


def _make_processing(
    *,
    lead_waveforms: dict[str, np.ndarray],
    grid_detected: bool = True,
    calibration_confirmed: bool = True,
    pixels_per_mm: float | None = 4.0,
    paper_speed_mm_s: float | None = 25.0,
    gain_mm_per_mv: float | None = 10.0,
    lead_missing_segments: dict[str, tuple[tuple[float, float], ...]] | None = None,
    lead_durations: dict[str, float] | None = None,
    fs: float = 500.0,
) -> ECGImagePageProcessing:
    durations = lead_durations or {
        lead: float(arr.size / fs) for lead, arr in lead_waveforms.items()
    }
    inspection = ImageInspection(
        identified_leads=tuple(lead_waveforms.keys()),
        explicit_leads=tuple(lead_waveforms.keys()),
        paper_speed_mm_s=paper_speed_mm_s,
        gain_mm_per_mv=gain_mm_per_mv,
        calibration_confirmed=calibration_confirmed,
        grid_detected=grid_detected,
        grid_spacing_pixels=(4, 4) if pixels_per_mm else (),
        pixels_per_mm=pixels_per_mm,
        warnings=(),
    )
    reconstruction = ReconstructionResult(
        signal=None,  # Raster uploads must ALWAYS keep combined signal None
        confidence=None,
        warnings=(),
        reason="Raster-derived samples do not establish native 500 Hz acquisition.",
        lead_waveforms=lead_waveforms,
        lead_durations=durations,
        lead_trace_confidences={lead: 0.98 for lead in lead_waveforms},
        lead_missing_segments=lead_missing_segments or {},
        lead_digitizations={
            lead: DigitizationResult(
                signal_mv=np.asarray(waveform, dtype=np.float64),
                pixel_coverage=0.98,
                duration_seconds=durations[lead],
                missing_segments_seconds=tuple((lead_missing_segments or {}).get(lead, ())),
                warning=None,
                extraction_confidence=0.98,
                sampling_rate_hz=fs,
                pixels_per_mm=pixels_per_mm,
                paper_speed_mm_s=paper_speed_mm_s,
                gain_mm_per_mv=gain_mm_per_mv,
                calibration_confidence=0.98 if calibration_confirmed else None,
                calibration_status=(
                    "calibrated"
                    if calibration_confirmed
                    and pixels_per_mm is not None
                    and paper_speed_mm_s is not None
                    and gain_mm_per_mv is not None
                    else "unavailable"
                ),
                processing_status=(
                    "partial" if np.isnan(np.asarray(waveform)).any() else "success"
                ),
            )
            for lead, waveform in lead_waveforms.items()
        },
    )
    return ECGImagePageProcessing(
        inspection=inspection,
        reconstruction=reconstruction,
        enhanced_image=Image.new("RGB", (400, 200), (255, 255, 255)),
        diagnostic_images={},
    )


class LeadWiseImageAnalysisTests(unittest.TestCase):
    def test_a_uncalibrated_real_image_produces_zero_waveform_measurements(self) -> None:
        image_path = Path(__file__).resolve().parents[1] / "tests" / "real_ecg_photos" / "ecg_nodetails.png"
        image = Image.open(image_path)
        processing = process_ecg_image_page(
            ECGImagePage(image=image, page_number=1, embedded_text="")
        )

        # Safety invariants from raster pipeline
        self.assertIsNone(processing.reconstruction.signal)
        self.assertFalse(processing.inspection.grid_detected)
        self.assertFalse(processing.inspection.calibration_confirmed)

        result = analyze_lead_wise_image_processing(processing)
        self.assertEqual(len(result.leads), 12)
        self.assertEqual(result.valid_lead_count, 0)
        self.assertEqual(result.digitized_lead_count, 0)
        self.assertEqual(result.provenance, IMAGE_DERIVED_PROVENANCE)
        self.assertTrue(result.research_only)
        self.assertIsNotNone(result.waveform_delineation)
        self.assertEqual(result.waveform_delineation.available_lead_count, 0)
        self.assertTrue(
            all(
                item.status == "unavailable" and item.reason
                for item in result.waveform_delineation.leads
            )
        )

        for item in result.leads:
            self.assertEqual(item.measurement_status, "unavailable")
            self.assertIsNone(item.signal_mv)
            self.assertIsNone(item.heart_rate_bpm)
            self.assertIsNone(item.rr_interval_ms)
            self.assertIsNone(item.pr_interval_ms)
            self.assertIsNone(item.qrs_duration_ms)
            self.assertIsNone(item.qt_tpeak_proxy_ms)
            self.assertIsNone(item.r_wave_amplitude_mv)
            self.assertIsNone(item.st_j60_mv)
            self.assertIsNone(item.st_j80_mv)
            self.assertTrue(item.reason)

        frame = lead_wise_table_frame(result)
        self.assertEqual(len(frame), 12)
        self.assertEqual(
            list(frame["Lead"]),
            ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
        )

    def test_b_calibrated_synthetic_lead_executes_measurements_with_research_provenance(self) -> None:
        lead_ii = _synthetic_calibrated_ecg_strip(duration_seconds=5.0, fs=500.0, bpm=75.0)
        processing = _make_processing(lead_waveforms={"II": lead_ii})
        result = analyze_lead_wise_image_processing(processing)

        self.assertIsNone(processing.reconstruction.signal)
        self.assertEqual(result.valid_lead_count, 1)
        self.assertEqual(result.digitized_lead_count, 1)

        by_lead = {item.lead: item for item in result.leads}
        ii = by_lead["II"]
        self.assertEqual(ii.measurement_status, "available")
        self.assertEqual(ii.provenance, IMAGE_DERIVED_PROVENANCE)
        self.assertTrue(ii.research_only)
        self.assertGreaterEqual(ii.beat_count, 5)
        self.assertIsNotNone(ii.heart_rate_bpm)
        self.assertAlmostEqual(ii.heart_rate_bpm, 75.0, delta=3.0)
        self.assertIsNotNone(ii.rr_interval_ms)
        self.assertAlmostEqual(ii.rr_interval_ms, 800.0, delta=35.0)
        self.assertIsNotNone(ii.r_wave_amplitude_mv)
        self.assertGreater(ii.r_wave_amplitude_mv, 0.8)
        self.assertIsNotNone(ii.quality)
        self.assertEqual(ii.quality.status, "available")
        self.assertIn("P", ii.landmark_statuses)
        self.assertIn("R", ii.landmark_statuses)
        self.assertTrue(len(ii.beat_measurements) >= 5)
        self.assertIsNotNone(result.waveform_delineation)
        m4_ii = next(
            item for item in result.waveform_delineation.leads if item.lead == "II"
        )
        self.assertEqual(m4_ii.calibration_status, "calibrated")
        self.assertEqual(m4_ii.sampling_rate_hz, 500.0)
        self.assertGreater(m4_ii.beat_count, 0)
        self.assertEqual(m4_ii.beats[0].lead, "II")
        m4_summary = m4_delineation_table_frame(result.waveform_delineation)
        self.assertEqual(len(m4_summary), 12)
        lead_i_row = m4_summary.loc[m4_summary["Lead"] == "I"].iloc[0]
        self.assertEqual(lead_i_row["PR median (ms)"], "Unavailable")
        self.assertEqual(lead_i_row["QTc Bazett median (ms)"], "Unavailable")
        self.assertIn("ST J+60 median (mV, research estimate)", m4_summary.columns)
        m4_beats = m4_delineation_beat_frame(m4_ii)
        self.assertIn("P onset sample", m4_beats.columns)
        self.assertIn("QRS offset / J time (s)", m4_beats.columns)

        # Unprovided leads must remain strictly unavailable (no cross-lead fabrication).
        for lead in MODEL_LEADS:
            if lead != "II":
                self.assertEqual(by_lead[lead].measurement_status, "unavailable")
                self.assertIsNone(by_lead[lead].signal_mv)
                self.assertIsNone(by_lead[lead].heart_rate_bpm)

    def test_c_missing_waveform_gap_preserves_nan_and_withholds_measurements(self) -> None:
        strip = _synthetic_calibrated_ecg_strip(duration_seconds=5.0, fs=500.0, bpm=75.0)
        strip[1000:1120] = np.nan
        processing = _make_processing(
            lead_waveforms={"II": strip},
            lead_missing_segments={"II": ((2.0, 2.24),)},
        )
        result = analyze_lead_wise_image_processing(processing)
        ii = next(item for item in result.leads if item.lead == "II")

        self.assertEqual(ii.measurement_status, "unavailable")
        self.assertIsNotNone(ii.signal_mv)
        # NaN gap must remain verbatim (zero interpolation).
        self.assertEqual(int(np.isnan(ii.signal_mv[1000:1120]).sum()), 120)
        self.assertIn("gap", (ii.reason or "").lower())
        self.assertIn("nan", (ii.reason or "").lower())
        self.assertIsNone(ii.heart_rate_bpm)
        self.assertIsNone(ii.pr_interval_ms)
        self.assertIsNotNone(result.waveform_delineation)
        m4_ii = next(
            item for item in result.waveform_delineation.leads if item.lead == "II"
        )
        self.assertGreater(m4_ii.beat_count, 0)
        self.assertEqual(m4_ii.missing_segments_seconds, ((2.0, 2.24),))
        self.assertTrue(
            any(beat.segment_number == 2 for beat in m4_ii.beats),
            "A usable finite run after the gap should still produce independent beats.",
        )

    def test_d_short_lead_strip_withholds_unsupported_measurements(self) -> None:
        short_strip = _synthetic_calibrated_ecg_strip(duration_seconds=1.0, fs=500.0, bpm=75.0)
        processing = _make_processing(lead_waveforms={"II": short_strip})
        result = analyze_lead_wise_image_processing(processing)
        ii = next(item for item in result.leads if item.lead == "II")

        self.assertEqual(ii.measurement_status, "unavailable")
        self.assertIsNotNone(ii.signal_mv)
        self.assertIsNone(ii.heart_rate_bpm)
        self.assertIsNone(ii.rr_interval_ms)
        self.assertIn("shorter", (ii.reason or "").lower())

    def test_f_provenance_separation_and_dashboard_rendering(self) -> None:
        strip = _synthetic_calibrated_ecg_strip(duration_seconds=5.0, fs=500.0, bpm=75.0)
        processing = _make_processing(lead_waveforms={"II": strip})
        lw = analyze_lead_wise_image_processing(processing)
        lw_dict = lead_wise_analysis_as_dict(lw)

        # Printed OCR report has its own distinct provenance value.
        hr_ocr = PrintedOCRField(
            label="Heart rate",
            value="118 bpm",
            status="extracted_unconfirmed",
            source_text="HR:118bpm",
            confidence=0.95,
            source_region="printed-header",
        )
        empty_field = PrintedOCRField(
            label="Unavailable",
            value=None,
            status="unavailable",
        )
        printed = PrintedECGReport(
            patient_metadata=(),
            printed_hr=hr_ocr,
            printed_pr=empty_field,
            printed_qrs=empty_field,
            printed_qt_qtc=empty_field,
            printed_axes=empty_field,
            printed_paper_speed=empty_field,
            printed_gain=empty_field,
            printed_interpretation=empty_field,
            raw_header_lines=(),
        )
        printed_dict = printed_report_as_dict(printed)

        self.assertEqual(lw_dict["provenance"], IMAGE_DERIVED_PROVENANCE)
        self.assertNotEqual(IMAGE_DERIVED_PROVENANCE, PRINTED_OCR_PROVENANCE)
        self.assertNotEqual(IMAGE_DERIVED_PROVENANCE, NATIVE_DIGITAL_PROVENANCE)
        self.assertNotEqual(PRINTED_OCR_PROVENANCE, NATIVE_DIGITAL_PROVENANCE)
        self.assertEqual(printed_dict["printed_hr"]["value"], "118 bpm")
        ii_dict = next(item for item in lw_dict["leads"] if item["lead"] == "II")
        self.assertAlmostEqual(ii_dict["heart_rate_bpm"], 75.0, delta=3.0)
        self.assertNotEqual(ii_dict["heart_rate_bpm"], 118.0)

        # Dashboard rendering check via AppTest (no model predictions / no ecg_analysis).
        def script(proc_obj):
            from ui.dashboard import _render_lead_wise_image_analysis

            _render_lead_wise_image_analysis(proc_obj, key_prefix="test_lw")

        app = AppTest.from_function(script, args=(processing,), default_timeout=60)
        app.run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertIn("Image-Derived Lead-Wise Analysis", [h.value for h in app.subheader])
        self.assertIn(
            "**M4 PQRST delineation and interval estimates**",
            [markdown.value for markdown in app.markdown],
        )
        self.assertTrue(
            any(LEAD_WISE_DISCLAIMER in c.value for c in app.caption),
            "Required disclaimer caption missing",
        )
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("J+60/J+80 values are ST research estimates", captions)
        self.assertIn("not a landmark probability", captions)
        self.assertNotIn("ecg_analysis", app.session_state)
        self.assertNotIn("ecg_predictions", app.session_state)
