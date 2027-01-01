"""Regression tests for the isolated Lead II image-analysis workflow."""

from __future__ import annotations

from pathlib import Path
import unittest

import cv2
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from ui.ecg_image_loader import (
    ECGImagePageProcessing,
    ImageInspection,
    ReconstructionResult,
)
from ui.single_lead_image_analysis import analyze_lead_ii_image, detect_lead_ii_grid
from ui.single_lead_image_page import render_single_lead_image_page


def _lead_ii_image(width: int = 1200, height: int = 500) -> np.ndarray:
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    for x in range(0, width, 5):
        color = (238, 205, 208) if x % 25 else (215, 135, 145)
        cv2.line(image, (x, 0), (x, height - 1), color, 1 if x % 25 else 2)
    for y in range(0, height, 5):
        color = (238, 205, 208) if y % 25 else (215, 135, 145)
        cv2.line(image, (0, y), (width - 1, y), color, 1 if y % 25 else 2)

    x_values = np.arange(width)
    y_values = np.full(width, 250.0)
    for beat in np.arange(100, width - 100, 200):
        y_values -= 35.0 * np.exp(-((x_values - beat) / 3.5) ** 2)
    points = np.column_stack((x_values, np.rint(y_values))).astype(np.int32)
    cv2.polylines(image, [points], False, (10, 10, 10), 2)
    return image


class SingleLeadImageAnalysisTests(unittest.TestCase):
    def test_grid_requires_repeated_square_lines_in_both_directions(self) -> None:
        grid, overlay = detect_lead_ii_grid(_lead_ii_image())
        self.assertTrue(grid.detected, grid.reason)
        self.assertAlmostEqual(grid.pixels_per_mm or 0.0, 5.0, delta=0.2)
        self.assertAlmostEqual(grid.horizontal_spacing_px or 0.0, 5.0, delta=0.2)
        self.assertAlmostEqual(grid.vertical_spacing_px or 0.0, 5.0, delta=0.2)
        self.assertGreater(grid.confidence, 0.75)
        self.assertEqual(overlay.shape, _lead_ii_image().shape)

    def test_calibrated_image_produces_filtered_signal_and_rr_measurements(self) -> None:
        result = analyze_lead_ii_image(
            _lead_ii_image(),
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            calibration_confirmed=True,
        )
        self.assertTrue(result.calibration_validated)
        self.assertIsNotNone(result.signal_mv)
        self.assertIsNotNone(result.filtered_signal_mv)
        self.assertEqual(len(result.r_peak_samples), 5)
        self.assertAlmostEqual(result.heart_rate_bpm or 0.0, 37.5, delta=3.0)
        self.assertTrue(all(1.5 <= rr <= 1.7 for rr in result.rr_intervals_seconds))
        self.assertEqual(result.quality_status, "Image and calibration checks passed")

    def test_missing_or_unconfirmed_calibration_withholds_numerical_signal(self) -> None:
        for kwargs in (
            {},
            {"paper_speed_mm_s": 25.0, "gain_mm_per_mv": 10.0},
            {"paper_speed_mm_s": 25.0, "calibration_confirmed": True},
        ):
            with self.subTest(kwargs=kwargs):
                result = analyze_lead_ii_image(_lead_ii_image(), **kwargs)
                self.assertIsNone(result.signal_mv)
                self.assertIsNone(result.heart_rate_bpm)
                self.assertFalse(result.calibration_validated)
                self.assertIsNotNone(result.reason)

    def test_rotated_blurry_and_incomplete_images_are_rejected(self) -> None:
        base = _lead_ii_image()
        rotated = cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)
        rotated_result = analyze_lead_ii_image(
            rotated,
            paper_speed_mm_s=25,
            gain_mm_per_mv=10,
            calibration_confirmed=True,
        )
        self.assertIsNone(rotated_result.signal_mv)
        self.assertIn("rotated", rotated_result.reason or "")

        blurry = cv2.GaussianBlur(base, (31, 31), 8.0)
        blurry_result = analyze_lead_ii_image(
            blurry,
            paper_speed_mm_s=25,
            gain_mm_per_mv=10,
            calibration_confirmed=True,
        )
        self.assertIsNone(blurry_result.signal_mv)
        self.assertIn("blurry", blurry_result.reason or "")

        incomplete = base.copy()
        incomplete[:, 600] = 255
        incomplete_result = analyze_lead_ii_image(
            incomplete,
            paper_speed_mm_s=25,
            gain_mm_per_mv=10,
            calibration_confirmed=True,
        )
        self.assertIsNone(incomplete_result.signal_mv)

    def test_missing_grid_is_reported_without_assuming_pitch(self) -> None:
        no_grid = np.full((500, 1200, 3), 245, dtype=np.uint8)
        cv2.line(no_grid, (20, 250), (1180, 250), (0, 0, 0), 2)
        result = analyze_lead_ii_image(
            no_grid,
            paper_speed_mm_s=25,
            gain_mm_per_mv=10,
            calibration_confirmed=True,
        )
        self.assertFalse(result.grid.detected)
        self.assertIsNone(result.grid.pixels_per_mm)
        self.assertIsNone(result.signal_mv)
        self.assertIn("grid spacing", result.reason or "")

    def test_too_short_strip_withholds_signal_when_two_beats_are_not_visible(self) -> None:
        result = analyze_lead_ii_image(
            _lead_ii_image(width=320),
            paper_speed_mm_s=25,
            gain_mm_per_mv=10,
            calibration_confirmed=True,
        )
        self.assertIsNone(result.signal_mv)
        self.assertIsNone(result.heart_rate_bpm)
        self.assertIn("two confident R-peaks", result.reason or "")

    def test_streamlit_page_renders_without_calling_the_12_lead_pipeline(self) -> None:
        def render_page() -> None:
            import streamlit as st
            from ui.single_lead_image_page import render_single_lead_image_page as render_page_body

            render_page_body()

        app = AppTest.from_function(render_page).run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertIn("Lead II image analysis", [item.value for item in app.title])
        self.assertEqual(len(app.file_uploader), 1)
        self.assertTrue(any("never invokes the saved 12-lead models" in item.value for item in app.markdown))

    def test_dashboard_hides_developer_and_single_lead_navigation(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=60).run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        navigation = app.sidebar.radio(key="dashboard_navigation")
        self.assertNotIn("Lead II image analysis", navigation.options)
        self.assertNotIn("Research Tools", navigation.options)
        self.assertNotIn("Model Evaluation", navigation.options)
        self.assertNotIn("Model Results", navigation.options)
        self.assertEqual(len(app.toggle), 0)

    def test_incomplete_image_dashboard_keeps_image_and_marks_measurements_na(self) -> None:
        inspection = ImageInspection(
            identified_leads=("II", "V1"),
            explicit_leads=("II", "V1"),
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=None,
            calibration_confirmed=False,
            grid_detected=False,
            grid_spacing_pixels=(),
            warnings=(),
            pixels_per_mm=None,
            calibration_pulse_count=0,
        )
        reconstruction = ReconstructionResult(
            signal=None,
            confidence=None,
            warnings=(),
            reason="ECG lead-strip layout could not be reliably confirmed.",
            lead_waveforms={},
        )
        image_processing = ECGImagePageProcessing(
            inspection=inspection,
            reconstruction=reconstruction,
            enhanced_image=Image.new("RGB", (320, 180), "white"),
        )
        source_image = Image.new("RGB", (320, 180), "white")

        def render_page(image_processing, source_image) -> None:
            import streamlit as st
            from ui.dashboard import _render_ecg_analysis_page

            st.session_state["ecg_image_processing"] = image_processing
            st.session_state["ecg_source_preview_image"] = source_image
            _render_ecg_analysis_page(None)

        app = AppTest.from_function(
            render_page,
            args=(image_processing, source_image),
            default_timeout=30,
        ).run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(app.image)
        self.assertTrue(any("complete validated waveform is not available" in item.value for item in app.info))
        self.assertTrue(
            any(
                "Model inference was not run" in item.value
                for item in (*app.info, *app.caption)
            )
        )
        self.assertTrue(app.dataframe)
        self.assertIn("Unavailable", str(app.dataframe[0].value))
        self.assertNotIn(
            "Available (research estimate)",
            str(app.dataframe[0].value),
        )

    def test_single_lead_page_renders_confidence_quality_measurements_and_atypical_gate(self) -> None:
        from io import BytesIO

        image = Image.fromarray(_lead_ii_image())
        buf = BytesIO()
        image.save(buf, format="PNG")

        def render_page() -> None:
            from ui.single_lead_image_page import render_single_lead_image_page as render_page_body

            render_page_body()

        app = AppTest.from_function(render_page, default_timeout=60).run()
        app.file_uploader[0].upload("lead_ii.png", buf.getvalue(), "image/png").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])

        # Standard 25 mm/s and 10 mm/mV with confirmation renders confidence, quality, and C2 measurements.
        app.text_input(key="single_lead_paper_speed").set_value("25")
        app.text_input(key="single_lead_gain").set_value("10")
        app.checkbox(key="single_lead_calibration_checked").check()
        app.button[0].click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])

        subheaders = [item.value for item in app.subheader]
        self.assertIn("Calibration and tracing confidence", subheaders)
        self.assertIn("Signal quality (single-lead image-derived research estimate)", subheaders)
        self.assertIn("Additive interval & landmark estimates (research only)", subheaders)

        metric_labels = {item.label for item in app.metric}
        for expected in (
            "Validation summary",
            "Grid confidence",
            "Calibration confidence",
            "Tracing confidence",
            "PR interval (est.)",
            "Approx. QRS width proxy",
            "QT-to-T-peak proxy",
            "ST J+60 mV (est.)",
            "ST J+80 mV (est.)",
        ):
            self.assertIn(expected, metric_labels)

        # Atypical setting (20 mm/mV gain) without atypical confirmation withholds mV signal cleanly.
        app.text_input(key="single_lead_gain").set_value("20")
        app.checkbox(key="single_lead_atypical_calibration_checked").uncheck()
        app.button[0].click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(any("Atypical" in w.value for w in app.warning))
        self.assertNotIn("Additive interval & landmark estimates (research only)", [s.value for s in app.subheader])

        # Confirming atypical calibration unlocks reconstruction & C2 estimates.
        app.checkbox(key="single_lead_atypical_calibration_checked").check()
        app.button[0].click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertIn(
            "Additive interval & landmark estimates (research only)",
            [s.value for s in app.subheader],
        )


if __name__ == "__main__":
    unittest.main()
