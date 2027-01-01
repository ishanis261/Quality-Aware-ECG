"""Deterministic tests and Greedy-vs-Viterbi benchmarks for Phase M3."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from deployment.inference_pipeline import MODEL_LEADS
from ui.ecg_image_processing import (
    LeadRegion,
    detect_ecg_grid,
    digitize_lead_region,
)

REAL_FIXTURES_DIR = Path(__file__).resolve().parent / "real_ecg_photos"


def _render_lead_strip(
    *,
    width: int = 800,
    height: int = 240,
    pixels_per_mm: float = 4.0,
    paper_speed_mm_s: float = 25.0,
    gain_mm_per_mv: float = 10.0,
    amplitude_mv: float = 1.2,
    qrs_sigma_s: float = 0.012,
    bpm: float = 75.0,
    pink_grid: bool = True,
    noise_std: float = 0.0,
    gap_cols: tuple[int, int] | None = None,
    overlapping_text: bool = False,
    neighbor_distractor: bool = False,
    trace_width: int = 2,
    trace_color: tuple[int, int, int] = (10, 10, 10),
    seed: int = 42,
) -> tuple[np.ndarray, LeadRegion, np.ndarray, float]:
    """Return ``(bgr, region, gt_y_per_col, baseline_y)`` for a controlled lead strip."""
    bg = (255, 248, 248) if pink_grid else (255, 255, 255)
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    if pink_grid:
        minor = int(round(pixels_per_mm))
        major = minor * 5
        for x in range(0, width, minor):
            is_maj = x % major == 0
            c = (212, 138, 148) if is_maj else (244, 206, 212)
            draw.line([(x, 0), (x, height - 1)], fill=c, width=2 if is_maj else 1)
        for y in range(0, height, minor):
            is_maj = y % major == 0
            c = (212, 138, 148) if is_maj else (244, 206, 212)
            draw.line([(0, y), (width - 1, y)], fill=c, width=2 if is_maj else 1)

    baseline_y = float(height * 0.62)
    x0, x1 = 40, width - 40
    xs = np.arange(x0, x1, dtype=np.float64)
    t_s = (xs - x0) / (pixels_per_mm * paper_speed_mm_s)
    period = 60.0 / bpm
    phase = np.mod(t_s, period)
    sig_mv = (
        0.12 * amplitude_mv * np.exp(-((phase - 0.16) / 0.028) ** 2)
        - 0.10 * amplitude_mv * np.exp(-((phase - 0.28) / 0.010) ** 2)
        + amplitude_mv * np.exp(-((phase - 0.305) / qrs_sigma_s) ** 2)
        - 0.20 * amplitude_mv * np.exp(-((phase - 0.335) / 0.011) ** 2)
        + 0.25 * amplitude_mv * np.exp(-((phase - 0.56) / 0.050) ** 2)
    )
    gt_y = baseline_y - sig_mv * pixels_per_mm * gain_mm_per_mv

    # Draw waveform (leaving genuine blank gap if requested)
    if gap_cols is None:
        pts = list(zip(xs.astype(int).tolist(), np.round(gt_y).astype(int).tolist()))
        draw.line(pts, fill=trace_color, width=trace_width)
    else:
        g0, g1 = gap_cols
        mask_l = xs < (x0 + g0)
        mask_r = xs >= (x0 + g1)
        for m in (mask_l, mask_r):
            if int(m.sum()) >= 2:
                pts = list(zip(xs[m].astype(int).tolist(), np.round(gt_y[m]).astype(int).tolist()))
                draw.line(pts, fill=trace_color, width=trace_width)

    if overlapping_text:
        draw.text((x0 + 180, int(baseline_y - 90)), "ARTIFACT DISTRACTOR TEXT 12345", fill=(10, 10, 10))
        draw.text((x0 + 420, int(baseline_y - 82)), "EXTRA PRINTED NOTE", fill=(10, 10, 10))

    if neighbor_distractor:
        # Horizontal stray neighboring lead stroke near top edge of crop.
        ny = int(baseline_y - 95)
        draw.line([(x0 + 20, ny), (x1 - 20, ny)], fill=(12, 12, 12), width=2)

    arr = np.asarray(image, dtype=np.float32)
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        arr = np.clip(arr + rng.normal(0.0, noise_std, size=arr.shape), 0.0, 255.0)
    bgr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)
    duration = (x1 - x0) / (pixels_per_mm * paper_speed_mm_s)
    region = LeadRegion(
        lead="II",
        label_source="OCR",
        label_confidence=0.98,
        row_index=0,
        x_start=x0,
        x_end=x1,
        y_start=0,
        y_end=height,
        baseline_y=baseline_y,
        duration_seconds=duration,
    )
    return bgr, region, gt_y, baseline_y


def _evaluate_trace(
    res,
    gt_y: np.ndarray,
    region: LeadRegion,
    *,
    jump_px: float = 40.0,
) -> dict[str, float]:
    raw_y = res.trace_pixel_y
    assert raw_y is not None
    start = res.trace_x_start - region.x_start
    gt_slice = gt_y[start : start + len(raw_y)]
    valid = np.isfinite(raw_y)
    err = np.abs(raw_y[valid] - gt_slice[valid])
    mae_px = float(np.mean(err)) if err.size else float("nan")
    # Match predicted sharpest upward R-peak to the nearest ground-truth R-peak
    # (periodic multi-beat strips have identical peaks every beat cycle).
    gt_min = float(np.min(gt_slice))
    gt_peaks = [
        i for i in range(1, len(gt_slice) - 1)
        if gt_slice[i] <= gt_min + 2.0 and gt_slice[i] <= gt_slice[i - 1] and gt_slice[i] <= gt_slice[i + 1]
    ] or [int(np.argmin(gt_slice))]
    pred_peak_x = int(np.nanargmin(raw_y))
    gt_peak_x = min(gt_peaks, key=lambda idx: abs(idx - pred_peak_x))
    peak_err_px = abs(pred_peak_x - gt_peak_x)
    # Peak amplitude error (px)
    peak_amp_err = abs(float(raw_y[pred_peak_x] - gt_slice[gt_peak_x]))
    # False trace switches (points > jump_px away from ground truth)
    false_switches = int(np.count_nonzero(err > jump_px))
    return {
        "mae_px": mae_px,
        "peak_pos_err_px": float(peak_err_px),
        "peak_amp_err_px": peak_amp_err,
        "false_switches": float(false_switches),
        "coverage": res.pixel_coverage,
        "confidence": res.extraction_confidence,
        "runtime_ms": float((res.diagnostics or {}).get("runtime_ms", 0.0)),
    }


class M3ViterbiTracerTests(unittest.TestCase):
    def test_clean_synthetic_and_sharp_qrs_accuracy(self) -> None:
        for label, qrs_sigma, amp in (
            ("clean_standard", 0.012, 1.2),
            ("sharp_qrs", 0.006, 1.5),
            ("low_amplitude", 0.014, 0.25),
            ("high_amplitude", 0.012, 2.0),
        ):
            bgr, region, gt_y, by = _render_lead_strip(amplitude_mv=amp, qrs_sigma_s=qrs_sigma)
            res = digitize_lead_region(
                bgr, region, pixels_per_mm=4.0, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, baseline_y=by, method="viterbi"
            )
            self.assertEqual(res.extraction_method, "viterbi_dp", label)
            self.assertIsNotNone(res.signal_mv, label)
            self.assertGreater(res.extraction_confidence, 0.70, label)
            m = _evaluate_trace(res, gt_y, region)
            self.assertLess(m["mae_px"], 2.5, (label, m))
            self.assertLessEqual(m["peak_pos_err_px"], 2.0, (label, m))
            self.assertEqual(m["false_switches"], 0.0, (label, m))

    def test_noisy_background_and_pink_grid_crossings(self) -> None:
        bgr, region, gt_y, by = _render_lead_strip(pink_grid=True, noise_std=10.0, amplitude_mv=1.0)
        res = digitize_lead_region(
            bgr, region, pixels_per_mm=4.0, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, baseline_y=by, method="viterbi"
        )
        self.assertEqual(res.extraction_method, "viterbi_dp")
        self.assertIsNotNone(res.signal_mv)
        m = _evaluate_trace(res, gt_y, region)
        self.assertLess(m["mae_px"], 3.0, m)
        self.assertEqual(m["false_switches"], 0.0, m)

    def test_broken_waveform_preserves_exact_nan_gaps(self) -> None:
        bgr, region, _, by = _render_lead_strip(gap_cols=(260, 340), amplitude_mv=1.2)
        res = digitize_lead_region(
            bgr, region, pixels_per_mm=4.0, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, baseline_y=by, method="viterbi"
        )
        self.assertEqual(res.extraction_method, "viterbi_dp")
        self.assertIsNotNone(res.signal_mv)
        self.assertEqual(len(res.missing_segments_seconds), 1)
        # Missing columns must remain NaN in BOTH raw trace and resampled signal.
        self.assertGreaterEqual(int(np.isnan(res.trace_pixel_y).sum()), 75)
        self.assertGreaterEqual(int(np.isnan(res.signal_mv).sum()), 350)
        self.assertIsNotNone(res.warning)

    def test_overlapping_text_and_neighbor_distractor_do_not_switch_trace(self) -> None:
        for label, kw in (
            ("overlapping_text", {"overlapping_text": True}),
            ("neighbor_distractor", {"neighbor_distractor": True}),
        ):
            bgr, region, gt_y, by = _render_lead_strip(amplitude_mv=1.1, **kw)
            res = digitize_lead_region(
                bgr, region, pixels_per_mm=4.0, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, baseline_y=by, method="viterbi"
            )
            self.assertEqual(res.extraction_method, "viterbi_dp", label)
            m = _evaluate_trace(res, gt_y, region, jump_px=30.0)
            self.assertEqual(m["false_switches"], 0.0, (label, m))
            self.assertLess(m["mae_px"], 3.0, (label, m))

    def test_existing_fixtures_remain_fail_closed(self) -> None:
        for filename in ("ecg_details.png", "ecg_nodetails.png"):
            bgr = cv2.imread(str(REAL_FIXTURES_DIR / filename))
            grid = detect_ecg_grid(bgr)
            self.assertFalse(grid.detected, filename)
            self.assertIsNone(grid.pixels_per_mm, filename)

    def test_greedy_fallback_mode_remains_callable(self) -> None:
        bgr, region, gt_y, by = _render_lead_strip(amplitude_mv=1.2)
        g_res = digitize_lead_region(
            bgr, region, pixels_per_mm=4.0, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, baseline_y=by, method="greedy"
        )
        v_res = digitize_lead_region(
            bgr, region, pixels_per_mm=4.0, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, baseline_y=by, method="viterbi"
        )
        self.assertEqual(g_res.extraction_method, "greedy")
        self.assertEqual(v_res.extraction_method, "viterbi_dp")
        gm = _evaluate_trace(g_res, gt_y, region)
        vm = _evaluate_trace(v_res, gt_y, region)
        self.assertLessEqual(vm["mae_px"], gm["mae_px"] + 1.0)

    def test_all_twelve_leads_are_traced_independently(self) -> None:
        bgr, base_region, _, baseline = _render_lead_strip()
        results = {}
        for lead in MODEL_LEADS:
            region = replace(base_region, lead=lead)
            results[lead] = digitize_lead_region(
                bgr,
                region,
                pixels_per_mm=4.0,
                paper_speed_mm_s=25.0,
                gain_mm_per_mv=10.0,
                baseline_y=baseline,
            )

        self.assertEqual(tuple(results), MODEL_LEADS)
        for lead, result in results.items():
            with self.subTest(lead=lead):
                self.assertIsNotNone(result.signal_mv)
                self.assertEqual(result.region.lead, lead)
                self.assertEqual(result.processing_status, "success")
                self.assertEqual(result.calibration_status, "calibrated")
                self.assertEqual(len(result.trace_pixel_x), len(result.trace_pixel_y))
                self.assertTrue(np.all(np.diff(result.trace_pixel_x) == 1))

    def test_uncalibrated_pixel_domain_keeps_trace_and_withholds_physical_units(self) -> None:
        bgr, region, _, baseline = _render_lead_strip()
        result = digitize_lead_region(bgr, region, baseline_y=baseline)

        self.assertIsNone(result.signal_mv)
        self.assertIsNone(result.sampling_rate_hz)
        self.assertEqual(result.calibration_status, "unavailable")
        self.assertEqual(result.processing_status, "pixel_domain")
        self.assertIsNotNone(result.signal_pixels)
        self.assertIsNotNone(result.trace_pixel_x)
        self.assertTrue(np.all(np.diff(result.trace_pixel_x) == 1))
        self.assertIn("pixel-domain", result.warning.lower())

    def test_vertical_calibration_can_return_mv_without_claiming_time_samples(self) -> None:
        bgr, region, _, baseline = _render_lead_strip()
        result = digitize_lead_region(
            bgr,
            region,
            pixels_per_mm=4.0,
            gain_mm_per_mv=10.0,
            baseline_y=baseline,
        )

        self.assertIsNone(result.signal_mv)
        self.assertIsNone(result.sampling_rate_hz)
        self.assertIsNotNone(result.signal_mv_per_column)
        self.assertEqual(result.calibration_status, "partial")
        self.assertTrue(np.nanmax(result.signal_mv_per_column) > 0.8)

    def test_calibrated_conversion_preserves_polarity_and_sampling_order(self) -> None:
        bgr, region, ground_truth_y, baseline = _render_lead_strip(amplitude_mv=1.2)
        result = digitize_lead_region(
            bgr,
            region,
            pixels_per_mm=4.0,
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            calibration_confidence=0.93,
            baseline_y=baseline,
        )

        self.assertIsNotNone(result.signal_mv)
        self.assertEqual(result.sampling_rate_hz, 500.0)
        expected_peak_mv = float((baseline - np.min(ground_truth_y)) / (4.0 * 10.0))
        self.assertAlmostEqual(float(np.nanmax(result.signal_mv)), expected_peak_mv, delta=0.10)
        self.assertGreater(float(np.nanmax(result.signal_mv)), abs(float(np.nanmin(result.signal_mv))))
        self.assertEqual(len(result.signal_mv), int(result.duration_seconds * 500.0))
        self.assertEqual(result.pixels_per_mm, 4.0)
        self.assertEqual(result.paper_speed_mm_s, 25.0)
        self.assertEqual(result.gain_mm_per_mv, 10.0)
        self.assertEqual(result.calibration_confidence, 0.93)

    def test_unverified_calibration_stays_in_pixel_domain(self) -> None:
        bgr, region, _, baseline = _render_lead_strip()
        result = digitize_lead_region(
            bgr,
            region,
            pixels_per_mm=4.0,
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            calibration_confidence=0.62,
            baseline_y=baseline,
        )

        self.assertIsNone(result.signal_mv)
        self.assertIsNone(result.sampling_rate_hz)
        self.assertEqual(result.calibration_status, "unverified")
        self.assertEqual(result.processing_status, "pixel_domain")
        self.assertIsNotNone(result.signal_pixels)
        self.assertIn("verified pixels/mm and paper speed", result.warning.lower())

    def test_thin_thick_and_low_contrast_traces_remain_extractable(self) -> None:
        cases = (
            ("thin", {"trace_width": 1}),
            ("thick", {"trace_width": 5}),
            ("low_contrast", {"trace_color": (95, 95, 95)}),
        )
        for label, options in cases:
            bgr, region, ground_truth, baseline = _render_lead_strip(**options)
            result = digitize_lead_region(
                bgr,
                region,
                pixels_per_mm=4.0,
                paper_speed_mm_s=25.0,
                gain_mm_per_mv=10.0,
                baseline_y=baseline,
            )
            with self.subTest(trace=label):
                self.assertIsNotNone(result.trace_pixel_y)
                self.assertGreater(result.pixel_coverage, 0.85)
                self.assertLess(_evaluate_trace(result, ground_truth, region)["mae_px"], 4.0)

    def test_invalid_regions_and_empty_waveforms_fail_with_status(self) -> None:
        bgr, region, _, baseline = _render_lead_strip()
        invalid = replace(region, x_start=-1)
        invalid_result = digitize_lead_region(
            bgr,
            invalid,
            pixels_per_mm=4.0,
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            baseline_y=baseline,
        )
        self.assertEqual(invalid_result.processing_status, "failed")
        self.assertIn("bounds", invalid_result.warning.lower())

        blank = np.full_like(bgr, 255)
        blank_result = digitize_lead_region(
            blank,
            region,
            pixels_per_mm=4.0,
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            baseline_y=baseline,
        )
        self.assertEqual(blank_result.processing_status, "failed")
        self.assertEqual(blank_result.extraction_confidence, 0.0)
        self.assertIsNone(blank_result.signal_mv)

    def test_broken_segments_report_ambiguity_and_keep_nan_gaps(self) -> None:
        bgr, region, _, baseline = _render_lead_strip(gap_cols=(260, 340))
        result = digitize_lead_region(
            bgr,
            region,
            pixels_per_mm=4.0,
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            baseline_y=baseline,
        )

        self.assertEqual(result.processing_status, "partial")
        self.assertEqual(len(result.missing_segments_seconds), 1)
        self.assertTrue(np.isnan(result.signal_mv).any())
        self.assertIn("missing_segments_pixels", result.diagnostics)
        self.assertGreaterEqual(result.diagnostics["ambiguous_columns"], 0)


if __name__ == "__main__":
    unittest.main()
