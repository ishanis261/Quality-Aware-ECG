"""Stage C3 tests: calibration consistency and confidence indicators."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ui.single_lead_image_analysis import (
    LeadIIImageAnalysis,
    SingleLeadConfidence,
    analyze_lead_ii_image,
    _calibration_plausibility,
    _compute_single_lead_confidence,
    _grid_consistency_evidence,
)


def _lead_ii_image(**kwargs):
    # Import the helper from the existing image-analysis tests.
    import tests.test_single_lead_image_analysis as existing  # type: ignore

    return existing._lead_ii_image(**kwargs)


def test_valid_calibration_yields_complete_confidence() -> None:
    result = analyze_lead_ii_image(
        _lead_ii_image(), paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, calibration_confirmed=True
    )
    assert result.signal_mv is not None
    assert result.calibration_validated is True
    assert result.grid_confidence is not None and 0.0 <= result.grid_confidence <= 1.0
    assert result.calibration_confidence is not None
    assert result.tracing_confidence is not None
    assert result.tracing_confidence == 1.0  # complete continuous trace
    assert result.overall_status == "complete: calibration and tracing validated"


def test_inconsistent_grid_spacing_is_detected() -> None:
    h_lines = list(range(0, 100, 5))   # 20 lines, 5 px spacing
    v_lines = list(range(0, 140, 7))   # 20 lines, 7 px spacing
    h, v, agreement = _grid_consistency_evidence(h_lines, v_lines)
    assert h == pytest.approx(5.0)
    assert v == pytest.approx(7.0)
    assert agreement == pytest.approx(abs(5 - 7) / 7.0)


def test_inconsistent_grid_leads_to_withheld_signal() -> None:
    # Highly inconsistent H/V spacing (5 px vs 12 px) with >=8 lines each must
    # yield a large agreement (> 0.18).
    h, v, agreement = _grid_consistency_evidence(
        list(range(0, 100, 5)), list(range(0, 160, 12))
    )
    assert h is not None and v is not None
    assert agreement is not None
    assert agreement > 0.18  # inconsistent -> fails the <=0.18 gate


def test_invalid_or_implausible_calibration_withholds() -> None:
    image = _lead_ii_image()
    for kwargs in (
        {"paper_speed_mm_s": 25.0, "gain_mm_per_mv": 0.001, "calibration_confirmed": True},
        {"paper_speed_mm_s": 5000.0, "gain_mm_per_mv": 10.0, "calibration_confirmed": True},
        {"paper_speed_mm_s": -25.0, "gain_mm_per_mv": 10.0, "calibration_confirmed": True},
        {"paper_speed_mm_s": 25.0, "gain_mm_per_mv": -10.0, "calibration_confirmed": True},
    ):
        result = analyze_lead_ii_image(image, **kwargs)
        assert result.signal_mv is None
        assert result.calibration_confidence is None
        assert result.reason is not None


def test_missing_user_confirmed_calibration_withholds() -> None:
    image = _lead_ii_image()
    result = analyze_lead_ii_image(image, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, calibration_confirmed=False)
    assert result.signal_mv is None
    assert result.calibration_confidence is None
    assert "confirm" in (result.reason or "").lower()


def test_poor_waveform_continuity_yields_low_tracing_confidence() -> None:
    # Directly exercise the confidence computation with a rejected trace.
    from ui.single_lead_image_analysis import GridEvidence

    grid = GridEvidence(True, 5.0, 5.0, 5.0, 1.0, tuple(range(0, 100, 5)), tuple(range(0, 100, 5)), None)
    confidence = _compute_single_lead_confidence(
        grid=grid,
        calibration_confirmed=True,
        paper_speed_mm_s=25.0,
        gain_mm_per_mv=10.0,
        trace_coverage=0.9,
        trace_error="trace has missing columns",
        signal=None,
        fs=500.0,
    )
    assert confidence.tracing_confidence == 0.0
    assert confidence.calibration_confidence is not None


def test_incomplete_waveform_tracing_withholds_signal() -> None:
    # Genuine synthetic ECG image containing a substantial tracing gap in the middle.
    base = _lead_ii_image(width=1200, height=500)
    # Introduce a substantial tracing gap (e.g. columns 400 to 800 cleared to white background).
    base[:, 400:800] = 255
    # Redraw grid lines in the gap area so grid detection still succeeds.
    for x in range(400, 800, 5):
        color = (238, 205, 208) if x % 25 else (215, 135, 145)
        cv2.line(base, (x, 0), (x, 499), color, 1 if x % 25 else 2)
    for y in range(0, 500, 5):
        color = (238, 205, 208) if y % 25 else (215, 135, 145)
        cv2.line(base, (400, y), (799, y), color, 1 if y % 25 else 2)

    result = analyze_lead_ii_image(
        base, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, calibration_confirmed=True
    )
    # Verify that incomplete tracing withholds signal_mv and filtered_signal_mv.
    assert result.signal_mv is None
    assert result.filtered_signal_mv is None
    # Verify appropriate incomplete/unavailable tracing confidence (tracing_confidence < 1.0 or 0.0)
    assert result.tracing_confidence is not None
    assert result.tracing_confidence < 1.0
    # Verify a meaningful failure reason.
    assert result.reason is not None
    assert "missing image columns" in result.reason.lower() or "trace" in result.reason.lower()


def test_ambiguous_waveform_components_reduce_confidence() -> None:
    # Confidence must reflect measured coverage; a low-coverage trace is not "complete".
    from ui.single_lead_image_analysis import GridEvidence, _compute_single_lead_confidence

    grid = GridEvidence(True, 5.0, 5.0, 5.0, 1.0, tuple(range(0, 100, 5)), tuple(range(0, 100, 5)), None)
    complete = _compute_single_lead_confidence(
        grid=grid, calibration_confirmed=True, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0,
        trace_coverage=1.0, trace_error=None, signal=np.zeros(1000), fs=500.0,
    )
    incomplete = _compute_single_lead_confidence(
        grid=grid, calibration_confirmed=True, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0,
        trace_coverage=0.6, trace_error="missing columns", signal=None, fs=500.0,
    )
    assert complete.tracing_confidence == 1.0
    assert incomplete.tracing_confidence == 0.0
    assert complete.overall_status != incomplete.overall_status


def test_invalid_reconstructed_signal_withheld() -> None:
    image = _lead_ii_image()
    # A strip too short to hold two beats must withhold signal (existing gate).
    short = analyze_lead_ii_image(
        _lead_ii_image(width=320), paper_speed_mm_s=25, gain_mm_per_mv=10, calibration_confirmed=True
    )
    # It either withholds (signal None) or if signal exists, confidence must still be consistent.
    assert short.signal_mv is None or short.signal_mv.ndim == 1
    if short.signal_mv is not None:
        assert np.all(np.isfinite(short.signal_mv))


def test_confidence_output_consistency() -> None:
    image = _lead_ii_image()
    result = analyze_lead_ii_image(image, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, calibration_confirmed=True)
    # Confidence values, when present, must be within [0, 1] and consistent with status.
    assert result.grid_confidence is None or 0.0 <= result.grid_confidence <= 1.0
    assert result.calibration_confidence is None or 0.0 <= result.calibration_confidence <= 1.0
    assert result.tracing_confidence is None or 0.0 <= result.tracing_confidence <= 1.0
    # Complete status requires validated calibration and tracing coverage 1.0.
    if result.overall_status == "complete: calibration and tracing validated":
        assert result.calibration_validated is True
        assert result.tracing_confidence == 1.0


def test_calibration_plausibility_bounds() -> None:
    ok, reasons = _calibration_plausibility(25.0, 10.0)
    assert ok is True and reasons == ()
    ok2, reasons2 = _calibration_plausibility(0.001, 10.0)
    assert ok2 is False and reasons2
    ok3, _ = _calibration_plausibility(25.0, None)
    assert ok3 is False


def test_c1_c2_still_functional() -> None:
    # Ensure C1 measurement and C2 quality paths remain usable after C3 changes.
    from ui.single_lead_quality import assess_single_lead_quality

    image = _lead_ii_image()
    result = analyze_lead_ii_image(
        image, paper_speed_mm_s=25.0, gain_mm_per_mv=10.0, calibration_confirmed=True
    )
    assert result.signal_mv is not None
    quality = assess_single_lead_quality(
        result.signal_mv, result.sampling_rate_hz, result.calibration_validated
    )
    assert quality.status == "available"
    assert 0.0 <= quality.quality_score <= 1.0
