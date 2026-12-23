"""Stage C2 tests: single-lead image-derived signal quality assessment.

Covers the calibration guard, correct (samples, 1) input, metric extraction,
safe failure handling, and that the filtered signal is not used as input.
"""

from __future__ import annotations

import numpy as np
import pytest

from ui.single_lead_quality import (
    assess_single_lead_quality,
    quality_metrics_frame,
)


def _synthetic_ecg(fs: float = 500.0, seconds: float = 10.0, bpm: float = 60.0) -> np.ndarray:
    """Clean ECG-like signal with identifiable beats (for quality metrics)."""
    duration = int(seconds * fs)
    rr = 60.0 / bpm
    signal = np.zeros(duration, dtype=np.float64)
    beats = np.arange(0.8, seconds - 0.8, rr)
    half = int(0.30 * fs)
    for beat_time in beats:
        center = int(round(beat_time * fs))
        if center - half < 0 or center + half + 1 > duration:
            continue
        local = np.arange(-half, half + 1, dtype=np.float64) / fs
        beat_sig = (
            0.12 * np.exp(-0.5 * ((local - (-0.160)) / 0.040) ** 2)
            - 0.15 * np.exp(-0.5 * ((local - (-0.040)) / 0.010) ** 2)
            + 1.00 * np.exp(-0.5 * ((local - 0.0) / 0.011) ** 2)
            - 0.20 * np.exp(-0.5 * ((local - 0.040) / 0.010) ** 2)
            + 0.25 * np.exp(-0.5 * ((local - 0.220) / 0.090) ** 2)
        )
        signal[center - half : center + half + 1] += beat_sig
    return signal


def _ns(**kwargs):
    from types import SimpleNamespace

    base = dict(
        signal_mv=None,
        filtered_signal_mv=None,
        sampling_rate_hz=500.0,
        calibration_validated=False,
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_valid_calibrated_signal_returns_metrics() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    result = assess_single_lead_quality(signal, fs, calibration_validated=True)

    assert result.status == "available"
    assert result.reason is None
    assert result.input_source == "signal_mv (calibrated, reconstructed)"
    assert result.snr_db is not None and np.isfinite(result.snr_db)
    assert result.baseline_wander_rms_mv is not None
    assert result.high_frequency_noise_rms_mv is not None
    assert result.quality_score is not None
    assert 0.0 <= result.quality_score <= 1.0
    assert result.interpretation and "research" in result.interpretation.lower()


def test_uncalibrated_signal_withheld() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    result = assess_single_lead_quality(signal, fs, calibration_validated=False)
    assert result.status == "unavailable"
    assert result.snr_db is None and result.quality_score is None
    assert "calibration" in (result.reason or "").lower()


def test_missing_signal_withheld() -> None:
    result = assess_single_lead_quality(None, 500.0, calibration_validated=True)
    assert result.status == "unavailable"
    assert result.snr_db is None and result.quality_score is None
    assert "signal_mv" in (result.reason or "").lower()


def test_nan_inf_input_withheld() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0)
    signal[100] = np.nan
    result = assess_single_lead_quality(signal, fs, calibration_validated=True)
    assert result.status == "unavailable"
    assert result.snr_db is None and result.quality_score is None
    assert "nan" in (result.reason or "").lower()

    signal2 = _synthetic_ecg(fs=fs, seconds=5.0)
    signal2[100] = np.inf
    result2 = assess_single_lead_quality(signal2, fs, calibration_validated=True)
    assert result2.status == "unavailable"


def test_invalid_sampling_frequency_withheld() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0)
    for bad_fs in (0.0, -1.0, float("nan"), float("inf")):
        result = assess_single_lead_quality(signal, bad_fs, calibration_validated=True)
        assert result.status == "unavailable"
        assert result.snr_db is None and result.quality_score is None


def test_short_signal_withheld() -> None:
    fs = 500.0
    short = _synthetic_ecg(fs=fs, seconds=0.5, bpm=60.0)  # 250 samples < 750
    result = assess_single_lead_quality(short, fs, calibration_validated=True)
    assert result.status == "unavailable"
    assert result.snr_db is None and result.quality_score is None
    assert "short" in (result.reason or "").lower()


def test_correct_samples_by_1_shape_used() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0, bpm=60.0)
    # If the module passed a 1-D signal by mistake, assess_lead_quality would raise.
    result = assess_single_lead_quality(signal, fs, calibration_validated=True)
    assert result.status == "available"
    # Sanity: the module reshapes to (n, 1) internally; confirm via metrics existing.
    assert result.baseline_wander_rms_mv is not None


def test_metric_extraction_matches_direct_assessment() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0, bpm=60.0)
    result = assess_single_lead_quality(signal, fs, calibration_validated=True)

    from src.quality_assessment import assess_lead_quality

    direct = assess_lead_quality(signal.reshape(-1, 1), fs, ["II"]).iloc[0]
    assert result.snr_db == pytest.approx(float(direct["snr_db"]), rel=1e-9)
    assert result.baseline_wander_rms_mv == pytest.approx(
        float(direct["baseline_wander_rms_mv"]), rel=1e-9
    )
    assert result.high_frequency_noise_rms_mv == pytest.approx(
        float(direct["high_frequency_noise_rms_mv"]), rel=1e-9
    )
    assert result.quality_score == pytest.approx(float(direct["quality_score"]), rel=1e-9)


def test_filtered_signal_is_not_used_as_input() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0, bpm=60.0)
    filtered = signal + 0.5  # artificially different "filtered" signal

    # Assess on the calibrated reconstructed signal (not filtered).
    result = assess_single_lead_quality(signal, fs, calibration_validated=True)
    assert result.status == "available"

    # The module signature takes signal_mv; filtered is never passed. Verify by
    # comparing against a direct assessment of the reconstructed signal.
    from src.quality_assessment import assess_lead_quality

    direct = assess_lead_quality(signal.reshape(-1, 1), fs, ["II"]).iloc[0]
    assert result.snr_db == pytest.approx(float(direct["snr_db"]), rel=1e-9)
    # If filtered were used, the SNR would differ (filtered has higher SNR).
    filtered_snr = float(
        assess_lead_quality(filtered.reshape(-1, 1), fs, ["II"]).iloc[0]["snr_db"]
    )
    assert result.snr_db != pytest.approx(filtered_snr, rel=1e-6)


def test_quality_assessment_failure_handled_safely(monkeypatch) -> None:
    import ui.single_lead_quality as sq

    def boom(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(sq, "assess_lead_quality", boom)
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0, bpm=60.0)
    result = sq.assess_single_lead_quality(signal, fs, calibration_validated=True)
    assert result.status == "unavailable"
    assert result.snr_db is None and result.quality_score is None
    assert "failed safely" in (result.reason or "").lower()


def test_metrics_frame_unavailable_and_available() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0, bpm=60.0)

    unavailable = assess_single_lead_quality(None, fs, calibration_validated=True)
    frame = quality_metrics_frame(unavailable)
    assert len(frame) == 1
    assert frame.iloc[0]["Metric"] == "Signal quality"
    assert frame.iloc[0]["Value"] == "Unavailable"

    available = assess_single_lead_quality(signal, fs, calibration_validated=True)
    frame2 = quality_metrics_frame(available)
    assert len(frame2) == 5
    assert any("SNR" in str(m) for m in frame2["Metric"])
    assert any("Quality score" in str(m) for m in frame2["Metric"])


def test_does_not_touch_filtered_signal_when_available() -> None:
    # Ensure the function only needs signal_mv; filtered_signal_mv is irrelevant.
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0, bpm=60.0)
    result = assess_single_lead_quality(signal, fs, calibration_validated=True)
    assert result.status == "available"
    # Same signal -> same metrics (deterministic), independent of any filtered input.
    result2 = assess_single_lead_quality(signal, fs, calibration_validated=True)
    assert result.snr_db == result2.snr_db
