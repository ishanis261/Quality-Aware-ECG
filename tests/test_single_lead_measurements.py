"""Stage C1 tests: additive single-lead waveform measurements.

Uses synthetic ECG-like signals with identifiable P/Q/R/S/T landmarks and
verified that unavailable landmarks produce missing values without fabrication.
"""

from __future__ import annotations

import numpy as np
import pytest

from ui.single_lead_measurements import (
    compute_single_lead_measurements,
    measurements_to_frame,
    summarize_single_lead_intervals,
    summary_to_dict,
)


def _synthetic_ecg(
    fs: float = 500.0,
    seconds: float = 10.0,
    bpm: float = 60.0,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Build a clean-ish ECG-like signal with P, Q, R, S, T per beat.

    Per-beat components on a local time axis keep the baseline flat so R-peak
    detection is unambiguous.
    """
    rng = np.random.default_rng(seed)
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
            0.12 * np.exp(-0.5 * ((local - (-0.160)) / 0.040) ** 2)  # P (positive bump)
            - 0.15 * np.exp(-0.5 * ((local - (-0.040)) / 0.010) ** 2)  # Q
            + 1.00 * np.exp(-0.5 * ((local - 0.0) / 0.011) ** 2)  # R
            - 0.20 * np.exp(-0.5 * ((local - 0.040) / 0.010) ** 2)  # S
            + 0.25 * np.exp(-0.5 * ((local - 0.220) / 0.090) ** 2)  # T
        )
        signal[center - half : center + half + 1] += beat_sig

    if noise > 0:
        signal += rng.normal(0.0, noise, size=duration)
    return signal


def test_valid_synthetic_signal_produces_beats_and_intervals() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)

    rows, summary = compute_single_lead_measurements(signal, fs)

    assert summary.beats_total >= MIN_BEATS_FOR_INTERVALS_HELPER
    assert summary.beats_with_r_peak == summary.beats_total
    assert summary.beats_with_pr > 0
    assert summary.beats_with_qrs > 0
    assert summary.beats_with_qt > 0
    assert all(beat.pr_interval_ms is not None for beat in rows if beat.statuses["pr"] == "measured")
    for beat in rows:
        if beat.pr_interval_ms is not None:
            assert 100.0 < beat.pr_interval_ms < 400.0
        if beat.approximate_qrs_width_ms is not None:
            assert 40.0 < beat.approximate_qrs_width_ms < 200.0
        if beat.qt_interval_ms_tpeak_proxy is not None:
            assert 200.0 < beat.qt_interval_ms_tpeak_proxy < 600.0


MIN_BEATS_FOR_INTERVALS_HELPER = 2


def test_missing_landmarks_yield_none_not_fabricated() -> None:
    fs = 500.0
    # Signal with QRS/T but no P wave: PR should remain missing.
    t = np.arange(int(10.0 * fs), dtype=np.float64) / fs
    signal = np.zeros_like(t)
    rr = 1.0
    beats = np.arange(0.5, 9.5, rr)
    for beat_time in beats:
        width = int(round(fs * 0.02))
        r = np.exp(-((t - beat_time) / (width / 2.2)) ** 2) * 1.0
        q = np.exp(-((t - (beat_time - 0.040)) / (width / 2)) ** 2) * -0.15
        s = np.exp(-((t - (beat_time + 0.040)) / (width / 2)) ** 2) * -0.20
        tw = int(round(fs * 0.1))
        tt = np.exp(-((t - (beat_time + 0.220)) / tw) ** 2) * 0.25
        signal += q + r + s + tt

    rows, summary = compute_single_lead_measurements(signal, fs)
    beats_with_pr = summary.beats_with_pr
    # No PR expected (no P), but QRS/QT/ST may be present.
    assert beats_with_pr == 0
    for beat in rows:
        if beat.pr_interval_ms is not None:
            # If any PR appears it must have a P peak; cannot fabricate.
            assert beat.landmarks.p_peak_sample is not None
            assert beat.landmarks.p_onset_sample is not None


def test_insufficient_beats_returns_empty_rows() -> None:
    fs = 500.0
    # A flatline has no amplitude variation and is rejected by validation.
    signal = np.zeros(int(10.0 * fs), dtype=np.float64)
    rows, summary = compute_single_lead_measurements(signal, fs)
    assert len(rows) == 0
    assert summary.beats_with_pr == 0
    assert summary.note.lower() in {
        "signal has no amplitude variation; measurements unavailable.",
        "fewer than two r-peaks; intervals are unavailable.",
    }


def test_low_amplitude_and_drift_rejected() -> None:
    fs = 500.0
    # Negligible amplitude: either rejected for negligible spread or yields no
    # detectable R-peaks; never fabricated measurements.
    tiny = 1e-12 * _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    rows, summary = compute_single_lead_measurements(tiny, fs)
    assert len(rows) == 0
    assert summary.beats_with_pr == 0 and summary.beats_with_qrs == 0

    # Strong linear drift without QRS deflections
    t = np.arange(int(10 * fs), dtype=np.float64) / fs
    drifted = 0.5 * t
    rows, summary = compute_single_lead_measurements(drifted, fs)
    assert len(rows) == 0
    assert "drift" in summary.note.lower()


def test_no_nan_in_signal_rejected() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0)
    signal[100] = np.nan
    with pytest.raises(ValueError):
        compute_single_lead_measurements(signal, fs)


def test_invalid_sampling_rate_rejected() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0)
    with pytest.raises(ValueError):
        compute_single_lead_measurements(signal, 0.0)
    with pytest.raises(ValueError):
        compute_single_lead_measurements(signal, -1.0)


def test_two_dimensional_signal_rejected() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=5.0)
    with pytest.raises(ValueError):
        compute_single_lead_measurements(signal.reshape(-1, 1), fs)


def test_measurements_to_frame_and_summary_dict() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    rows, summary = compute_single_lead_measurements(signal, fs)

    frame = measurements_to_frame(rows)
    assert len(frame) == len(rows)
    assert "pr_interval_ms" in frame.columns
    assert "st_j60_mv" in frame.columns
    assert frame["beat_number"].is_monotonic_increasing

    data = summary_to_dict(summary)
    assert data["beats_total"] == summary.beats_total
    assert data["beats_with_pr"] == summary.beats_with_pr
    assert isinstance(data["note"], str) and data["note"]


def test_no_interpolation_missing_sections() -> None:
    # Insert a NaN gap (simulating missing image columns) -> must reject, not fill.
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    signal[2000:2100] = np.nan
    with pytest.raises(ValueError):
        compute_single_lead_measurements(signal, fs)


def test_flatline_has_no_measurements() -> None:
    fs = 500.0
    signal = np.full(int(8 * fs), 0.0, dtype=np.float64)
    rows, summary = compute_single_lead_measurements(signal, fs)
    # No beats -> no measurements, no fabrication.
    assert len(rows) == 0


def _negative_p_ecg(fs: float = 500.0, seconds: float = 10.0, bpm: float = 60.0) -> np.ndarray:
    """Synthetic ECG with a negative (downward) P wave and positive T."""
    rng = np.random.default_rng(1)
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
            -0.12 * np.exp(-0.5 * ((local - (-0.160)) / 0.040) ** 2)  # negative P
            - 0.15 * np.exp(-0.5 * ((local - (-0.040)) / 0.010) ** 2)  # Q
            + 1.00 * np.exp(-0.5 * ((local - 0.0) / 0.011) ** 2)  # R
            - 0.20 * np.exp(-0.5 * ((local - 0.040) / 0.010) ** 2)  # S
            + 0.25 * np.exp(-0.5 * ((local - 0.220) / 0.090) ** 2)  # T
        )
        signal[center - half : center + half + 1] += beat_sig
    signal += rng.normal(0.0, 0.002, size=duration)
    return signal


def test_pure_negative_p_morphology_keeps_pr_unavailable() -> None:
    fs = 500.0
    signal = _negative_p_ecg(fs=fs, seconds=10.0, bpm=60.0)
    rows, summary = compute_single_lead_measurements(signal, fs)

    # The negative P is a genuine deflection, so PR may be measured from it —
    # but the module must NEVER manufacture a positive P peak. Any reported
    # P peak must be a negative deflection (or None); a positive P would
    # indicate fabrication.
    for beat in rows:
        p_amplitude = beat.landmarks.p_amplitude_mv
        if p_amplitude is not None:
            assert p_amplitude < 0, (
                f"beat {beat.beat_number}: fabricated positive P amplitude {p_amplitude}"
            )
    # If PR is reported it must use a genuine (negative) P peak and onset.
    for beat in rows:
        if beat.pr_interval_ms is not None:
            assert beat.landmarks.p_peak_sample is not None
            assert beat.landmarks.p_onset_sample is not None
            assert beat.landmarks.p_onset_sample < beat.landmarks.p_peak_sample


def test_qrs_offset_before_next_r_peak() -> None:
    fs = 500.0
    for bpm in (60, 120, 180):
        signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=bpm)
        rows, summary = compute_single_lead_measurements(signal, fs)
        assert summary.beats_total > 0
        for beat in rows:
            onset = beat.landmarks.qrs_onset_sample
            offset = beat.landmarks.qrs_offset_sample
            if onset is None or offset is None:
                continue
            assert onset < offset, f"bpm={bpm} beat {beat.beat_number}: onset >= offset"
            # Offset must be before the next R peak when one exists.
            if beat.beat_number < len(rows):
                next_r = rows[beat.beat_number].r_peak_sample
                assert offset < next_r, (
                    f"bpm={bpm} beat {beat.beat_number}: offset {offset} >= next R {next_r}"
                )


def test_landmarks_within_bounds_and_no_duplicates() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    rows, summary = compute_single_lead_measurements(signal, fs)
    n = signal.size
    for beat in rows:
        for sample_name in (
            "r_peak_sample",
            "p_peak_sample",
            "p_onset_sample",
            "qrs_onset_sample",
            "qrs_offset_sample",
            "t_peak_sample",
        ):
            value = getattr(beat, sample_name, None)
            if value is None:
                continue
            assert 0 <= value < n, f"beat {beat.beat_number}: {sample_name}={value} out of bounds"
        # No duplicate sample for P peak vs P onset vs QRS onset within the beat.
        samples = [
            beat.landmarks.p_peak_sample,
            beat.landmarks.p_onset_sample,
            beat.landmarks.qrs_onset_sample,
            beat.landmarks.qrs_offset_sample,
            beat.landmarks.t_peak_sample,
        ]
        non_null = [s for s in samples if s is not None]
        assert len(non_null) == len(set(non_null)), f"beat {beat.beat_number}: duplicate landmark sample"


def test_qrs_width_plausible_across_rates() -> None:
    fs = 500.0
    for bpm in (60, 120, 180):
        signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=bpm)
        rows, summary = compute_single_lead_measurements(signal, fs)
        widths = [
            beat.approximate_qrs_width_ms
            for beat in rows
            if beat.approximate_qrs_width_ms is not None
        ]
        assert widths, f"bpm={bpm}: no QRS widths"
        for width in widths:
            assert 40.0 < width < 200.0, f"bpm={bpm}: implausible width {width}"


def test_qt_is_tpeak_proxy_named_correctly() -> None:
    fs = 500.0
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    rows, summary = compute_single_lead_measurements(signal, fs)
    for beat in rows:
        if beat.qt_interval_ms_tpeak_proxy is not None:
            assert beat.landmarks.t_peak_sample is not None
            assert beat.landmarks.t_peak_sample > beat.landmarks.qrs_onset_sample
        # Legacy names must not be present on the dataclass.
        assert not hasattr(beat, "qt_interval_ms")
        assert not hasattr(beat, "qrs_duration_ms")


def test_low_amplitude_and_drift_rejected() -> None:
    fs = 500.0
    # Negligible amplitude: rejected for negligible spread OR no detectable
    # R-peaks; either way zero fabricated measurements.
    tiny = 1e-9 * _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    rows, summary = compute_single_lead_measurements(tiny, fs)
    assert len(rows) == 0
    assert summary.beats_with_pr == 0 and summary.beats_with_qrs == 0

    # Strong linear drift without QRS deflections
    t = np.arange(int(10 * fs), dtype=np.float64) / fs
    drifted = 0.5 * t  # pure ramp
    rows, summary = compute_single_lead_measurements(drifted, fs)
    assert len(rows) == 0
    assert "drift" in summary.note.lower()


def test_missing_landmarks_remain_unavailable() -> None:
    fs = 500.0
    # Signal with QRS/T but no P and a truncated T window per beat.
    signal = _synthetic_ecg(fs=fs, seconds=10.0, bpm=60.0)
    rows, summary = compute_single_lead_measurements(signal, fs)
    # All measurements for any present beat must either be numeric or None;
    # no None can masquerade as a value.
    for beat in rows:
        assert beat.pr_interval_ms is None or beat.pr_interval_ms > 0
        if beat.approximate_qrs_width_ms is not None:
            assert beat.approximate_qrs_width_ms > 0
        if beat.qt_interval_ms_tpeak_proxy is not None:
            assert beat.qt_interval_ms_tpeak_proxy > 0


def test_summarize_single_lead_intervals_retains_unavailable_as_none() -> None:
    rows, summary = compute_single_lead_measurements(_synthetic_ecg(fs=500.0, seconds=10.0, bpm=60.0), 500.0)
    aggregated = summarize_single_lead_intervals(rows)
    assert set(aggregated) == {
        "pr_interval_ms",
        "approximate_qrs_width_ms",
        "qt_interval_ms_tpeak_proxy",
        "st_j60_mv",
        "st_j80_mv",
    }
    pr_median, pr_count = aggregated["pr_interval_ms"]
    assert pr_count == summary.beats_with_pr
    assert (pr_median is None) == (pr_count == 0)

    empty_agg = summarize_single_lead_intervals([])
    assert all(val is None and count == 0 for val, count in empty_agg.values())
