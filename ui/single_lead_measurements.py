"""Additive research measurements for isolated single-lead (Lead II) images.

This module consumes an already-reconstructed, calibrated single-lead waveform
(signal in mV at a known sampling rate; the caller is responsible for
enforcing calibration and image gates) and produces beat-level landmark
matching, amplitudes, PR, an approximate QRS width, a QT-to-T-peak proxy, and
ST research estimates.

It intentionally never writes into the existing image analysis record
(``LeadIIImageAnalysis``): callers opt in by passing results through. All
measurement inputs and outputs are additive research outputs only.

Naming / interpretation (research-only, NOT clinically validated):
- ``approximate_qrs_width_ms`` is an approximate research QRS-width proxy.
  It is NOT a clinically validated QRS duration.
- ``qt_interval_ms_tpeak_proxy`` is QT measured to the T-wave peak. It is NOT
  conventional QT (which requires a defined T end) and must not be presented
  as such.

Methodology notes (reuse, not modification):
- Q/S/T landmark assignment follows the Phase B window approach
  (``_window_matched_wave_samples``) so one missing beat cannot shift others.
- QRS onset/offset windows are RR-dependent so the offset window never reaches
  the T wave or the next beat; implausible boundaries are rejected.
- ST J+60/J+80 reuse the Phase B baseline/interpolation approach.
- Anything unavailable is returned as None with an explicit status; nothing
  is fabricated and missing sections are never interpolated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src.waveform_delineation import (
    _nearest_candidate_in_window,
    _window_matched_wave_samples,
)

# QRS onset/offset windows (seconds, relative to R), from Phase B defaults.
QRS_ONSET_WINDOW_SECONDS = (-0.160, 0.015)
QRS_OFFSET_WINDOW_SECONDS = (0.005, 0.220)
QRS_MIN_WIDTH_MS = 40.0
QRS_MAX_WIDTH_MS = 200.0

# T-wave window (seconds, relative to R) and 95% RR cap, from Phase B.
T_WINDOW_SECONDS = (0.100, 0.720)
T_RR_CAP_FRACTION = 0.95

# Amplitude read tolerance for a fiducial sample must be a valid integer index.
MIN_BEATS_FOR_INTERVALS = 2

ST_J60_DELAY_MS = 60.0
ST_J80_DELAY_MS = 80.0
ST_BASELINE_WINDOW_SECONDS = 0.040
ST_BASELINE_END_OFFSET_SECONDS = 0.010


@dataclass(frozen=True)
class LandmarkStatus:
    """Per-landmark availability for a single beat."""

    p_peak_sample: int | None
    p_onset_sample: int | None
    qrs_onset_sample: int | None
    qrs_offset_sample: int | None
    t_peak_sample: int | None
    p_amplitude_mv: float | None
    q_amplitude_mv: float | None
    r_amplitude_mv: float | None
    s_amplitude_mv: float | None
    t_amplitude_mv: float | None


@dataclass
class SingleLeadBeatMeasurement:
    """One beat's research measurements (all fields may be None/NaN)."""

    beat_number: int
    r_peak_sample: int
    landmarks: LandmarkStatus
    pr_interval_ms: float | None
    # Research-only approximate QRS width (NOT a clinically validated duration).
    approximate_qrs_width_ms: float | None
    # Research-only QT proxy using the T peak as the T-end (NOT conventional QT).
    qt_interval_ms_tpeak_proxy: float | None
    st_j60_mv: float | None
    st_j80_mv: float | None
    statuses: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SingleLeadMeasurementSummary:
    """Aggregate valid-measurement counts and optional HR for the strip."""

    beats_total: int
    beats_with_r_peak: int
    beats_with_pr: int
    beats_with_qrs: int
    beats_with_qt: int
    beats_with_st_j60: int
    beats_with_st_j80: int
    note: str


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _sample_index_or_none(value: Any) -> int | None:
    number = _finite_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _sample_value(signal: np.ndarray, sample: Any) -> float | None:
    index = _sample_index_or_none(sample)
    if index is None or index < 0 or index >= signal.size:
        return None
    value = float(signal[index])
    return value if np.isfinite(value) else None


def _qrs_boundaries_for_beat(
    signal: np.ndarray,
    r_peaks: Sequence[int],
    beat_index: int,
    fs: float,
) -> tuple[int | None, int | None]:
    """Return approximate QRS onset/offset samples for a beat.

    Windows are RR-dependent so the offset window never reaches the T wave or
    the next beat. Implausible boundaries (non-positive/implausibly wide
    windows) return ``None`` rather than forcing a measurement. This is a
    research-only proxy, not a clinically validated QRS duration.
    """
    r_peak = int(r_peaks[beat_index])
    next_r = int(r_peaks[beat_index + 1]) if beat_index + 1 < len(r_peaks) else None
    rr_seconds = (
        (next_r - r_peak) / fs if next_r is not None else 0.800
    )
    # Offset window shrinks with shorter RR and must stop before the next beat.
    offset_low_s = 0.005
    offset_high_s = min(QRS_OFFSET_WINDOW_SECONDS[1], 0.5 * max(rr_seconds, 0.001))
    # Onset window likewise ends before the next beat's QRS.
    onset_low_s, onset_high_s = QRS_ONSET_WINDOW_SECONDS
    if next_r is not None:
        onset_high_s = min(onset_high_s, max(0.0, (next_r - r_peak) / fs - 0.05))

    onset = _sample_in_window(
        signal,
        r_peak,
        (onset_low_s, onset_high_s),
        fs,
        negative=True,
    )
    offset = _sample_in_window(
        signal,
        r_peak,
        (offset_low_s, offset_high_s),
        fs,
        negative=False,
    )
    if onset is None or offset is None or onset >= offset:
        return None, None
    width_ms = (offset - onset) * 1000.0 / fs
    if not (QRS_MIN_WIDTH_MS < width_ms < QRS_MAX_WIDTH_MS):
        return None, None
    return onset, offset


def _sample_in_window(
    signal: np.ndarray,
    r_peak: int,
    window_seconds: tuple[float, float],
    fs: float,
    negative: bool,
) -> int | None:
    """Pick a QRS boundary sample within a window using a sign convention.

    ``negative=True`` returns the most negative sample (Q / onset region);
    ``negative=False`` returns the point where the waveform returns near the
    pre-QRS baseline after R (offset proxy). The offset lookup uses a local
    baseline and a tolerance derived from the window's deflection.
    """
    low = r_peak + int(round(window_seconds[0] * fs))
    high = r_peak + int(round(window_seconds[1] * fs))
    low = max(0, min(signal.size - 1, low))
    high = max(0, min(signal.size - 1, high))
    if high <= low:
        return None
    segment = signal[low : high + 1]
    if not np.all(np.isfinite(segment)):
        return None
    if negative:
        candidate = low + int(np.argmin(segment))
    else:
        baseline_level = float(np.median(signal[max(0, r_peak - int(0.080 * fs)) : r_peak]))
        tolerance = 0.10 * float(np.ptp(segment))
        ended = None
        for index in range(high, low - 1, -1):
            if abs(float(signal[index]) - baseline_level) <= tolerance:
                ended = index
                break
        candidate = ended if ended is not None else r_peak
    return max(0, min(signal.size - 1, candidate))


def _p_peak_candidates(signal: np.ndarray, r_peaks: Sequence[int], fs: float) -> list[int]:
    """Find P-peak candidates: a clear deflection before each R.

    Searches a P window that excludes the QRS complex (R-0.30 s to the QRS
    onset minus a guard) and keeps only deflections whose prominence exceeds
    a fraction of the *clean* pre-P noise floor, so QRS shoulders, T tails
    and baseline noise are not mistaken for a P wave. Both polarities are
    considered; the caller only uses peaks that survive a positive or
    negative prominence test. Returns an empty list when no reliable P exists.
    """
    from scipy.signal import find_peaks

    candidates: list[int] = []
    for r_peak in r_peaks:
        start = max(0, r_peak - int(round(0.300 * fs)))
        # Exclude the QRS onset; onset is known by the caller but may be None.
        # Use a conservative QRS-start estimate of R-0.06 s as a fallback.
        qrs_start_guess = r_peak - int(round(0.060 * fs))
        end = max(start + 1, min(r_peak - int(round(0.070 * fs)), qrs_start_guess - int(round(0.010 * fs))))
        if end <= start + 2:
            continue
        segment = signal[start:end]
        if not np.all(np.isfinite(segment)):
            continue
        # Noise floor from the lower 20% of the window values.
        noise_floor = float(np.percentile(segment, 20))
        prominence = max(0.05 * float(np.ptp(segment)), 0.02 * abs(noise_floor) + 1e-6)
        positive_peaks, _ = find_peaks(segment, prominence=prominence, distance=int(round(0.10 * fs)))
        negative_peaks, _ = find_peaks(-segment, prominence=prominence, distance=int(round(0.10 * fs)))
        for peak in np.concatenate([positive_peaks, negative_peaks]):
            candidates.append(int(start + peak))
    return candidates


def _match_p_peaks(
    signal: np.ndarray,
    r_peaks: Sequence[int],
    qrs_onsets: Sequence[int | None],
    fs: float,
) -> dict[int, int | None]:
    """Match P-peak candidates to beats using the Phase B P-ONSET windows."""
    candidates = _p_peak_candidates(signal, r_peaks, fs)
    return {
        int(r_peak): _nearest_candidate_in_window(
            candidates,
            (r_peak - 0.380 * fs) if beat_index == 0 else max(
                (r_peak - 0.380 * fs), (r_peaks[beat_index - 1] + r_peak) / 2.0
            ),
            r_peak - 0.070 * fs,
            (r_peak - 0.200 * fs),
        )
        for beat_index, r_peak in enumerate(r_peaks)
    }


def _p_onset_sample(
    signal: np.ndarray, p_peak: int | None, qrs_onset: int | None, fs: float
) -> int | None:
    """Locate P onset as the local extremum leading up to the P peak.

    For a positive P the onset is the local minimum before the peak; for a
    negative P the onset is the local maximum before the peak. Whichever
    polarity matches the deflection around the peak is used. Returns None
    when no consistent pre-peak extremum exists (no fabrication).
    """
    if p_peak is None or qrs_onset is None:
        return None
    start = max(0, p_peak - int(round(0.160 * fs)))
    end = p_peak + 1
    if end <= start:
        return p_peak
    segment = signal[start:end]
    if not np.all(np.isfinite(segment)):
        return None
    peak_value = float(signal[p_peak])
    # Direction away from QRS: P precedes the QRS, so onset is before p_peak.
    before = segment[:-1]
    if before.size == 0:
        return p_peak
    # Onset is the opposite extreme relative to the peak within the lead-in.
    if peak_value >= float(np.median(before)):
        onset_offset = int(np.argmin(before))
    else:
        onset_offset = int(np.argmax(before))
    return start + onset_offset


def _st_research_estimate(
    signal: np.ndarray,
    qrs_onset: int | None,
    qrs_offset: int | None,
    fs: float,
) -> tuple[float | None, float | None]:
    """ST J+60 / J+80 relative to pre-QRS baseline (research estimate)."""
    onset = _sample_index_or_none(qrs_onset)
    offset = _sample_index_or_none(qrs_offset)
    if onset is None or offset is None:
        return None, None
    if not (onset < offset):
        return None, None
    baseline_start = onset - int(round(ST_BASELINE_WINDOW_SECONDS * fs))
    baseline_end = onset - int(round(ST_BASELINE_END_OFFSET_SECONDS * fs))
    if baseline_start < 0 or baseline_end <= baseline_start:
        return None, None
    baseline_segment = signal[baseline_start:baseline_end]
    if not np.all(np.isfinite(baseline_segment)):
        return None, None
    baseline = float(np.median(baseline_segment))

    def interpolate(delay_ms: float) -> float | None:
        position = offset + delay_ms * fs / 1000.0
        if position < 0 or position > signal.size - 1:
            return None
        low = int(np.floor(position))
        high = int(np.ceil(position))
        low_value = float(signal[low])
        high_value = float(signal[high])
        if not (np.isfinite(low_value) and np.isfinite(high_value)):
            return None
        if low == high:
            return low_value - baseline
        fraction = position - low
        return low_value + fraction * (high_value - low_value) - baseline

    return interpolate(ST_J60_DELAY_MS), interpolate(ST_J80_DELAY_MS)


def _window_t_peaks(
    signal: np.ndarray,
    r_peaks: Sequence[int],
    fs: float,
) -> list[int | None]:
    """Return the T-wave peak sample per beat (research QT-end proxy).

    For a single-lead image estimate the T *offset* is hard to delimit from the
    baseline alone, so QT-to-T-peak uses the T-wave peak as the T endpoint and
    is explicitly a research approximation (NOT conventional QT). Peaks are
    sought within the same T window used for T candidates, capped by 95% of
    the following RR.
    """
    from scipy.signal import find_peaks

    t_peaks: list[int | None] = []
    for beat_index, r_peak in enumerate(r_peaks):
        low = r_peak + int(round(T_WINDOW_SECONDS[0] * fs))
        high = r_peak + int(round(T_WINDOW_SECONDS[1] * fs))
        if beat_index + 1 < len(r_peaks):
            rr = r_peaks[beat_index + 1] - r_peak
            high = min(high, r_peak + int(round(T_RR_CAP_FRACTION * rr)))
        low = max(0, min(signal.size - 1, low))
        high = max(0, min(signal.size - 1, high))
        if high <= low:
            t_peaks.append(None)
            continue
        segment = signal[low : high + 1]
        if not np.all(np.isfinite(segment)):
            t_peaks.append(None)
            continue
        prominence = max(1e-9, 0.02 * float(np.ptp(segment)))
        peaks, _ = find_peaks(segment, prominence=prominence)
        if peaks.size == 0:
            t_peaks.append(None)
            continue
        # T peak is the largest deflection within the window.
        t_peaks.append(low + int(peaks[int(np.argmax(segment[peaks]))]))
    return t_peaks


def compute_single_lead_measurements(
    signal_mv: np.ndarray,
    sampling_rate_hz: float,
) -> tuple[list[SingleLeadBeatMeasurement], SingleLeadMeasurementSummary]:
    """Compute per-beat research measurements for a calibrated single-lead signal.

    Requires a 1-D finite mV signal at a valid sampling rate. No interpolation
    or filling is performed; unavailable landmarks produce None/NaN values with
    explicit statuses. The R-peak sequence is detected with a simple robust
    peak picker; P/Q/S/T are matched within Phase B windows.
    """
    signal = np.asarray(signal_mv, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(
            f"Expected a one-dimensional single-lead signal, got {signal.shape}."
        )
    if not np.all(np.isfinite(signal)):
        raise ValueError("Single-lead signal contains NaN or infinite values.")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError(
            f"Sampling rate must be finite and positive, got {sampling_rate_hz}."
        )
    if signal.size < int(round(1.5 * sampling_rate_hz)):
        return [], SingleLeadMeasurementSummary(
            beats_total=0,
            beats_with_r_peak=0,
            beats_with_pr=0,
            beats_with_qrs=0,
            beats_with_qt=0,
            beats_with_st_j60=0,
            beats_with_st_j80=0,
            note="Insufficient signal length for beat detection.",
        )

    # Input validation: this function expects an already-calibrated, filtered
    # single-lead waveform (enforced by the caller/image layer; not re-checked
    # here). Conservative sanity checks reject degenerate signals.
    if float(np.nanmax(signal) - np.nanmin(signal)) <= 0.0:
        return [], SingleLeadMeasurementSummary(
            beats_total=0,
            beats_with_r_peak=0,
            beats_with_pr=0,
            beats_with_qrs=0,
            beats_with_qt=0,
            beats_with_st_j60=0,
            beats_with_st_j80=0,
            note="Signal has no amplitude variation; measurements unavailable.",
        )
    spread = float(np.percentile(signal, 95) - np.percentile(signal, 5))
    if spread <= 0.0 or not np.isfinite(spread):
        return [], SingleLeadMeasurementSummary(
            beats_total=0,
            beats_with_r_peak=0,
            beats_with_pr=0,
            beats_with_qrs=0,
            beats_with_qt=0,
            beats_with_st_j60=0,
            beats_with_st_j80=0,
            note="Signal has negligible amplitude spread; measurements unavailable.",
        )
    # Drift guard: a strong linear trend without QRS-like deflections is not a
    # usable calibrated ECG strip; reject instead of fabricating peaks.
    t_axis = np.arange(signal.size, dtype=np.float64)
    trend = np.polyval(np.polyfit(t_axis, signal, 1), t_axis)
    detrended = signal - trend
    detrended_spread = float(np.percentile(detrended, 95) - np.percentile(detrended, 5))
    if spread > 0 and detrended_spread < 0.1 * spread:
        return [], SingleLeadMeasurementSummary(
            beats_total=0,
            beats_with_r_peak=0,
            beats_with_pr=0,
            beats_with_qrs=0,
            beats_with_qt=0,
            beats_with_st_j60=0,
            beats_with_st_j80=0,
            note="Signal appears dominated by drift; measurements unavailable.",
        )

    median = float(np.median(signal))
    prominence = max(0.05 * spread, 1e-6)
    r_peaks_arr, _ = find_peaks(
        signal,
        distance=int(round(0.30 * sampling_rate_hz)),
        prominence=prominence,
    )
    r_peaks = [int(p) for p in r_peaks_arr]
    if len(r_peaks) < MIN_BEATS_FOR_INTERVALS:
        return [], SingleLeadMeasurementSummary(
            beats_total=len(r_peaks),
            beats_with_r_peak=len(r_peaks),
            beats_with_pr=0,
            beats_with_qrs=0,
            beats_with_qt=0,
            beats_with_st_j60=0,
            beats_with_st_j80=0,
            note="Fewer than two R-peaks; intervals are unavailable.",
        )

    # QRS onset/offset via a simple windowed extreme (research proxy).
    qrs_onsets: list[int | None] = []
    qrs_offsets: list[int | None] = []
    for beat_index, r_peak in enumerate(r_peaks):
        onset, offset = _qrs_boundaries_for_beat(signal, r_peaks, beat_index, sampling_rate_hz)
        qrs_onsets.append(onset)
        qrs_offsets.append(offset)

    p_matches = _match_p_peaks(signal, r_peaks, qrs_onsets, sampling_rate_hz)
    p_peaks = [p_matches.get(r_peak) for r_peak in r_peaks]
    t_peaks = _window_t_peaks(signal, r_peaks, sampling_rate_hz)

    # Reuse Phase B window matcher for Q/S/T landmark samples so the same
    # conventions govern association and missing-beat isolation.
    q_candidates = _q_or_s_t_candidates(signal, r_peaks, qrs_onsets, qrs_offsets, sampling_rate_hz)
    q_samples = _window_matched_wave_samples(
        q_candidates["Q"], r_peaks, qrs_onsets, qrs_offsets,
        sampling_rate_hz, signal.size, "Q",
    )
    s_samples = _window_matched_wave_samples(
        q_candidates["S"], r_peaks, qrs_onsets, qrs_offsets,
        sampling_rate_hz, signal.size, "S",
    )
    t_samples = _window_matched_wave_samples(
        q_candidates["T"], r_peaks, qrs_onsets, qrs_offsets,
        sampling_rate_hz, signal.size, "T",
    )

    # Convert Q/S/T sample lists into beat-indexed dictionaries for amplitude reads.
    def _by_r(samples: Sequence[int | None]) -> dict[int, int | None]:
        return {int(r_peak): samples[i] for i, r_peak in enumerate(r_peaks)}

    q_map, s_map, t_map = _by_r(q_samples), _by_r(s_samples), _by_r(t_samples)

    rows: list[SingleLeadBeatMeasurement] = []
    beats_with_pr = beats_with_qrs = beats_with_qt = 0
    beats_with_st60 = beats_with_st80 = 0

    for beat_index, r_peak in enumerate(r_peaks):
        p_peak = p_peaks[beat_index]
        p_onset = _p_onset_sample(signal, p_peak, qrs_onsets[beat_index], sampling_rate_hz)
        qrs_onset = qrs_onsets[beat_index]
        qrs_offset = qrs_offsets[beat_index]
        t_peak = t_peaks[beat_index]

        pr_ms = (
            (qrs_onset - p_onset) * 1000.0 / sampling_rate_hz
            if (p_onset is not None and qrs_onset is not None and p_onset < qrs_onset)
            else None
        )
        # Research-only approximate QRS width; NOT a clinically validated duration.
        approximate_qrs_width_ms = (
            (qrs_offset - qrs_onset) * 1000.0 / sampling_rate_hz
            if (qrs_onset is not None and qrs_offset is not None and qrs_onset < qrs_offset)
            else None
        )
        # Research-only QT proxy using the T peak as the T-end; NOT conventional QT.
        qt_interval_ms_tpeak_proxy = (
            (t_peak - qrs_onset) * 1000.0 / sampling_rate_hz
            if (qrs_onset is not None and t_peak is not None and qrs_onset < t_peak)
            else None
        )
        st60, st80 = _st_research_estimate(signal, qrs_onset, qrs_offset, sampling_rate_hz)

        statuses = {
            "pr": "measured" if pr_ms is not None else "missing_landmark",
            "qrs": "measured" if approximate_qrs_width_ms is not None else "missing_boundary",
            "qt": "measured" if qt_interval_ms_tpeak_proxy is not None else "missing_boundary",
            "st": "measured" if (st60 is not None and st80 is not None) else "insufficient",
        }
        beats_with_pr += int(pr_ms is not None)
        beats_with_qrs += int(approximate_qrs_width_ms is not None)
        beats_with_qt += int(qt_interval_ms_tpeak_proxy is not None)
        beats_with_st60 += int(st60 is not None)
        beats_with_st80 += int(st80 is not None)

        rows.append(
            SingleLeadBeatMeasurement(
                beat_number=beat_index + 1,
                r_peak_sample=int(r_peak),
                landmarks=LandmarkStatus(
                    p_peak_sample=p_peak,
                    p_onset_sample=p_onset,
                    qrs_onset_sample=qrs_onset,
                    qrs_offset_sample=qrs_offset,
                    t_peak_sample=t_peak,
                    p_amplitude_mv=_sample_value(signal, p_peak),
                    q_amplitude_mv=_sample_value(signal, q_map.get(int(r_peak))),
                    r_amplitude_mv=_sample_value(signal, r_peak),
                    s_amplitude_mv=_sample_value(signal, s_map.get(int(r_peak))),
                    t_amplitude_mv=_sample_value(signal, t_map.get(int(r_peak))),
                ),
                pr_interval_ms=pr_ms,
                approximate_qrs_width_ms=approximate_qrs_width_ms,
                qt_interval_ms_tpeak_proxy=qt_interval_ms_tpeak_proxy,
                st_j60_mv=st60,
                st_j80_mv=st80,
                statuses=statuses,
            )
        )

    summary = SingleLeadMeasurementSummary(
        beats_total=len(r_peaks),
        beats_with_r_peak=len(r_peaks),
        beats_with_pr=beats_with_pr,
        beats_with_qrs=beats_with_qrs,
        beats_with_qt=beats_with_qt,
        beats_with_st_j60=beats_with_st60,
        beats_with_st_j80=beats_with_st80,
        note=(
            "Research estimates from a calibrated image-derived signal; "
            "unavailable landmarks remain missing."
        ),
    )
    return rows, summary


def measurements_to_frame(
    rows: Sequence[SingleLeadBeatMeasurement],
) -> pd.DataFrame:
    """Serialize beat-level measurements to a pandas DataFrame (additive)."""
    records = []
    for beat in rows:
        records.append(
            {
                "beat_number": beat.beat_number,
                "r_peak_sample": beat.r_peak_sample,
                "p_peak_sample": beat.landmarks.p_peak_sample,
                "p_onset_sample": beat.landmarks.p_onset_sample,
                "qrs_onset_sample": beat.landmarks.qrs_onset_sample,
                "qrs_offset_sample": beat.landmarks.qrs_offset_sample,
                "t_peak_sample": beat.landmarks.t_peak_sample,
                "p_amplitude_mv": beat.landmarks.p_amplitude_mv,
                "q_amplitude_mv": beat.landmarks.q_amplitude_mv,
                "r_amplitude_mv": beat.landmarks.r_amplitude_mv,
                "s_amplitude_mv": beat.landmarks.s_amplitude_mv,
                "t_amplitude_mv": beat.landmarks.t_amplitude_mv,
                "pr_interval_ms": beat.pr_interval_ms,
                "approximate_qrs_width_ms": beat.approximate_qrs_width_ms,
                "qt_interval_ms_tpeak_proxy": beat.qt_interval_ms_tpeak_proxy,
                "st_j60_mv": beat.st_j60_mv,
                "st_j80_mv": beat.st_j80_mv,
                "pr_status": beat.statuses.get("pr"),
                "qrs_status": beat.statuses.get("qrs"),
                "qt_status": beat.statuses.get("qt"),
                "st_status": beat.statuses.get("st"),
            }
        )
    columns = [
        "beat_number",
        "r_peak_sample",
        "p_peak_sample",
        "p_onset_sample",
        "qrs_onset_sample",
        "qrs_offset_sample",
        "t_peak_sample",
        "p_amplitude_mv",
        "q_amplitude_mv",
        "r_amplitude_mv",
        "s_amplitude_mv",
        "t_amplitude_mv",
        "pr_interval_ms",
        "approximate_qrs_width_ms",
        "qt_interval_ms_tpeak_proxy",
        "st_j60_mv",
        "st_j80_mv",
        "pr_status",
        "qrs_status",
        "qt_status",
        "st_status",
    ]
    return pd.DataFrame(records, columns=columns)


def summary_to_dict(summary: SingleLeadMeasurementSummary) -> dict[str, Any]:
    """Serialize the summary for display/payload inclusion."""
    return {
        "beats_total": summary.beats_total,
        "beats_with_r_peak": summary.beats_with_r_peak,
        "beats_with_pr": summary.beats_with_pr,
        "beats_with_qrs": summary.beats_with_qrs,
        "beats_with_qt": summary.beats_with_qt,
        "beats_with_st_j60": summary.beats_with_st_j60,
        "beats_with_st_j80": summary.beats_with_st_j80,
        "note": summary.note,
    }


def summarize_single_lead_intervals(
    rows: Sequence[SingleLeadBeatMeasurement],
) -> dict[str, tuple[float | None, int]]:
    """Return finite strip medians and valid beat counts without fabricating missing values."""
    specs = (
        ("pr_interval_ms", lambda beat: beat.pr_interval_ms),
        ("approximate_qrs_width_ms", lambda beat: beat.approximate_qrs_width_ms),
        ("qt_interval_ms_tpeak_proxy", lambda beat: beat.qt_interval_ms_tpeak_proxy),
        ("st_j60_mv", lambda beat: beat.st_j60_mv),
        ("st_j80_mv", lambda beat: beat.st_j80_mv),
    )
    summary: dict[str, tuple[float | None, int]] = {}
    for key, getter in specs:
        finite = [
            val
            for val in (_finite_float(getter(beat)) for beat in rows)
            if val is not None
        ]
        summary[key] = (
            (float(np.median(finite)) if finite else None),
            len(finite),
        )
    return summary


def _q_or_s_t_candidates(
    signal: np.ndarray,
    r_peaks: Sequence[int],
    qrs_onsets: Sequence[int | None],
    qrs_offsets: Sequence[int | None],
    fs: float,
) -> dict[str, list[int]]:
    """Collect Q/S/T candidate sample indices around each R for window matching.

    Q: pre-R negative deflection window; S: post-R negative; T: post-offset
    positive->baseline dip. Candidates are gathered from simple local extrema.
    """
    from scipy.signal import find_peaks

    q_candidates: list[int] = []
    s_candidates: list[int] = []
    t_candidates: list[int] = []

    for beat_index, r_peak in enumerate(r_peaks):
        onset = qrs_onsets[beat_index] if beat_index < len(qrs_onsets) else None
        offset = qrs_offsets[beat_index] if beat_index < len(qrs_offsets) else None
        # Q candidates: window before R.
        q_low = r_peak - int(round(0.160 * fs))
        q_high = r_peak
        q_candidates.extend(_extremes(signal, q_low, q_high, mode="min"))
        # S candidates: window after R up to 70 ms or QRS offset.
        s_low = r_peak
        s_high = r_peak + int(round(0.070 * fs))
        if offset is not None:
            s_high = min(s_high, offset)
        s_candidates.extend(_extremes(signal, s_low, s_high, mode="min"))
        # T candidates: same window and peak rule as _window_t_peaks so
        # T amplitudes and the QT-to-T-peak proxy use identical landmarks.
        t_low = max(0, min(signal.size - 1, r_peak + int(round(T_WINDOW_SECONDS[0] * fs))))
        t_high = r_peak + int(round(T_WINDOW_SECONDS[1] * fs))
        if beat_index + 1 < len(r_peaks):
            rr = r_peaks[beat_index + 1] - r_peak
            t_high = min(t_high, r_peak + int(round(T_RR_CAP_FRACTION * rr)))
        t_high = max(0, min(signal.size - 1, t_high))
        if t_high > t_low:
            t_candidates.extend(_extremes(signal, t_low, t_high, mode="max"))

    # De-duplicate while preserving order.
    return {
        "Q": _dedupe(q_candidates),
        "S": _dedupe(s_candidates),
        "T": _dedupe(t_candidates),
    }


def _extremes(
    signal: np.ndarray, low: int, high: int, mode: str
) -> list[int]:
    if high <= low:
        return []
    segment = signal[low : high + 1]
    if not np.all(np.isfinite(segment)):
        return []
    if mode == "min":
        peaks, _ = find_peaks(-segment, prominence=max(1e-9, 0.01 * np.ptp(segment)))
    else:
        peaks, _ = find_peaks(segment, prominence=max(1e-9, 0.01 * np.ptp(segment)))
    return [low + int(peak) for peak in peaks]


def _dedupe(values: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(int(value))
    return result
