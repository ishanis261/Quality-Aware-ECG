"""Gap-aware, image-derived PQRST delineation and interval estimates.

The functions in this module consume individual M3 lead digitizations. They
never combine leads, fill missing samples, or feed image-derived samples to a
native ECG model. All returned interval values are research estimates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd

from deployment.inference_pipeline import MODEL_LEADS
from src.interval_extraction import add_research_measurements, calculate_per_beat_intervals, delineate_boundaries
from src.waveform_delineation import delineate_pqrst

IMAGE_DERIVED_PROVENANCE = "image_derived_waveform_estimate"
MINIMUM_EXTRACTION_CONFIDENCE = 0.55
MINIMUM_DELINEATION_RUN_SECONDS = 0.75
MINIMUM_RR_SECONDS = 0.30
MAXIMUM_RR_SECONDS = 2.00

LANDMARKS = (
    "p_onset",
    "p_peak",
    "p_offset",
    "q_peak",
    "r_peak",
    "s_peak",
    "qrs_onset",
    "qrs_offset",
    "st_start",
    "st_end",
    "t_onset",
    "t_peak",
    "t_offset",
)
INTERVALS = (
    "rr_interval_ms",
    "pr_interval_ms",
    "qrs_duration_ms",
    "qt_interval_ms",
    "qtc_bazett_ms",
    "qtc_fridericia_ms",
)


@dataclass(frozen=True)
class LeadDelineationInput:
    """One M3 lead and its own calibration and extraction metadata."""

    lead: str
    signal_mv: np.ndarray | None
    sampling_rate_hz: float | None
    pixels_per_mm: float | None
    paper_speed_mm_s: float | None
    gain_mm_per_mv: float | None
    calibration_confidence: float | None
    calibration_status: str
    calibration_confirmed: bool
    extraction_confidence: float | None
    processing_status: str
    pixel_coverage: float | None = None
    duration_seconds: float | None = None
    missing_segments_seconds: tuple[tuple[float, float], ...] = ()
    warning: str | None = None


@dataclass(frozen=True)
class BeatDelineation:
    """One beat, indexed in the original lead signal after gap processing."""

    lead: str
    beat_number: int
    segment_number: int
    sample_indices: Mapping[str, int | None]
    timestamps_seconds: Mapping[str, float | None]
    intervals_ms: Mapping[str, float | None]
    st_measurements_mv: Mapping[str, float | None]
    landmark_statuses: Mapping[str, str]
    measurement_statuses: Mapping[str, str]
    unavailable_reasons: Mapping[str, str]
    trace_extraction_confidence: float
    beat_status: str


@dataclass(frozen=True)
class LeadDelineationResult:
    """Per-lead delineation, measurements, calibration, and unavailable reason."""

    lead: str
    status: str
    reason: str | None
    provenance: str
    research_only: bool
    sampling_rate_hz: float | None
    duration_seconds: float | None
    sample_count: int | None
    calibration_status: str
    calibration_confirmed: bool
    pixels_per_mm: float | None
    paper_speed_mm_s: float | None
    gain_mm_per_mv: float | None
    calibration_confidence: float | None
    processing_status: str
    extraction_confidence: float | None
    pixel_coverage: float | None
    missing_segments_seconds: tuple[tuple[float, float], ...]
    beat_count: int
    summary_intervals_ms: Mapping[str, float | None]
    summary_st_measurements_mv: Mapping[str, float | None]
    measurement_counts: Mapping[str, int]
    beats: tuple[BeatDelineation, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class MultiLeadDelineationResult:
    """Canonical-order M4 results for the standard 12 ECG leads."""

    leads: tuple[LeadDelineationResult, ...]
    provenance: str = IMAGE_DERIVED_PROVENANCE
    research_only: bool = True

    @property
    def available_lead_count(self) -> int:
        return sum(lead.status != "unavailable" for lead in self.leads)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _finite_positive(value: Any) -> bool:
    number = _finite_number(value)
    return number is not None and number > 0.0


def _normalize_missing_segments(value: Any) -> tuple[tuple[tuple[float, float], ...], bool]:
    """Keep valid reported gaps and flag malformed metadata without raising."""
    if value is None:
        return (), False
    try:
        entries = tuple(value)
    except TypeError:
        return (), True

    normalized: list[tuple[float, float]] = []
    invalid_found = False
    for gap in entries:
        if isinstance(gap, (str, bytes)):
            invalid_found = True
            continue
        try:
            if len(gap) != 2:
                invalid_found = True
                continue
            start = _finite_number(gap[0])
            end = _finite_number(gap[1])
        except (TypeError, IndexError, KeyError):
            invalid_found = True
            continue
        if start is None or end is None or not 0.0 <= start < end:
            invalid_found = True
            continue
        normalized.append((start, end))
    return tuple(normalized), invalid_found


def _unavailable_result(
    item: LeadDelineationInput,
    reason: str,
    *,
    signal: np.ndarray | None = None,
    warnings_: Sequence[str] = (),
) -> LeadDelineationResult:
    missing_segments, _ = _normalize_missing_segments(item.missing_segments_seconds)
    try:
        sample_count = int(np.asarray(signal).size) if signal is not None else None
    except (TypeError, ValueError):
        sample_count = None
    return LeadDelineationResult(
        lead=item.lead,
        status="unavailable",
        reason=reason,
        provenance=IMAGE_DERIVED_PROVENANCE,
        research_only=True,
        sampling_rate_hz=item.sampling_rate_hz,
        duration_seconds=item.duration_seconds,
        sample_count=sample_count,
        calibration_status=item.calibration_status,
        calibration_confirmed=item.calibration_confirmed,
        pixels_per_mm=item.pixels_per_mm,
        paper_speed_mm_s=item.paper_speed_mm_s,
        gain_mm_per_mv=item.gain_mm_per_mv,
        calibration_confidence=item.calibration_confidence,
        processing_status=item.processing_status,
        extraction_confidence=_finite_number(item.extraction_confidence),
        pixel_coverage=item.pixel_coverage,
        missing_segments_seconds=missing_segments,
        beat_count=0,
        summary_intervals_ms={name: None for name in INTERVALS},
        summary_st_measurements_mv={"st_j60_mv": None, "st_j80_mv": None},
        measurement_counts={name: 0 for name in (*INTERVALS, "st_j60_mv", "st_j80_mv")},
        beats=(),
        warnings=tuple(([item.warning] if item.warning else []) + list(warnings_)),
    )


def _run_ranges(finite: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open sample ranges for contiguous finite runs."""
    if finite.size == 0 or not finite.any():
        return []
    starts = np.flatnonzero(finite & np.r_[True, ~finite[:-1]])
    ends = np.flatnonzero(finite & np.r_[~finite[1:], True]) + 1
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _beat_value(values: Sequence[Any] | None, index: int) -> int | None:
    if values is None or index >= len(values):
        return None
    value = values[index]
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return int(numeric) if np.isfinite(numeric) and numeric.is_integer() else None


def _window_fits(
    run_start: int,
    run_end: int,
    r_peak: int,
    fs: float,
    low_seconds: float,
    high_seconds: float,
) -> bool:
    low = int(round(r_peak + low_seconds * fs))
    high = int(round(r_peak + high_seconds * fs))
    return run_start <= low and high < run_end


def _clear_beat_value(values: list[int | None], index: int) -> None:
    if index < len(values):
        values[index] = None


def _mark_edge_truncated_landmarks(
    run_start: int,
    run_end: int,
    fs: float,
    r_peaks: Sequence[int],
    waves: dict[str, list[int | None]],
    boundaries: dict[str, list[int | None]],
) -> list[dict[str, str]]:
    """Withhold landmark groups when their search window touches a run edge."""
    reasons: list[dict[str, str]] = []
    for beat_index, r_peak in enumerate(r_peaks):
        beat_reasons: dict[str, str] = {}
        if not _window_fits(run_start, run_end, r_peak, fs, -0.38, -0.04):
            for name in ("P",):
                _clear_beat_value(waves[name], beat_index)
            for name in ("p_onset", "p_offset"):
                _clear_beat_value(boundaries[name], beat_index)
            beat_reasons["p_wave"] = "P-wave search window intersects a run edge or missing gap."

        if not _window_fits(run_start, run_end, r_peak, fs, -0.16, 0.22):
            for name in ("Q", "S"):
                _clear_beat_value(waves[name], beat_index)
            for name in ("qrs_onset", "qrs_offset"):
                _clear_beat_value(boundaries[name], beat_index)
            beat_reasons["qrs"] = "QRS search window intersects a run edge or missing gap."

        next_r = r_peaks[beat_index + 1] if beat_index + 1 < len(r_peaks) else None
        t_offset_high = 0.72
        t_onset_high = 0.45
        t_peak_high = 0.72
        if next_r is not None:
            rr_seconds = (next_r - r_peak) / fs
            t_offset_high = min(t_offset_high, 0.95 * rr_seconds)
            t_onset_high = min(t_onset_high, 0.80 * rr_seconds)
            t_peak_high = min(t_peak_high, 0.95 * rr_seconds)
        t_onset_ok = _window_fits(run_start, run_end, r_peak, fs, 0.04, t_onset_high)
        t_peak_ok = _window_fits(run_start, run_end, r_peak, fs, 0.10, t_peak_high)
        t_offset_ok = _window_fits(run_start, run_end, r_peak, fs, 0.10, t_offset_high)
        if not t_onset_ok:
            _clear_beat_value(boundaries["t_onset"], beat_index)
            beat_reasons["t_onset"] = "T-onset search window intersects a run edge or missing gap."
        if not t_peak_ok:
            _clear_beat_value(waves["T"], beat_index)
            beat_reasons["t_peak"] = "T-peak search window intersects a run edge or missing gap."
        if not t_offset_ok:
            _clear_beat_value(boundaries["t_offset"], beat_index)
            beat_reasons["t_offset"] = "T-offset search window intersects a run edge or missing gap."
        reasons.append(beat_reasons)
    return reasons


def _valid_sample(value: int | None, run_length: int) -> int | None:
    return value if value is not None and 0 <= value < run_length else None


def _make_beat(
    *,
    lead: str,
    beat_number: int,
    segment_number: int,
    run_start: int,
    fs: float,
    run_length: int,
    wave_values: Mapping[str, Sequence[Any] | None],
    boundaries: Mapping[str, Sequence[Any] | None],
    beat_index: int,
    interval_row: Mapping[str, Any],
    st_row: Mapping[str, Any] | None,
    edge_reasons: Mapping[str, str],
    trace_confidence: float,
) -> BeatDelineation:
    local: dict[str, int | None] = {
        "p_onset": _beat_value(boundaries.get("p_onset"), beat_index),
        "p_peak": _beat_value(wave_values.get("P"), beat_index),
        "p_offset": _beat_value(boundaries.get("p_offset"), beat_index),
        "q_peak": _beat_value(wave_values.get("Q"), beat_index),
        "r_peak": _beat_value(wave_values.get("R"), beat_index),
        "s_peak": _beat_value(wave_values.get("S"), beat_index),
        "qrs_onset": _beat_value(boundaries.get("qrs_onset"), beat_index),
        "qrs_offset": _beat_value(boundaries.get("qrs_offset"), beat_index),
        "t_onset": _beat_value(boundaries.get("t_onset"), beat_index),
        "t_peak": _beat_value(wave_values.get("T"), beat_index),
        "t_offset": _beat_value(boundaries.get("t_offset"), beat_index),
    }
    for name in tuple(local):
        local[name] = _valid_sample(local[name], run_length)

    invalid_landmark_reasons: dict[str, str] = {}

    def reject_landmarks(names: Sequence[str], reason: str) -> None:
        for name in names:
            if local[name] is not None:
                local[name] = None
                invalid_landmark_reasons[f"{name}_landmark"] = reason

    def reject_pair(left: str, right: str, invalid: bool, reason: str) -> None:
        if invalid:
            reject_landmarks((left, right), reason)

    # Check pairwise order even when a third landmark is missing. This keeps
    # an invalid proposal from being displayed as a valid partial wave.
    if local["p_onset"] is not None and local["p_peak"] is not None:
        reject_pair(
            "p_onset", "p_peak", local["p_onset"] >= local["p_peak"],
            "P onset must precede P peak.",
        )
    if local["p_peak"] is not None and local["p_offset"] is not None:
        reject_pair(
            "p_peak", "p_offset", local["p_peak"] >= local["p_offset"],
            "P peak must precede P offset.",
        )
    if local["p_onset"] is not None and local["p_offset"] is not None:
        reject_pair(
            "p_onset", "p_offset", local["p_onset"] >= local["p_offset"],
            "P onset must precede P offset.",
        )

    if local["qrs_onset"] is not None and local["r_peak"] is not None:
        if local["qrs_onset"] >= local["r_peak"]:
            reject_landmarks(("qrs_onset",), "QRS onset must precede the R peak.")
    if local["r_peak"] is not None and local["qrs_offset"] is not None:
        if local["r_peak"] > local["qrs_offset"]:
            reject_landmarks(("qrs_offset",), "QRS offset must follow the R peak.")
    if local["qrs_onset"] is not None and local["qrs_offset"] is not None:
        if local["qrs_onset"] >= local["qrs_offset"]:
            reject_landmarks(("qrs_onset", "qrs_offset"), "QRS onset must precede QRS offset.")
    if local["q_peak"] is not None and local["r_peak"] is not None:
        if local["q_peak"] >= local["r_peak"]:
            reject_landmarks(("q_peak",), "Q peak must precede the R peak.")
    if local["qrs_onset"] is not None and local["q_peak"] is not None:
        if local["q_peak"] < local["qrs_onset"]:
            reject_landmarks(("q_peak",), "Q peak must fall at or after QRS onset.")
    if local["r_peak"] is not None and local["s_peak"] is not None:
        if local["s_peak"] <= local["r_peak"]:
            reject_landmarks(("s_peak",), "S peak must follow the R peak.")
    if local["qrs_offset"] is not None and local["s_peak"] is not None:
        if local["s_peak"] > local["qrs_offset"]:
            reject_landmarks(("s_peak",), "S peak must fall at or before QRS offset.")
    if local["q_peak"] is not None and local["s_peak"] is not None:
        reject_pair(
            "q_peak", "s_peak", local["q_peak"] >= local["s_peak"],
            "Q peak must precede S peak.",
        )

    if local["t_onset"] is not None and local["t_peak"] is not None:
        reject_pair(
            "t_onset", "t_peak", local["t_onset"] >= local["t_peak"],
            "T onset must precede T peak.",
        )
    if local["t_peak"] is not None and local["t_offset"] is not None:
        reject_pair(
            "t_peak", "t_offset", local["t_peak"] >= local["t_offset"],
            "T peak must precede T offset.",
        )
    if local["t_onset"] is not None and local["t_offset"] is not None:
        reject_pair(
            "t_onset", "t_offset", local["t_onset"] >= local["t_offset"],
            "T onset must precede T offset.",
        )

    if local["p_peak"] is not None and local["qrs_onset"] is not None:
        if local["p_peak"] >= local["qrs_onset"]:
            reject_landmarks(("p_peak",), "P peak must precede QRS onset.")
    if local["p_offset"] is not None and local["qrs_onset"] is not None:
        if local["p_offset"] >= local["qrs_onset"]:
            reject_landmarks(("p_offset",), "P offset overlaps QRS onset.")
    if local["qrs_offset"] is not None and local["t_onset"] is not None:
        if local["qrs_offset"] >= local["t_onset"]:
            reject_landmarks(("t_onset",), "T onset must follow QRS offset (the J point).")
    if local["qrs_offset"] is not None and local["t_peak"] is not None:
        if local["qrs_offset"] >= local["t_peak"]:
            reject_landmarks(("t_peak",), "T peak must follow QRS offset (the J point).")
    if local["qrs_offset"] is not None and local["t_offset"] is not None:
        if local["qrs_offset"] >= local["t_offset"]:
            reject_landmarks(("t_offset",), "T offset must follow QRS offset (the J point).")
    local["st_start"] = local["qrs_offset"]
    local["st_end"] = local["t_onset"]

    indices = {
        name: (run_start + sample if sample is not None else None)
        for name, sample in local.items()
    }
    timestamps = {
        name: (sample / fs if sample is not None else None)
        for name, sample in indices.items()
    }
    landmark_statuses = {
        name: ("available" if sample is not None else "unavailable")
        for name, sample in indices.items()
    }

    def number(name: str) -> float | None:
        value = interval_row.get(name)
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    r = local["r_peak"]
    p_onset, p_peak, p_offset = local["p_onset"], local["p_peak"], local["p_offset"]
    qrs_onset, qrs_offset = local["qrs_onset"], local["qrs_offset"]
    t_onset, t_peak, t_offset = local["t_onset"], local["t_peak"], local["t_offset"]
    unavailable: dict[str, str] = {}
    unavailable.update(invalid_landmark_reasons)

    pr = number("pr_interval_ms")
    pr_status = str(interval_row.get("pr_status", "missing_boundary"))
    p_offset_overlaps_qrs = "p_offset_landmark" in invalid_landmark_reasons
    if not (pr_status == "valid" and pr is not None and 60.0 <= pr <= 500.0):
        unavailable["pr_interval_ms"] = (
            edge_reasons.get("p_wave")
            or (
                "P offset overlaps QRS onset."
                if p_offset_overlaps_qrs
                else "P onset and QRS onset are missing or out of order."
                if p_onset is None
                or qrs_onset is None
                or not (p_onset < qrs_onset < (r if r is not None else -1))
                else "PR interval failed landmark matching or plausibility checks."
            )
        )
        pr = None
        pr_status = "unavailable"
    elif p_offset_overlaps_qrs:
        unavailable["pr_interval_ms"] = "P offset overlaps QRS onset."
        pr = None
        pr_status = "unavailable"

    qrs = number("qrs_duration_ms")
    qrs_status = str(interval_row.get("qrs_status", "missing_boundary"))
    if not (
        qrs_status == "valid"
        and qrs is not None
        and 20.0 <= qrs <= 300.0
        and qrs_onset is not None
        and qrs_offset is not None
        and r is not None
        and qrs_onset < r <= qrs_offset
    ):
        unavailable["qrs_duration_ms"] = edge_reasons.get(
            "qrs", "QRS onset, R peak, and QRS offset are missing, out of order, or implausible."
        )
        qrs = None
        qrs_status = "unavailable"

    qt = number("qt_interval_ms")
    qt_status = str(interval_row.get("qt_status", "missing_boundary"))
    qt_ordered = (
        qrs_onset is not None
        and qrs_offset is not None
        and t_offset is not None
        and r is not None
        and qrs_onset < r <= qrs_offset < t_offset
        and (t_peak is None or qrs_offset < t_peak < t_offset)
        and (t_onset is None or qrs_offset < t_onset < t_offset)
    )
    if not (qt_status == "valid" and qt is not None and 100.0 <= qt <= 1000.0 and qt_ordered):
        unavailable["qt_interval_ms"] = edge_reasons.get(
            "t_offset", "QRS onset/offset, R peak, and T offset are missing, out of order, or implausible."
        )
        qt = None
        qt_status = "unavailable"

    rr = number("rr_interval_ms")
    rr_status = str(interval_row.get("rr_status", "no_following_r_peak"))
    valid_rr = (
        rr is not None
        and rr_status == "available"
        and MINIMUM_RR_SECONDS * 1000.0 <= rr <= MAXIMUM_RR_SECONDS * 1000.0
    )
    if not valid_rr:
        if rr_status == "no_following_r_peak":
            unavailable["rr_interval_ms"] = "No following R peak exists in this continuous run."
        elif rr is not None:
            unavailable["rr_interval_ms"] = (
                "RR interval is outside the supported 0.30 to 2.00 second range."
            )
        else:
            unavailable["rr_interval_ms"] = "Consecutive R-peak timing is unavailable or invalid."
        rr = None
        rr_status = "unavailable"

    qtc_bazett = number("qtc_bazett_ms") if qt is not None and valid_rr else None
    qtc_fridericia = number("qtc_fridericia_ms") if qt is not None and valid_rr else None
    qtc_statuses: dict[str, str] = {}
    for name, value in (
        ("qtc_bazett_ms", qtc_bazett),
        ("qtc_fridericia_ms", qtc_fridericia),
    ):
        if value is not None and not 100.0 <= value <= 1000.0:
            value = None
            if name == "qtc_bazett_ms":
                qtc_bazett = None
            else:
                qtc_fridericia = None
        qtc_statuses[name] = "valid" if value is not None else "unavailable"
        if value is None:
            if qt is None:
                qtc_reason = "QT is unavailable or failed interval validation."
            elif not valid_rr:
                qtc_reason = "A valid following R peak within this continuous run is unavailable."
            else:
                qtc_reason = (
                    f"{name.replace('_', ' ').upper()} failed its correction or plausibility check."
                )
            unavailable[name] = qtc_reason

    st_segment_valid = (
        qrs_offset is not None
        and t_onset is not None
        and qrs_offset < t_onset
        and (t_peak is None or t_onset <= t_peak)
        and (t_offset is None or t_onset < t_offset)
    )
    st_status = "valid" if st_segment_valid else "unavailable"
    if not st_segment_valid:
        unavailable["st_segment"] = edge_reasons.get(
            "t_onset", "QRS offset (J point) and T onset are missing or out of order."
        )

    st_j60 = None
    st_j80 = None
    st_j60_status = "unavailable"
    st_j80_status = "unavailable"
    if st_row is not None:
        for name, target in (("st_j60_mv", "j60"), ("st_j80_mv", "j80")):
            raw_value = st_row.get(name)
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                value = float("nan")
            delay_ms = 60.0 if target == "j60" else 80.0
            sample_position = (
                qrs_offset + delay_ms * fs / 1000.0
                if qrs_offset is not None
                else None
            )
            within_identified_st = (
                qrs is not None
                and qrs_offset is not None
                and t_onset is not None
                and qrs_offset < t_onset
                and sample_position is not None
                and sample_position < t_onset
            )
            if np.isfinite(value) and within_identified_st:
                if target == "j60":
                    st_j60, st_j60_status = value, "research_estimate"
                else:
                    st_j80, st_j80_status = value, "research_estimate"
            else:
                if t_onset is None:
                    unavailable[name] = "T onset is unavailable, so the ST measurement window cannot be confirmed."
                elif sample_position is not None and sample_position >= t_onset:
                    unavailable[name] = f"J+{int(delay_ms)} falls at or after T onset, outside the identified ST segment."
                else:
                    unavailable[name] = "QRS boundaries or the J+measurement sample window are unavailable."

    intervals: dict[str, float | None] = {
        "rr_interval_ms": rr,
        "pr_interval_ms": pr,
        "qrs_duration_ms": qrs,
        "qt_interval_ms": qt,
        "qtc_bazett_ms": qtc_bazett,
        "qtc_fridericia_ms": qtc_fridericia,
    }
    st_measurements = {"st_j60_mv": st_j60, "st_j80_mv": st_j80}
    statuses = {
        "rr_interval_ms": rr_status,
        "pr_interval_ms": pr_status,
        "qrs_duration_ms": qrs_status,
        "qt_interval_ms": qt_status,
        "qtc_bazett_ms": qtc_statuses["qtc_bazett_ms"],
        "qtc_fridericia_ms": qtc_statuses["qtc_fridericia_ms"],
        "st_segment": st_status,
        "st_j60_mv": st_j60_status,
        "st_j80_mv": st_j80_status,
    }
    available_measurements = sum(value is not None for value in intervals.values()) + sum(
        value is not None for value in st_measurements.values()
    )
    available_landmarks = sum(value is not None for value in indices.values())
    for name, sample in indices.items():
        if sample is not None:
            continue
        if name.startswith("p_"):
            reason_key = "p_wave"
        elif name in {"q_peak", "s_peak", "qrs_onset", "qrs_offset", "st_start"}:
            reason_key = "qrs"
        elif name in {"t_onset", "st_end"}:
            reason_key = "t_onset"
        elif name == "t_peak":
            reason_key = "t_peak"
        else:
            reason_key = "t_offset"
        unavailable[f"{name}_landmark"] = edge_reasons.get(
            reason_key, "The delineator did not return this landmark."
        )
    beat_status = "available" if available_measurements and not unavailable else "partial"
    if available_measurements == 0 and available_landmarks <= 1:
        beat_status = "unavailable"

    return BeatDelineation(
        lead=lead,
        beat_number=beat_number,
        segment_number=segment_number,
        sample_indices=indices,
        timestamps_seconds=timestamps,
        intervals_ms=intervals,
        st_measurements_mv=st_measurements,
        landmark_statuses=landmark_statuses,
        measurement_statuses=statuses,
        unavailable_reasons=unavailable,
        trace_extraction_confidence=float(trace_confidence),
        beat_status=beat_status,
    )


def delineate_lead(item: LeadDelineationInput) -> LeadDelineationResult:
    """Delineate one calibrated lead, processing finite runs independently."""
    reasons: list[str] = []
    extraction_confidence = _finite_number(item.extraction_confidence)
    if not isinstance(item.calibration_confirmed, (bool, np.bool_)) or not bool(
        item.calibration_confirmed
    ):
        reasons.append("Image calibration was not confirmed.")
    if item.calibration_status != "calibrated":
        reasons.append(f"Lead calibration status is '{item.calibration_status}', not calibrated.")
    for label, value in (
        ("pixels/mm", item.pixels_per_mm),
        ("paper speed", item.paper_speed_mm_s),
        ("voltage gain", item.gain_mm_per_mv),
        ("sampling rate", item.sampling_rate_hz),
    ):
        if not _finite_positive(value):
            reasons.append(f"Verified {label} metadata is missing or invalid.")
    if item.signal_mv is None:
        reasons.append("M3 did not provide a calibrated mV waveform for this lead.")
    if extraction_confidence is None:
        reasons.append("M3 extraction confidence is missing or invalid.")
    elif not 0.0 <= extraction_confidence <= 1.0:
        reasons.append("M3 extraction confidence is outside its valid 0 to 1 range.")
    elif extraction_confidence < MINIMUM_EXTRACTION_CONFIDENCE:
        reasons.append(
            f"M3 extraction confidence ({extraction_confidence:.3f}) is below {MINIMUM_EXTRACTION_CONFIDENCE:.2f}."
        )
    if item.processing_status not in {"success", "partial"}:
        reasons.append(f"M3 processing status '{item.processing_status}' is not eligible for delineation.")
    if reasons:
        if item.warning:
            reasons.append(f"M3 warning: {item.warning}")
        return _unavailable_result(item, " ".join(reasons), signal=item.signal_mv)

    assert item.signal_mv is not None and item.sampling_rate_hz is not None
    try:
        signal = np.asarray(item.signal_mv, dtype=np.float64).copy()
    except (TypeError, ValueError, OverflowError) as exc:
        return _unavailable_result(
            item,
            f"M3 waveform could not be converted to finite numeric samples: {exc}",
        )
    fs = float(item.sampling_rate_hz)
    if signal.ndim != 1 or signal.size == 0:
        return _unavailable_result(item, "M3 waveform is empty or not one-dimensional.", signal=signal)

    missing_segments, invalid_gap_metadata = _normalize_missing_segments(
        item.missing_segments_seconds
    )
    metadata_gap_warnings: list[str] = []
    if invalid_gap_metadata:
        metadata_gap_warnings.append("One or more invalid M3 missing-segment intervals were ignored.")
    for gap_start_seconds, gap_end_seconds in missing_segments:
        start_index = max(0, int(np.floor(gap_start_seconds * fs)))
        end_index = min(signal.size, int(np.ceil(gap_end_seconds * fs)))
        if end_index > start_index:
            # Metadata is authoritative when a trace sample was unexpectedly
            # finite inside an explicitly reported unobserved image region.
            signal[start_index:end_index] = np.nan

    ranges = _run_ranges(np.isfinite(signal))
    if not ranges:
        return _unavailable_result(item, "The waveform contains no finite samples.", signal=signal)

    beats: list[BeatDelineation] = []
    warning_messages: list[str] = list(metadata_gap_warnings)
    segment_number = 0
    beat_number = 0
    for run_start, run_end in ranges:
        run = signal[run_start:run_end]
        if run.size < int(np.ceil(MINIMUM_DELINEATION_RUN_SECONDS * fs)):
            warning_messages.append(
                f"Finite run {segment_number + 1} ({run.size} samples) is shorter than "
                f"{MINIMUM_DELINEATION_RUN_SECONDS:.2f} seconds; no landmarks were inferred."
            )
            continue
        segment_number += 1
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                waves = delineate_pqrst(run, fs)
                r_peaks = [int(value) for value in waves.get("R", []) if value is not None]
                if not r_peaks:
                    warning_messages.append(f"Finite run {segment_number} produced no R peaks.")
                    warning_messages.extend(str(message.message) for message in caught)
                    continue
                boundaries = delineate_boundaries(
                    run,
                    fs,
                    np.asarray(r_peaks, dtype=np.int64),
                    allow_prominence_fallback=False,
                )
                edge_reasons = _mark_edge_truncated_landmarks(
                    0,
                    run.size,
                    fs,
                    r_peaks,
                    waves,
                    boundaries,
                )
                warning_messages.extend(str(message.message) for message in caught)
        except Exception as exc:  # noqa: BLE001 - isolate failures to this finite run
            warning_messages.append(f"Finite run {segment_number} delineation failed: {exc}")
            continue

        try:
            p_matches = {
                r_peak: (
                    _beat_value(waves.get("P"), index),
                    "matched_to_r_peak"
                    if _beat_value(waves.get("P"), index) is not None
                    else "no_matched_p_peak",
                )
                for index, r_peak in enumerate(r_peaks)
            }
            interval_frame = calculate_per_beat_intervals(
                np.asarray(r_peaks, dtype=np.int64),
                boundaries,
                fs,
                lead_name=item.lead,
                p_peak_matches=p_matches,
            )
            research_input = pd.DataFrame(
                {
                    "r_peak_sample": r_peaks,
                    "p_peak_sample": [
                        _beat_value(waves.get("P"), index) for index in range(len(r_peaks))
                    ],
                    "qrs_onset_sample": boundaries["qrs_onset"],
                    "qrs_offset_sample": boundaries["qrs_offset"],
                }
            )
            delineation_rows = [
                {
                    "wave_name": wave_name,
                    "sample_index": sample,
                    "matched_r_peak_sample": r_peaks[index],
                }
                for wave_name in ("Q", "S", "T")
                for index in range(len(r_peaks))
                if (sample := _beat_value(waves.get(wave_name), index)) is not None
            ]
            research_frame = add_research_measurements(
                research_input,
                run,
                fs,
                pd.DataFrame(delineation_rows),
            )
            segment_beats: list[BeatDelineation] = []
            for beat_index, _r_peak in enumerate(r_peaks):
                interval_row = interval_frame.iloc[beat_index].to_dict()
                st_row = research_frame.iloc[beat_index].to_dict()
                segment_beats.append(
                    _make_beat(
                        lead=item.lead,
                        beat_number=beat_number + beat_index + 1,
                        segment_number=segment_number,
                        run_start=run_start,
                        fs=fs,
                        run_length=run.size,
                        wave_values=waves,
                        boundaries=boundaries,
                        beat_index=beat_index,
                        interval_row=interval_row,
                        st_row=st_row,
                        edge_reasons=edge_reasons[beat_index],
                        trace_confidence=extraction_confidence,
                    )
                )
            beats.extend(segment_beats)
            beat_number += len(segment_beats)
        except Exception as exc:  # noqa: BLE001 - report failed measurement work per run
            warning_messages.append(
                f"Finite run {segment_number} interval measurement failed: {exc}"
            )
            continue

    valid_intervals: dict[str, list[float]] = {name: [] for name in INTERVALS}
    valid_st_measurements: dict[str, list[float]] = {
        "st_j60_mv": [],
        "st_j80_mv": [],
    }
    measurement_counts = {name: 0 for name in (*INTERVALS, *valid_st_measurements)}
    for beat in beats:
        for name, value in beat.intervals_ms.items():
            if value is not None and np.isfinite(value):
                valid_intervals[name].append(float(value))
                measurement_counts[name] += 1
        for name in ("st_j60_mv", "st_j80_mv"):
            value = beat.st_measurements_mv.get(name)
            if value is not None and np.isfinite(value):
                valid_st_measurements[name].append(float(value))
                measurement_counts[name] += 1
    interval_summaries = {
        name: (float(np.median(values)) if values else None)
        for name, values in valid_intervals.items()
    }
    st_summaries = {
        name: (float(np.median(values)) if values else None)
        for name, values in valid_st_measurements.items()
    }
    # Preserve warnings from M3 even when delineation succeeds.
    if item.warning:
        warning_messages.insert(0, item.warning)
    status = "available" if beats else "unavailable"
    reason = None
    if not beats:
        reason = "No beat could be delineated in the available finite runs."
        if warning_messages:
            reason += " " + " ".join(warning_messages)
    elif not any(measurement_counts.values()):
        status = "partial"
        reason = "Landmarks were attempted, but no validated interval or ST estimate was available."

    return LeadDelineationResult(
        lead=item.lead,
        status=status,
        reason=reason,
        provenance=IMAGE_DERIVED_PROVENANCE,
        research_only=True,
        sampling_rate_hz=fs,
        duration_seconds=item.duration_seconds or (signal.size / fs),
        sample_count=int(signal.size),
        calibration_status=item.calibration_status,
        calibration_confirmed=item.calibration_confirmed,
        pixels_per_mm=item.pixels_per_mm,
        paper_speed_mm_s=item.paper_speed_mm_s,
        gain_mm_per_mv=item.gain_mm_per_mv,
        calibration_confidence=item.calibration_confidence,
        processing_status=item.processing_status,
        extraction_confidence=extraction_confidence,
        pixel_coverage=item.pixel_coverage,
        missing_segments_seconds=missing_segments,
        beat_count=len(beats),
        summary_intervals_ms=interval_summaries,
        summary_st_measurements_mv=st_summaries,
        measurement_counts=measurement_counts,
        beats=tuple(beats),
        warnings=tuple(dict.fromkeys(warning_messages)),
    )


def delineate_all_leads(
    inputs: Mapping[str, LeadDelineationInput],
) -> MultiLeadDelineationResult:
    """Run each supplied lead independently and preserve canonical 12-lead order."""
    results: list[LeadDelineationResult] = []
    for lead in MODEL_LEADS:
        item = inputs.get(lead)
        if item is not None and item.lead != lead:
            item = replace(
                item,
                lead=lead,
                processing_status="failed",
                warning=(
                    f"Digitization identity '{item.lead}' does not match canonical lead '{lead}'."
                ),
            )
        if item is None:
            item = LeadDelineationInput(
                lead=lead,
                signal_mv=None,
                sampling_rate_hz=None,
                pixels_per_mm=None,
                paper_speed_mm_s=None,
                gain_mm_per_mv=None,
                calibration_confidence=None,
                calibration_status="unavailable",
                calibration_confirmed=False,
                extraction_confidence=0.0,
                processing_status="failed",
                warning="M3 did not provide a digitization record for this lead.",
            )
        results.append(delineate_lead(item))
    return MultiLeadDelineationResult(leads=tuple(results))


def delineation_as_dict(result: MultiLeadDelineationResult) -> dict[str, Any]:
    """Return JSON-friendly per-lead and per-beat M4 results."""
    return {
        "provenance": result.provenance,
        "research_only": result.research_only,
        "available_lead_count": result.available_lead_count,
        "leads": [
            {
                "lead": lead.lead,
                "status": lead.status,
                "reason": lead.reason,
                "provenance": lead.provenance,
                "research_only": lead.research_only,
                "sampling_rate_hz": lead.sampling_rate_hz,
                "duration_seconds": lead.duration_seconds,
                "sample_count": lead.sample_count,
                "calibration": {
                    "status": lead.calibration_status,
                    "confirmed": lead.calibration_confirmed,
                    "pixels_per_mm": lead.pixels_per_mm,
                    "paper_speed_mm_s": lead.paper_speed_mm_s,
                    "gain_mm_per_mv": lead.gain_mm_per_mv,
                    "confidence": lead.calibration_confidence,
                },
                "digitization_status": lead.processing_status,
                "extraction_confidence": lead.extraction_confidence,
                "pixel_coverage": lead.pixel_coverage,
                "missing_segments_seconds": [list(gap) for gap in lead.missing_segments_seconds],
                "beat_count": lead.beat_count,
                "summary_intervals_ms": dict(lead.summary_intervals_ms),
                "summary_st_measurements_mv": dict(lead.summary_st_measurements_mv),
                "measurement_counts": dict(lead.measurement_counts),
                "warnings": list(lead.warnings),
                "beats": [
                    {
                        "lead": beat.lead,
                        "beat_number": beat.beat_number,
                        "segment_number": beat.segment_number,
                        "sample_indices": dict(beat.sample_indices),
                        "timestamps_seconds": dict(beat.timestamps_seconds),
                        "intervals_ms": dict(beat.intervals_ms),
                        "st_measurements_mv": dict(beat.st_measurements_mv),
                        "landmark_statuses": dict(beat.landmark_statuses),
                        "measurement_statuses": dict(beat.measurement_statuses),
                        "unavailable_reasons": dict(beat.unavailable_reasons),
                        "trace_extraction_confidence": beat.trace_extraction_confidence,
                        "beat_status": beat.beat_status,
                    }
                    for beat in lead.beats
                ],
            }
            for lead in result.leads
        ],
    }
