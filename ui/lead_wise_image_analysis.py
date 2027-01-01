"""Research-oriented per-lead waveform measurement analysis for calibrated ECG images.

Connects individually digitized lead traces from ``ECGImagePageProcessing`` to the
existing ``ui.single_lead_measurements`` and ``ui.single_lead_quality`` modules.

Strict safety boundaries:
- Never interpolates or fills across missing (NaN) waveform segments.
- Never runs on uncalibrated images or unconfirmed grids.
- Never modifies ``reconstruction.signal`` (which remains ``None`` for raster images).
- Never triggers or enables automated model inference on raster uploads.
- Keeps provenance explicitly tagged as ``image_derived_waveform_estimate``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from deployment.inference_pipeline import MODEL_LEADS
from src.multilead_delineation import (
    LeadDelineationInput,
    LeadDelineationResult,
    MultiLeadDelineationResult,
    delineate_all_leads,
    delineation_as_dict,
)
from ui.ecg_image_loader import ECGImagePageProcessing
from ui.single_lead_measurements import (
    SingleLeadBeatMeasurement,
    SingleLeadMeasurementSummary,
    compute_single_lead_measurements,
    measurements_to_frame,
    summarize_single_lead_intervals,
    summary_to_dict,
)
from ui.single_lead_quality import (
    SingleLeadQualityResult,
    assess_single_lead_quality,
)

IMAGE_DERIVED_PROVENANCE = "image_derived_waveform_estimate"
PRINTED_OCR_PROVENANCE = "printed_OCR_unverified"
NATIVE_DIGITAL_PROVENANCE = "native_digital_measurement"

DEFAULT_SAMPLING_RATE_HZ = 500.0
MIN_DURATION_SECONDS = 1.5
MIN_RR_SECONDS = 0.30  # 200 bpm upper bound
MAX_RR_SECONDS = 2.00  # 30 bpm lower bound

DISPLAY_LEAD_NAMES: dict[str, str] = {
    "I": "I",
    "II": "II",
    "III": "III",
    "AVR": "aVR",
    "AVL": "aVL",
    "AVF": "aVF",
    "V1": "V1",
    "V2": "V2",
    "V3": "V3",
    "V4": "V4",
    "V5": "V5",
    "V6": "V6",
}

LEAD_WISE_DISCLAIMER = (
    "Image-derived waveform measurements are research estimates obtained from a "
    "calibrated digitized ECG trace. They are not clinically validated diagnostic "
    "measurements and require expert review."
)


@dataclass(frozen=True)
class LeadWiseMeasurementResult:
    """Validated or withheld research measurements for a single ECG lead."""

    lead: str
    display_name: str
    digitization_status: str
    measurement_status: str  # "available" | "unavailable"
    reason: str | None
    provenance: str
    research_only: bool
    duration_seconds: float | None
    coverage: float | None
    missing_segments_seconds: tuple[tuple[float, float], ...]
    signal_mv: np.ndarray | None
    quality: SingleLeadQualityResult | None
    beat_count: int
    heart_rate_bpm: float | None
    rr_interval_ms: float | None
    pr_interval_ms: float | None
    qrs_duration_ms: float | None
    qt_tpeak_proxy_ms: float | None
    r_wave_amplitude_mv: float | None
    st_j60_mv: float | None
    st_j80_mv: float | None
    landmark_statuses: dict[str, dict[str, int]]
    beat_measurements: tuple[SingleLeadBeatMeasurement, ...]
    measurement_summary: SingleLeadMeasurementSummary | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LeadWiseImageAnalysis:
    """Collection of per-lead research results across all 12 standard leads."""

    leads: tuple[LeadWiseMeasurementResult, ...]
    sampling_rate_hz: float
    provenance: str = IMAGE_DERIVED_PROVENANCE
    research_only: bool = True
    disclaimer: str = LEAD_WISE_DISCLAIMER
    waveform_delineation: MultiLeadDelineationResult | None = None

    @property
    def valid_lead_count(self) -> int:
        return sum(1 for item in self.leads if item.measurement_status == "available")

    @property
    def digitized_lead_count(self) -> int:
        return sum(1 for item in self.leads if item.signal_mv is not None)


def _format_optional(value: float | None, unit: str, decimals: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "Unavailable"
    return f"{value:.{decimals}f} {unit}"


def _format_st(j60: float | None, j80: float | None) -> str:
    parts = []
    if j60 is not None and np.isfinite(j60):
        parts.append(f"J60: {j60:.3f} mV")
    if j80 is not None and np.isfinite(j80):
        parts.append(f"J80: {j80:.3f} mV")
    return " | ".join(parts) if parts else "Unavailable"


def _median_r_amplitude(
    beats: tuple[SingleLeadBeatMeasurement, ...],
) -> float | None:
    values = [
        float(beat.landmarks.r_amplitude_mv)
        for beat in beats
        if beat.landmarks.r_amplitude_mv is not None
        and np.isfinite(beat.landmarks.r_amplitude_mv)
    ]
    return float(np.median(values)) if values else None


def _landmark_status_counts(
    beats: tuple[SingleLeadBeatMeasurement, ...],
) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {
        key: {} for key in ("P", "Q", "R", "S", "T")
    }
    for beat in beats:
        lm = beat.landmarks
        mapping = {
            "P": (
                "available"
                if lm.p_peak_sample is not None and lm.p_amplitude_mv is not None
                else "unavailable"
            ),
            "Q": (
                "available"
                if lm.q_amplitude_mv is not None and np.isfinite(lm.q_amplitude_mv)
                else "unavailable"
            ),
            "R": (
                "available"
                if lm.r_amplitude_mv is not None and np.isfinite(lm.r_amplitude_mv)
                else "unavailable"
            ),
            "S": (
                "available"
                if lm.s_amplitude_mv is not None and np.isfinite(lm.s_amplitude_mv)
                else "unavailable"
            ),
            "T": (
                "available"
                if lm.t_peak_sample is not None and lm.t_amplitude_mv is not None
                else "unavailable"
            ),
        }
        for wave, status in mapping.items():
            counts[wave][status] = counts[wave].get(status, 0) + 1
    return counts


def _hr_and_rr_from_beats(
    beats: tuple[SingleLeadBeatMeasurement, ...],
    sampling_rate_hz: float,
) -> tuple[float | None, float | None, str | None]:
    r_peaks = sorted(
        int(beat.r_peak_sample)
        for beat in beats
        if beat.r_peak_sample is not None and beat.r_peak_sample >= 0
    )
    if len(r_peaks) < 2:
        return None, None, "Fewer than 2 R-peaks detected; HR and RR are unavailable."
    rr_seconds = np.diff(np.asarray(r_peaks, dtype=np.float64)) / sampling_rate_hz
    valid_rr = rr_seconds[
        np.isfinite(rr_seconds)
        & (rr_seconds >= MIN_RR_SECONDS)
        & (rr_seconds <= MAX_RR_SECONDS)
    ]
    if valid_rr.size == 0:
        return (
            None,
            None,
            "Detected R-R intervals fall outside the supported 30-200 bpm range.",
        )
    median_rr_s = float(np.median(valid_rr))
    if median_rr_s <= 0:
        return None, None, "Invalid median R-R interval."
    warning = None
    if valid_rr.size < rr_seconds.size:
        warning = (
            f"{rr_seconds.size - valid_rr.size} R-R interval(s) outside 30-200 bpm "
            "were excluded from median HR/RR."
        )
    return 60.0 / median_rr_s, median_rr_s * 1000.0, warning


def _unavailable_lead(
    lead: str,
    *,
    digitization_status: str,
    reason: str,
    duration_seconds: float | None = None,
    coverage: float | None = None,
    missing_segments: tuple[tuple[float, float], ...] = (),
    signal_mv: np.ndarray | None = None,
    warnings: tuple[str, ...] = (),
) -> LeadWiseMeasurementResult:
    return LeadWiseMeasurementResult(
        lead=lead,
        display_name=DISPLAY_LEAD_NAMES.get(lead, lead),
        digitization_status=digitization_status,
        measurement_status="unavailable",
        reason=reason,
        provenance=IMAGE_DERIVED_PROVENANCE,
        research_only=True,
        duration_seconds=duration_seconds,
        coverage=coverage,
        missing_segments_seconds=missing_segments,
        signal_mv=signal_mv,
        quality=None,
        beat_count=0,
        heart_rate_bpm=None,
        rr_interval_ms=None,
        pr_interval_ms=None,
        qrs_duration_ms=None,
        qt_tpeak_proxy_ms=None,
        r_wave_amplitude_mv=None,
        st_j60_mv=None,
        st_j80_mv=None,
        landmark_statuses={},
        beat_measurements=(),
        measurement_summary=None,
        warnings=warnings,
    )


def _image_level_block_reason(processing: ECGImagePageProcessing) -> str | None:
    ins = processing.inspection
    reasons: list[str] = []
    if not ins.grid_detected:
        reasons.append("ECG grid detection was not confirmed")
    if not ins.calibration_confirmed:
        reasons.append("physical calibration was not confirmed")
    if ins.pixels_per_mm is None or not np.isfinite(ins.pixels_per_mm) or ins.pixels_per_mm <= 0:
        reasons.append("pixels_per_mm is unavailable")
    if ins.paper_speed_mm_s is None or not np.isfinite(ins.paper_speed_mm_s) or ins.paper_speed_mm_s <= 0:
        reasons.append("paper speed was not verified")
    if ins.gain_mm_per_mv is None or not np.isfinite(ins.gain_mm_per_mv) or ins.gain_mm_per_mv <= 0:
        reasons.append("voltage gain was not verified")
    return "; ".join(reasons) + "." if reasons else None


def analyze_lead_wise_image_processing(
    processing: ECGImagePageProcessing,
    *,
    sampling_rate_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    minimum_duration_seconds: float = MIN_DURATION_SECONDS,
) -> LeadWiseImageAnalysis:
    """Compute strictly gated per-lead research measurements across all 12 leads.

    Reuses ``compute_single_lead_measurements``, ``summarize_single_lead_intervals``,
    and ``assess_single_lead_quality`` without modifying ``processing``.
    """
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError(f"sampling_rate_hz must be finite and positive, got {sampling_rate_hz}.")
    min_samples = int(round(max(minimum_duration_seconds, MIN_DURATION_SECONDS) * sampling_rate_hz))
    image_block = _image_level_block_reason(processing)
    recon = processing.reconstruction
    delineation_inputs: dict[str, LeadDelineationInput] = {}
    for lead in MODEL_LEADS:
        digitization = recon.lead_digitizations.get(lead)
        if digitization is None:
            continue
        region_lead = digitization.region.lead if digitization.region is not None else lead
        delineation_inputs[lead] = LeadDelineationInput(
            lead=lead,
            signal_mv=(
                np.asarray(digitization.signal_mv, dtype=np.float64)
                if digitization.signal_mv is not None
                else None
            ),
            sampling_rate_hz=digitization.sampling_rate_hz,
            pixels_per_mm=digitization.pixels_per_mm,
            paper_speed_mm_s=digitization.paper_speed_mm_s,
            gain_mm_per_mv=digitization.gain_mm_per_mv,
            calibration_confidence=digitization.calibration_confidence,
            calibration_status=digitization.calibration_status,
            calibration_confirmed=processing.inspection.calibration_confirmed,
            extraction_confidence=digitization.extraction_confidence,
            processing_status=(
                "failed" if region_lead != lead else digitization.processing_status
            ),
            pixel_coverage=digitization.pixel_coverage,
            duration_seconds=digitization.duration_seconds,
            missing_segments_seconds=digitization.missing_segments_seconds,
            warning=(
                f"M3 digitization lead identity '{region_lead}' does not match '{lead}'."
                if region_lead != lead
                else digitization.warning
            ),
        )
    waveform_delineation = delineate_all_leads(delineation_inputs)
    results: list[LeadWiseMeasurementResult] = []

    for lead in MODEL_LEADS:
        raw_waveform = recon.lead_waveforms.get(lead)
        duration = recon.lead_durations.get(lead)
        coverage = recon.lead_trace_confidences.get(lead)
        missing_segments = tuple(recon.lead_missing_segments.get(lead, ()))
        lead_warning = recon.lead_digitization_warnings.get(lead)
        warnings = (lead_warning,) if lead_warning else ()

        # Preserve digitized signal array verbatim (including any NaN gaps).
        signal_copy = (
            np.asarray(raw_waveform, dtype=np.float64).copy()
            if raw_waveform is not None
            else None
        )
        if signal_copy is None:
            reason = (
                lead_warning
                or image_block
                or f"Lead {DISPLAY_LEAD_NAMES.get(lead, lead)} was not digitized."
            )
            results.append(
                _unavailable_lead(
                    lead,
                    digitization_status="Not digitized",
                    reason=reason,
                    duration_seconds=duration,
                    coverage=coverage,
                    missing_segments=missing_segments,
                    warnings=warnings,
                )
            )
            continue

        if image_block is not None:
            results.append(
                _unavailable_lead(
                    lead,
                    digitization_status="Digitized (unvalidated scale)",
                    reason=f"Measurement withheld: {image_block}",
                    duration_seconds=duration,
                    coverage=coverage,
                    missing_segments=missing_segments,
                    signal_mv=signal_copy,
                    warnings=warnings,
                )
            )
            continue

        if signal_copy.ndim != 1 or signal_copy.size == 0:
            results.append(
                _unavailable_lead(
                    lead,
                    digitization_status="Invalid trace shape",
                    reason="Digitized trace is empty or not one-dimensional.",
                    duration_seconds=duration,
                    coverage=coverage,
                    missing_segments=missing_segments,
                    signal_mv=signal_copy,
                    warnings=warnings,
                )
            )
            continue

        non_finite_count = int((~np.isfinite(signal_copy)).sum())
        if non_finite_count > 0 or missing_segments:
            gap_count = len(missing_segments) if missing_segments else non_finite_count
            results.append(
                _unavailable_lead(
                    lead,
                    digitization_status="Digitized with missing gap(s)",
                    reason=(
                        f"Signal contains {gap_count} missing waveform gap(s) "
                        f"({non_finite_count} non-finite sample(s) preserved as NaN, "
                        "no interpolation); measurements withheld."
                    ),
                    duration_seconds=duration,
                    coverage=coverage,
                    missing_segments=missing_segments,
                    signal_mv=signal_copy,
                    warnings=warnings,
                )
            )
            continue

        effective_duration = float(signal_copy.size / sampling_rate_hz)
        if signal_copy.size < min_samples:
            results.append(
                _unavailable_lead(
                    lead,
                    digitization_status="Digitized (short strip)",
                    reason=(
                        f"Strip duration ({effective_duration:.2f} s, {signal_copy.size} samples) "
                        f"is shorter than the required {max(minimum_duration_seconds, MIN_DURATION_SECONDS):.2f} s "
                        f"({min_samples} samples); measurements withheld."
                    ),
                    duration_seconds=effective_duration,
                    coverage=coverage,
                    missing_segments=missing_segments,
                    signal_mv=signal_copy,
                    warnings=warnings,
                )
            )
            continue

        # Reuse existing single-lead quality assessment (calibrated finite signal only).
        quality = assess_single_lead_quality(
            signal_copy,
            float(sampling_rate_hz),
            calibration_validated=True,
        )

        # Reuse existing single-lead beat/interval extraction.
        try:
            beats_list, summary = compute_single_lead_measurements(
                signal_copy,
                float(sampling_rate_hz),
            )
        except ValueError as exc:
            results.append(
                _unavailable_lead(
                    lead,
                    digitization_status="Digitized",
                    reason=f"Measurement extraction rejected signal: {exc}",
                    duration_seconds=effective_duration,
                    coverage=coverage,
                    missing_segments=missing_segments,
                    signal_mv=signal_copy,
                    warnings=warnings,
                )
            )
            continue

        beats = tuple(beats_list)
        if not beats:
            results.append(
                LeadWiseMeasurementResult(
                    lead=lead,
                    display_name=DISPLAY_LEAD_NAMES.get(lead, lead),
                    digitization_status="Digitized",
                    measurement_status="unavailable",
                    reason=summary.note or "No valid beats detected in this lead strip.",
                    provenance=IMAGE_DERIVED_PROVENANCE,
                    research_only=True,
                    duration_seconds=effective_duration,
                    coverage=coverage,
                    missing_segments_seconds=missing_segments,
                    signal_mv=signal_copy,
                    quality=quality,
                    beat_count=0,
                    heart_rate_bpm=None,
                    rr_interval_ms=None,
                    pr_interval_ms=None,
                    qrs_duration_ms=None,
                    qt_tpeak_proxy_ms=None,
                    r_wave_amplitude_mv=None,
                    st_j60_mv=None,
                    st_j80_mv=None,
                    landmark_statuses={},
                    beat_measurements=(),
                    measurement_summary=summary,
                    warnings=warnings,
                )
            )
            continue

        interval_medians = summarize_single_lead_intervals(beats)
        hr_bpm, rr_ms, rr_warning = _hr_and_rr_from_beats(beats, float(sampling_rate_hz))
        lead_warnings = warnings + ((rr_warning,) if rr_warning else ())
        pr_ms = interval_medians["pr_interval_ms"][0]
        qrs_ms = interval_medians["approximate_qrs_width_ms"][0]
        qt_ms = interval_medians["qt_interval_ms_tpeak_proxy"][0]
        st_j60 = interval_medians["st_j60_mv"][0]
        st_j80 = interval_medians["st_j80_mv"][0]
        r_amp = _median_r_amplitude(beats)

        has_any_metric = any(
            val is not None and np.isfinite(val)
            for val in (hr_bpm, rr_ms, pr_ms, qrs_ms, qt_ms, r_amp, st_j60, st_j80)
        )
        reason = None if has_any_metric else (summary.note or "No supported intervals detected.")
        results.append(
            LeadWiseMeasurementResult(
                lead=lead,
                display_name=DISPLAY_LEAD_NAMES.get(lead, lead),
                digitization_status="Digitized",
                measurement_status="available" if has_any_metric else "unavailable",
                reason=reason,
                provenance=IMAGE_DERIVED_PROVENANCE,
                research_only=True,
                duration_seconds=effective_duration,
                coverage=coverage,
                missing_segments_seconds=missing_segments,
                signal_mv=signal_copy,
                quality=quality,
                beat_count=len(beats),
                heart_rate_bpm=hr_bpm,
                rr_interval_ms=rr_ms,
                pr_interval_ms=pr_ms,
                qrs_duration_ms=qrs_ms,
                qt_tpeak_proxy_ms=qt_ms,
                r_wave_amplitude_mv=r_amp,
                st_j60_mv=st_j60,
                st_j80_mv=st_j80,
                landmark_statuses=_landmark_status_counts(beats),
                beat_measurements=beats,
                measurement_summary=summary,
                warnings=lead_warnings,
            )
        )

    return LeadWiseImageAnalysis(
        leads=tuple(results),
        sampling_rate_hz=float(sampling_rate_hz),
        waveform_delineation=waveform_delineation,
    )


def lead_wise_table_frame(analysis: LeadWiseImageAnalysis) -> pd.DataFrame:
    """Build the 12-row display DataFrame for the ECG Analysis page."""
    rows = []
    for item in analysis.leads:
        if item.quality is not None and item.quality.status == "available" and item.quality.quality_score is not None:
            quality_text = f"{item.quality.quality_score:.2f} ({item.quality.interpretation})"
        elif item.quality is not None and item.quality.reason:
            quality_text = "Unavailable"
        else:
            quality_text = "Unavailable"
        rows.append(
            {
                "Lead": item.display_name,
                "Digitization status": item.digitization_status,
                "Signal quality": quality_text,
                "Available beat count": item.beat_count if item.measurement_status == "available" else 0,
                "Heart rate": _format_optional(item.heart_rate_bpm, "bpm", 1),
                "RR interval": _format_optional(item.rr_interval_ms, "ms", 1),
                "PR interval": _format_optional(item.pr_interval_ms, "ms", 1),
                "QRS duration": _format_optional(item.qrs_duration_ms, "ms", 1),
                "QT estimate": _format_optional(item.qt_tpeak_proxy_ms, "ms", 1),
                "R-wave amplitude": _format_optional(item.r_wave_amplitude_mv, "mV", 3),
                "ST measurements": _format_st(item.st_j60_mv, item.st_j80_mv),
                "Measurement status": (
                    "Available (research estimate)"
                    if item.measurement_status == "available"
                    else f"Unavailable — {item.reason or 'Insufficient validated trace'}"
                ),
            }
        )
    return pd.DataFrame(rows)


def lead_wise_beat_frame(item: LeadWiseMeasurementResult) -> pd.DataFrame:
    """Expose per-beat measurements using the existing serializer."""
    return measurements_to_frame(item.beat_measurements)


def m4_delineation_table_frame(
    result: MultiLeadDelineationResult | None,
) -> pd.DataFrame:
    """Build the canonical 12-row M4 summary table."""
    if result is None:
        return pd.DataFrame()

    def display_value(value: Any) -> Any:
        if value is None:
            return "Unavailable"
        try:
            return value if np.isfinite(float(value)) else "Unavailable"
        except (TypeError, ValueError, OverflowError):
            return "Unavailable"

    rows = []
    for item in result.leads:
        values = item.summary_intervals_ms
        st_values = item.summary_st_measurements_mv
        counts = item.measurement_counts
        rows.append(
            {
                "Lead": DISPLAY_LEAD_NAMES.get(item.lead, item.lead),
                "Status": item.status,
                "Calibration": item.calibration_status,
                "Sampling rate (Hz)": display_value(item.sampling_rate_hz),
                "Trace confidence": display_value(item.extraction_confidence),
                "Beats": item.beat_count,
                "PR median (ms)": display_value(values.get("pr_interval_ms")),
                "QRS median (ms)": display_value(values.get("qrs_duration_ms")),
                "QT median (ms)": display_value(values.get("qt_interval_ms")),
                "QTc Bazett median (ms)": display_value(values.get("qtc_bazett_ms")),
                "QTc Fridericia median (ms)": display_value(values.get("qtc_fridericia_ms")),
                "ST J+60 median (mV, research estimate)": display_value(
                    st_values.get("st_j60_mv")
                ),
                "ST J+80 median (mV, research estimate)": display_value(
                    st_values.get("st_j80_mv")
                ),
                "J+60 estimate count": counts.get("st_j60_mv", 0),
                "J+80 estimate count": counts.get("st_j80_mv", 0),
                "Unavailable reason": item.reason,
            }
        )
    return pd.DataFrame(rows)


def m4_delineation_beat_frame(item: LeadDelineationResult) -> pd.DataFrame:
    """Expose original sample indices, times, interval statuses, and reasons."""
    rows = []

    def display_value(value: Any) -> Any:
        if value is None:
            return "Unavailable"
        try:
            return value if np.isfinite(float(value)) else "Unavailable"
        except (TypeError, ValueError, OverflowError):
            return "Unavailable"

    landmark_labels = (
        ("p_onset", "P onset"),
        ("p_peak", "P peak"),
        ("p_offset", "P offset"),
        ("q_peak", "Q peak"),
        ("r_peak", "R peak"),
        ("s_peak", "S peak"),
        ("qrs_onset", "QRS onset"),
        ("qrs_offset", "QRS offset / J"),
        ("st_start", "ST start (J)"),
        ("st_end", "ST end (T onset)"),
        ("t_onset", "T onset"),
        ("t_peak", "T peak"),
        ("t_offset", "T offset"),
    )
    for beat in item.beats:
        row: dict[str, Any] = {
            "Beat": beat.beat_number,
            "Finite run": beat.segment_number,
            "Beat status": beat.beat_status,
            "Trace confidence": beat.trace_extraction_confidence,
        }
        for key, label in landmark_labels:
            row[f"{label} sample"] = display_value(beat.sample_indices.get(key))
            row[f"{label} time (s)"] = display_value(beat.timestamps_seconds.get(key))
        for key in (
            "pr_interval_ms",
            "qrs_duration_ms",
            "qt_interval_ms",
            "qtc_bazett_ms",
            "qtc_fridericia_ms",
            "rr_interval_ms",
        ):
            row[key.replace("_", " ")] = display_value(beat.intervals_ms.get(key))
            row[f"{key.replace('_', ' ')} status"] = beat.measurement_statuses.get(key)
        row["ST J+60 (mV, research estimate)"] = display_value(
            beat.st_measurements_mv.get("st_j60_mv")
        )
        row["ST J+80 (mV, research estimate)"] = display_value(
            beat.st_measurements_mv.get("st_j80_mv")
        )
        row["ST segment status"] = beat.measurement_statuses.get("st_segment")
        row["Unavailable reasons"] = "; ".join(
            f"{name}: {reason}" for name, reason in beat.unavailable_reasons.items()
        )
        rows.append(row)
    return pd.DataFrame(rows)


def lead_wise_analysis_as_dict(analysis: LeadWiseImageAnalysis) -> dict[str, Any]:
    """Serialize lead-wise analysis with explicit provenance for audit/reports."""
    return {
        "provenance": analysis.provenance,
        "research_only": analysis.research_only,
        "disclaimer": analysis.disclaimer,
        "sampling_rate_hz": analysis.sampling_rate_hz,
        "valid_lead_count": analysis.valid_lead_count,
        "digitized_lead_count": analysis.digitized_lead_count,
        "waveform_delineation": (
            delineation_as_dict(analysis.waveform_delineation)
            if analysis.waveform_delineation is not None
            else None
        ),
        "leads": [
            {
                "lead": item.display_name,
                "canonical_lead": item.lead,
                "digitization_status": item.digitization_status,
                "measurement_status": item.measurement_status,
                "reason": item.reason,
                "provenance": item.provenance,
                "research_only": item.research_only,
                "duration_seconds": item.duration_seconds,
                "coverage": item.coverage,
                "missing_segments_seconds": [
                    [float(a), float(b)] for a, b in item.missing_segments_seconds
                ],
                "quality": (
                    {
                        "status": item.quality.status,
                        "snr_db": item.quality.snr_db,
                        "baseline_wander_rms_mv": item.quality.baseline_wander_rms_mv,
                        "high_frequency_noise_rms_mv": item.quality.high_frequency_noise_rms_mv,
                        "quality_score": item.quality.quality_score,
                        "interpretation": item.quality.interpretation,
                        "reason": item.quality.reason,
                    }
                    if item.quality is not None
                    else None
                ),
                "beat_count": item.beat_count,
                "heart_rate_bpm": item.heart_rate_bpm,
                "rr_interval_ms": item.rr_interval_ms,
                "pr_interval_ms": item.pr_interval_ms,
                "approximate_qrs_width_ms": item.qrs_duration_ms,
                "qt_interval_ms_tpeak_proxy": item.qt_tpeak_proxy_ms,
                "r_wave_amplitude_mv": item.r_wave_amplitude_mv,
                "st_j60_mv": item.st_j60_mv,
                "st_j80_mv": item.st_j80_mv,
                "landmark_statuses": item.landmark_statuses,
                "measurement_summary": (
                    summary_to_dict(item.measurement_summary)
                    if item.measurement_summary is not None
                    else None
                ),
                "warnings": list(item.warnings),
            }
            for item in analysis.leads
        ],
    }
