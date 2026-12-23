"""Single-lead image-derived signal quality assessment (Stage C2).

Integrates the existing ``src.quality_assessment.assess_lead_quality`` into the
standalone single-lead (Lead II) image analysis workflow.

This module is additive and isolated: it never modifies the existing image
analysis record, never touches reliability/risk/12-lead pipelines, and only
reads the calibrated reconstructed ``signal_mv``. The already-filtered
``filtered_signal_mv`` is deliberately NOT used as the quality input, because
quality assessment estimates baseline/high-frequency noise and SNR; feeding a
pre-filtered signal would remove the very components those metrics measure.

Quality results are single-lead, image-derived RESEARCH estimates and are not
connected to reliability, risk, or any model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.quality_assessment import assess_lead_quality

# Minimum sampling frequency for the quality module's 0.5-30 Hz bands.
MIN_QUALITY_FREQUENCY_HZ = 2.0 * 0.5 / 0.8  # = 1.25 Hz, from the module guard

# A signal this short cannot support stable band-limited RMS estimates.
MIN_QUALITY_SAMPLES = int(round(1.5 * 500.0))  # 750 @ 500 Hz default


@dataclass(frozen=True)
class SingleLeadQualityResult:
    """Outcome of single-lead signal quality assessment.

    Either ``status`` is "unavailable" with a ``reason`` (no misleading score),
    or the metrics are populated from ``assess_lead_quality`` on the calibrated
    reconstructed signal.
    """

    status: str  # "available" | "unavailable"
    reason: str | None = None
    snr_db: float | None = None
    baseline_wander_rms_mv: float | None = None
    high_frequency_noise_rms_mv: float | None = None
    quality_score: float | None = None
    interpretation: str | None = None
    input_source: str | None = None  # "signal_mv (calibrated, reconstructed)"


def _quality_interpretation(score: float) -> str:
    """Map the 0-1 heuristic score to a descriptive research band."""
    if score >= 0.8:
        return "high estimated quality (research heuristic)"
    if score >= 0.5:
        return "moderate estimated quality (research heuristic)"
    if score >= 0.2:
        return "low estimated quality (research heuristic)"
    return "very low estimated quality (research heuristic)"


def assess_single_lead_quality(
    signal_mv: np.ndarray | None,
    sampling_rate_hz: float,
    calibration_validated: bool,
) -> SingleLeadQualityResult:
    """Assess quality of a calibrated single-lead signal using the existing module.

    Calibration guard (all must pass before any scoring):
      1. ``calibration_validated`` is True.
      2. ``signal_mv`` is not None and is a 1-D finite array.
      3. ``sampling_rate_hz`` is finite and positive and satisfies the module's
         band requirements (fs > 1.25 Hz and enough samples for filtering).
      4. Signal length supports the module's filtering/estimation.

    On any failure, returns ``status="unavailable"`` with a clear reason and no
    metrics. On success, reshapes to ``(samples, 1)`` with ``lead_names=["II"]``
    and passes the **calibrated reconstructed** ``signal_mv`` (not the filtered
    signal) at the actual sampling rate.
    """
    # Guard 1: calibration.
    if not calibration_validated:
        return SingleLeadQualityResult(
            status="unavailable",
            reason="Calibration not validated; quality assessment withheld.",
        )

    # Guard 2: signal presence/shape/finiteness.
    if signal_mv is None:
        return SingleLeadQualityResult(
            status="unavailable",
            reason="No calibrated signal (signal_mv is None); quality assessment withheld.",
        )
    signal = np.asarray(signal_mv, dtype=np.float64)
    if signal.ndim != 1:
        return SingleLeadQualityResult(
            status="unavailable",
            reason=f"signal_mv must be 1-D, got shape {signal.shape}; quality assessment withheld.",
        )
    if signal.size == 0:
        return SingleLeadQualityResult(
            status="unavailable",
            reason="signal_mv is empty; quality assessment withheld.",
        )
    if not np.all(np.isfinite(signal)):
        return SingleLeadQualityResult(
            status="unavailable",
            reason="signal_mv contains NaN or infinite values; quality assessment withheld.",
        )

    # Guard 3: sampling frequency and length.
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        return SingleLeadQualityResult(
            status="unavailable",
            reason="Sampling frequency must be finite and positive; quality assessment withheld.",
        )
    if sampling_rate_hz < MIN_QUALITY_FREQUENCY_HZ:
        return SingleLeadQualityResult(
            status="unavailable",
            reason=(
                f"Sampling frequency {sampling_rate_hz:g} Hz is too low for the "
                f"quality module's bands (need > {MIN_QUALITY_FREQUENCY_HZ:g} Hz); "
                "quality assessment withheld."
            ),
        )
    if signal.size < MIN_QUALITY_SAMPLES:
        return SingleLeadQualityResult(
            status="unavailable",
            reason=(
                f"Signal too short ({signal.size} samples) for stable quality "
                f"estimation (need >= {MIN_QUALITY_SAMPLES}); quality assessment withheld."
            ),
        )

    # Guard 4: attempt the existing assessment; any failure is handled safely.
    try:
        two_d = signal.reshape(-1, 1)
        report = assess_lead_quality(two_d, float(sampling_rate_hz), ["II"])
    except Exception as exc:  # noqa: BLE001 - must never surface a misleading score
        return SingleLeadQualityResult(
            status="unavailable",
            reason=f"Quality assessment failed safely: {type(exc).__name__}: {exc}",
        )

    if report is None or len(report) != 1:
        return SingleLeadQualityResult(
            status="unavailable",
            reason="Quality assessment returned no single-lead metrics; withheld.",
        )

    row = report.iloc[0]
    snr_db = _to_float(row.get("snr_db"))
    baseline_rms = _to_float(row.get("baseline_wander_rms_mv"))
    high_freq_rms = _to_float(row.get("high_frequency_noise_rms_mv"))
    score = _to_float(row.get("quality_score"))

    if None in (snr_db, baseline_rms, high_freq_rms, score):
        return SingleLeadQualityResult(
            status="unavailable",
            reason="Quality assessment returned incomplete metrics; withheld.",
        )
    if not (0.0 <= score <= 1.0):
        return SingleLeadQualityResult(
            status="unavailable",
            reason=f"Quality score out of range ({score}); withheld.",
        )

    return SingleLeadQualityResult(
        status="available",
        snr_db=snr_db,
        baseline_wander_rms_mv=baseline_rms,
        high_frequency_noise_rms_mv=high_freq_rms,
        quality_score=score,
        interpretation=_quality_interpretation(score),
        input_source="signal_mv (calibrated, reconstructed)",
    )


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def quality_metrics_frame(result: SingleLeadQualityResult) -> pd.DataFrame:
    """Return a display-ready DataFrame (single row) of quality metrics."""
    if result.status != "available":
        return pd.DataFrame(
            [
                {
                    "Metric": "Signal quality",
                    "Value": "Unavailable",
                    "Note": result.reason or "",
                }
            ]
        )
    return pd.DataFrame(
        [
            {"Metric": "SNR (dB)", "Value": f"{result.snr_db:.2f}", "Note": ""},
            {
                "Metric": "Baseline wander RMS (mV)",
                "Value": f"{result.baseline_wander_rms_mv:.4f}",
                "Note": "",
            },
            {
                "Metric": "High-frequency noise RMS (mV)",
                "Value": f"{result.high_frequency_noise_rms_mv:.4f}",
                "Note": "",
            },
            {"Metric": "Quality score (0-1)", "Value": f"{result.quality_score:.3f}", "Note": ""},
            {"Metric": "Interpretation", "Value": result.interpretation, "Note": ""},
        ]
    )
