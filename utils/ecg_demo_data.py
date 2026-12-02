"""Synthetic 12-lead ECG demonstration generator for Stage 3 UI development.

Provides a clean, standardized data contract (`signals`, `sampling_rate`,
`duration_sec`, `leads`, `is_synthetic`) so real PTB-XL recordings from
Member 1's loader can be swapped in during Stage 7 without rewriting UI code.

NOTE: Signals generated here are purely mathematical demonstrations and do NOT
represent real patient recordings or clinical measurements.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd

LIMB_LEADS: tuple[str, ...] = (
    "Lead I",
    "Lead II",
    "Lead III",
    "aVR",
    "aVL",
    "aVF",
)
PRECORDIAL_LEADS: tuple[str, ...] = (
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
ALL_12_LEADS: tuple[str, ...] = LIMB_LEADS + PRECORDIAL_LEADS

DEFAULT_SAMPLING_RATE_HZ = 500
DEFAULT_DURATION_SEC = 10.0

# Physiological P-QRS-T amplitude weights (mV) per lead for realistic demo shapes:
# (P_amp, Q_amp, R_amp, S_amp, T_amp). Note inverted polarity in aVR and
# progressive R-wave growth / S-wave regression across V1 -> V6.
_LEAD_MORPHOLOGY_WEIGHTS: dict[str, tuple[float, float, float, float, float]] = {
    "Lead I": (0.10, -0.06, 0.72, -0.10, 0.22),
    "Lead II": (0.15, -0.08, 1.12, -0.14, 0.30),
    "Lead III": (0.06, -0.04, 0.44, -0.08, 0.12),
    "aVR": (-0.12, 0.06, -0.88, 0.12, -0.25),
    "aVL": (0.06, -0.05, 0.40, -0.09, 0.14),
    "aVF": (0.10, -0.06, 0.78, -0.11, 0.22),
    "V1": (0.05, 0.00, 0.22, -0.96, -0.08),
    "V2": (0.06, 0.00, 0.48, -0.82, 0.22),
    "V3": (0.08, -0.03, 0.84, -0.44, 0.30),
    "V4": (0.10, -0.06, 1.24, -0.22, 0.34),
    "V5": (0.10, -0.07, 1.14, -0.12, 0.28),
    "V6": (0.09, -0.06, 0.92, -0.08, 0.24),
}


class ECGRecordingContract(TypedDict):
    """Standardized recording payload shared between data loaders and the UI."""

    signals: pd.DataFrame
    sampling_rate: int
    duration_sec: float
    leads: list[str]
    is_synthetic: bool


class ClinicalFeaturesContract(TypedDict):
    """Standardized extracted-feature payload for Stage 4 UI and Stage 7 swap-in."""

    global_metrics: dict[str, float | int]
    global_summary: pd.DataFrame
    lead_features: pd.DataFrame
    st_threshold_mv: float
    is_synthetic: bool


def generate_synthetic_12_lead_ecg(
    sampling_rate: int = DEFAULT_SAMPLING_RATE_HZ,
    duration_sec: float = DEFAULT_DURATION_SEC,
    heart_rate_bpm: float = 72.0,
    seed: int = 42,
) -> ECGRecordingContract:
    """Generate a synthetic 12-lead ECG recording for dashboard demonstration.

    Parameters
    ----------
    sampling_rate:
        Sampling frequency in Hz (default 500 Hz).
    duration_sec:
        Total recording duration in seconds (default 10.0 s -> 5,000 samples).
    heart_rate_bpm:
        Nominal synthetic heart rate in beats per minute (default 72 bpm).
    seed:
        Random seed for reproducible low-amplitude demonstration baseline noise.

    Returns
    -------
    ECGRecordingContract
        Dictionary containing `signals` (DataFrame of shape samples x 12),
        `sampling_rate`, `duration_sec`, `leads`, and `is_synthetic=True`.
    """
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}.")
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}.")

    num_samples = int(round(duration_sec * sampling_rate))
    time_sec = np.arange(num_samples, dtype=np.float64) / float(sampling_rate)

    rr_interval = 60.0 / heart_rate_bpm
    beat_centers = np.arange(0.45, duration_sec + rr_interval, rr_interval)

    # Synthesize unit-amplitude P, Q, R, S, and T wave components across cycles.
    p_wave = np.zeros_like(time_sec)
    q_wave = np.zeros_like(time_sec)
    r_wave = np.zeros_like(time_sec)
    s_wave = np.zeros_like(time_sec)
    t_wave = np.zeros_like(time_sec)

    for beat_t in beat_centers:
        dt = time_sec - beat_t
        p_wave += np.exp(-0.5 * ((dt + 0.16) / 0.025) ** 2)
        q_wave += np.exp(-0.5 * ((dt + 0.028) / 0.0085) ** 2)
        r_wave += np.exp(-0.5 * (dt / 0.0105) ** 2)
        s_wave += np.exp(-0.5 * ((dt - 0.028) / 0.0105) ** 2)
        t_wave += np.exp(-0.5 * ((dt - 0.22) / 0.050) ** 2)

    rng = np.random.default_rng(seed)
    lead_data: dict[str, np.ndarray] = {}

    for idx, lead_name in enumerate(ALL_12_LEADS):
        p_amp, q_amp, r_amp, s_amp, t_amp = _LEAD_MORPHOLOGY_WEIGHTS[lead_name]
        # Mild synthetic baseline wander and subtle noise for visual realism.
        baseline_wander = 0.015 * np.sin(2.0 * np.pi * 0.22 * time_sec + idx * 0.4)
        micro_noise = 0.007 * rng.standard_normal(num_samples)

        lead_data[lead_name] = (
            p_amp * p_wave
            + q_amp * q_wave
            + r_amp * r_wave
            + s_amp * s_wave
            + t_amp * t_wave
            + baseline_wander
            + micro_noise
        )

    signals_df = pd.DataFrame(lead_data)
    return {
        "signals": signals_df,
        "sampling_rate": int(sampling_rate),
        "duration_sec": float(duration_sec),
        "leads": list(ALL_12_LEADS),
        "is_synthetic": True,
    }


def generate_demo_clinical_features(
    st_threshold_mv: float = 0.10,
) -> ClinicalFeaturesContract:
    """Return structured placeholder ECG features for Stage 4 Feature Analysis.

    Covers global timing intervals/rates and 12-lead morphological features
    matching the contract expected from Member 1's NeuroKit2/SciPy extractor.
    All values are static demonstration placeholders (`is_synthetic=True`).
    """
    global_metrics: dict[str, float | int] = {
        "heart_rate_bpm": 78,
        "rr_interval_ms": 769,
        "pr_interval_ms": 160,
        "qrs_duration_ms": 98,
        "qt_interval_ms": 400,
        "qtc_bazett_ms": 456,
        "p_wave_duration_ms": 92,
    }

    global_summary = pd.DataFrame(
        [
            ("Heart Rate", 78, "BPM", "60–100 BPM", "Normal"),
            ("RR Interval", 769, "ms", "600–1000 ms", "Normal"),
            ("PR Interval", 160, "ms", "120–200 ms", "Normal"),
            ("QRS Duration", 98, "ms", "< 120 ms", "Normal"),
            ("QT Interval", 400, "ms", "350–440 ms", "Normal"),
            ("QTc Interval (Bazett)", 456, "ms", "< 450 ms", "Borderline"),
            ("P-Wave Duration", 92, "ms", "< 120 ms", "Normal"),
        ],
        columns=["Feature", "Value", "Unit", "Reference Range", "Status"],
    )

    # Lead-wise synthetic measurements across all 12 standard leads.
    # V2 (+0.13 mV) and V3 (+0.11 mV) illustrate exceeding +/-0.10 mV threshold.
    lead_rows = [
        ("Lead I", 0.72, -0.10, 0.22, 0.02, "Upright QRS (Normal Axis)"),
        ("Lead II", 1.12, -0.14, 0.30, 0.04, "Dominant R (Normal Axis)"),
        ("Lead III", 0.44, -0.08, 0.12, -0.03, "Low-Amplitude Upright QRS"),
        ("aVR", -0.88, 0.12, -0.25, -0.02, "Inverted Complex (Expected aVR)"),
        ("aVL", 0.40, -0.09, 0.14, 0.01, "Upright QRS (Normal Axis)"),
        ("aVF", 0.78, -0.11, 0.22, 0.03, "Upright QRS (Normal Axis)"),
        ("V1", 0.22, -0.96, -0.08, 0.05, "rS Pattern (Right Precordial)"),
        ("V2", 0.48, -0.82, 0.22, 0.13, "rS Pattern (ST > +0.10 mV)"),
        ("V3", 0.84, -0.44, 0.30, 0.11, "RS Transition Zone (ST > +0.10 mV)"),
        ("V4", 1.24, -0.22, 0.34, 0.06, "qR Pattern (Peak R Transition)"),
        ("V5", 1.14, -0.12, 0.28, 0.03, "Dominant R (Lateral Precordial)"),
        ("V6", 0.92, -0.08, 0.24, 0.01, "Upright QRS (Lateral Precordial)"),
    ]

    records: list[dict[str, object]] = []
    for lead_name, r_amp, s_amp, t_amp, st_dev, morph in lead_rows:
        exceeds = abs(st_dev) > st_threshold_mv
        status = (
            f"ST Deviation > ±{st_threshold_mv:.2f} mV"
            if exceeds
            else "Within Reference"
        )
        records.append(
            {
                "Lead": lead_name,
                "R-Peak Amplitude (mV)": r_amp,
                "S-Wave Amplitude (mV)": s_amp,
                "T-Wave Amplitude (mV)": t_amp,
                "ST-Segment Deviation (mV)": st_dev,
                "Unit": "mV",
                "ST Reference Range": f"±{st_threshold_mv:.2f} mV",
                "QRS Axis / Morphology": morph,
                "Status": status,
            }
        )

    lead_features = pd.DataFrame(records)
    return {
        "global_metrics": global_metrics,
        "global_summary": global_summary,
        "lead_features": lead_features,
        "st_threshold_mv": float(st_threshold_mv),
        "is_synthetic": True,
    }
