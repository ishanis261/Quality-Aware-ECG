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
