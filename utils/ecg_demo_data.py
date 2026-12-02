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


class ReliabilityAnalysisContract(TypedDict):
    """Standardized signal quality & feature reliability payload for Stage 5/7."""

    overall_sqi: float
    overall_tier: str
    quality_indicators: dict[str, float | str]
    feature_reliability: pd.DataFrame
    lead_quality: pd.DataFrame
    high_threshold: float
    moderate_threshold: float
    is_synthetic: bool


HIGH_RELIABILITY_THRESHOLD = 0.80
MODERATE_RELIABILITY_THRESHOLD = 0.55


def classify_reliability_tier(score: float) -> str:
    """Classify a 0.00–1.00 reliability score into High, Moderate, or Low."""
    if score >= HIGH_RELIABILITY_THRESHOLD:
        return "High"
    if score >= MODERATE_RELIABILITY_THRESHOLD:
        return "Moderate"
    return "Low"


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


def generate_demo_reliability_analysis() -> ReliabilityAnalysisContract:
    """Return structured placeholder signal quality & reliability data (Stage 5).

    Provides an overall SQI, artifact/confidence indicators, per-feature
    reliability breakdown, and 12-lead quality scores so Member 1's quality
    scoring pipeline can integrate seamlessly in Stage 7.
    """
    overall_sqi = 0.86
    overall_tier = classify_reliability_tier(overall_sqi)

    quality_indicators: dict[str, float | str] = {
        "snr_db": 21.4,
        "baseline_wander_mv": 0.08,
        "baseline_wander_label": "Low",
        "emg_noise_mv": 0.03,
        "emg_noise_label": "Minimal",
        "r_peak_confidence_pct": 97.5,
        "delineation_confidence_pct": 91.0,
        "beat_consistency": 0.94,
    }

    feature_rows = [
        (
            "Heart Rate",
            "78 BPM",
            0.97,
            "Strong R-peak prominence across limb and precordial leads (97.5% detection confidence).",
        ),
        (
            "RR Interval",
            "769 ms",
            0.95,
            "Consistent inter-beat timing with minimal beat-to-beat jitter across the 10 s window.",
        ),
        (
            "QRS Duration",
            "98 ms",
            0.92,
            "Sharp QRS onset and offset delineation supported by minimal EMG noise (0.03 mV).",
        ),
        (
            "PR Interval",
            "160 ms",
            0.84,
            "Clear P-wave morphology in Lead II; slight P-wave attenuation in V1.",
        ),
        (
            "QT / QTc Interval",
            "400 / 456 ms",
            0.74,
            "Low-frequency T-wave offset ambiguity in V1 and minor drift in V4–V5 lower certainty.",
        ),
        (
            "ST-Segment Deviation",
            "+0.13 mV max (V2)",
            0.52,
            "Minor baseline drift in V4–V5 and localized motion artifact in V2 reduce ST-segment reliability.",
        ),
    ]

    feature_reliability = pd.DataFrame(
        [
            {
                "Feature Name": name,
                "Measured Value": val,
                "Reliability Score": score,
                "Reliability Tier": classify_reliability_tier(score),
                "Diagnostic / Artifact Notes": note,
            }
            for name, val, score, note in feature_rows
        ]
    )

    lead_rows = [
        ("Lead I", 0.92, 23.8, "None", "Clean P-QRS-T morphology."),
        ("Lead II", 0.96, 25.1, "None", "Highest SNR; primary rhythm reference lead."),
        ("Lead III", 0.76, 17.9, "Minor EMG", "Mild high-frequency muscle noise."),
        ("aVR", 0.90, 22.6, "None", "Stable inverted complex."),
        ("aVL", 0.68, 16.4, "EMG Noise", "Moderate EMG noise reduces wave sharpness."),
        ("aVF", 0.89, 22.1, "None", "Clean waveform and stable baseline."),
        ("V1", 0.74, 17.5, "T-Wave Noise", "Lower T-wave SNR affects delineation confidence."),
        ("V2", 0.51, 13.8, "Electrode Motion", "Localized motion artifact degrades ST segment."),
        ("V3", 0.85, 20.9, "Minor Drift", "Slight baseline shift; QRS remains crisp."),
        ("V4", 0.82, 20.1, "Baseline Drift", "Minor baseline drift (0.08 mV) affects ST region."),
        ("V5", 0.79, 19.2, "Baseline Drift", "Minor baseline drift lowers ST-segment certainty."),
        ("V6", 0.91, 23.2, "None", "Clean lateral precordial waveform."),
    ]

    lead_quality = pd.DataFrame(
        [
            {
                "Lead": lead,
                "Quality Score": score,
                "Reliability Tier": classify_reliability_tier(score),
                "SNR (dB)": snr,
                "Dominant Artifact": artifact,
                "Notes": note,
            }
            for lead, score, snr, artifact, note in lead_rows
        ]
    )

    return {
        "overall_sqi": overall_sqi,
        "overall_tier": overall_tier,
        "quality_indicators": quality_indicators,
        "feature_reliability": feature_reliability,
        "lead_quality": lead_quality,
        "high_threshold": HIGH_RELIABILITY_THRESHOLD,
        "moderate_threshold": MODERATE_RELIABILITY_THRESHOLD,
        "is_synthetic": True,
    }
