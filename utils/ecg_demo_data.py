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


class ModelResultsContract(TypedDict):
    """Standardized model prediction & benchmark payload for Stage 6/8."""

    superclasses: list[str]
    superclass_descriptions: dict[str, str]
    model_predictions: pd.DataFrame
    class_probabilities: pd.DataFrame
    benchmark_metrics: pd.DataFrame
    confusion_matrix: list[list[int]]
    feature_attributions: pd.DataFrame
    lead_attributions: pd.DataFrame
    reliability_adjustment_note: str
    summary_table: pd.DataFrame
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


def generate_demo_model_results() -> ModelResultsContract:
    """Return structured placeholder model outputs and benchmarks (Stage 6).

    Covers Conventional ML, Standard 1D-CNN, and the Proposed Reliability-Guided
    Hybrid Model across the five PTB-XL diagnostic superclasses so Member 2's
    trained pipelines can swap straight in during Stage 8.
    """
    superclasses = ["NORM", "MI", "STTC", "CD", "HYP"]
    superclass_descriptions = {
        "NORM": "Normal ECG",
        "MI": "Myocardial Infarction",
        "STTC": "ST/T Change",
        "CD": "Conduction Disturbance",
        "HYP": "Hypertrophy",
    }

    conv_name = "Conventional ML (RF / XGBoost)"
    cnn_name = "Standard 1D-CNN (Waveform Only)"
    hybrid_name = "Reliability-Guided Hybrid (Proposed)"

    # Per-model probabilities summing to 1.00 across the 5 superclasses.
    class_probabilities = pd.DataFrame(
        [
            ("NORM", "Normal ECG", 0.31, 0.68, 0.89),
            ("MI", "Myocardial Infarction", 0.05, 0.06, 0.02),
            ("STTC", "ST/T Change", 0.54, 0.18, 0.05),
            ("CD", "Conduction Disturbance", 0.06, 0.05, 0.02),
            ("HYP", "Hypertrophy", 0.04, 0.03, 0.02),
        ],
        columns=["Class", "Description", conv_name, cnn_name, hybrid_name],
    )

    benchmark_metrics = pd.DataFrame(
        [
            (conv_name, 0.84, 0.79, 0.88, 0.80, 0.89),
            (cnn_name, 0.89, 0.85, 0.92, 0.86, 0.92),
            (hybrid_name, 0.93, 0.90, 0.96, 0.91, 0.95),
        ],
        columns=[
            "Model",
            "Accuracy",
            "Macro F1-Score",
            "AUROC",
            "Sensitivity (Recall)",
            "Specificity",
        ],
    )

    model_predictions = pd.DataFrame(
        [
            {
                "Model": conv_name,
                "Predicted Class": "STTC",
                "Predicted Description": "ST/T Change",
                "Confidence Score": 0.54,
                "AUROC": 0.88,
                "Macro F1-Score": 0.79,
                "Reliability Gate": "Unweighted",
                "Notes": "Pulled toward STTC by unweighted V2/V3 ST deviation (+0.13 mV) despite low lead quality.",
            },
            {
                "Model": cnn_name,
                "Predicted Class": "NORM",
                "Predicted Description": "Normal ECG",
                "Confidence Score": 0.68,
                "AUROC": 0.92,
                "Macro F1-Score": 0.85,
                "Reliability Gate": "None (Waveform-only)",
                "Notes": "Correctly leans NORM from multi-lead rhythm context, with moderate uncertainty from V2 artifact.",
            },
            {
                "Model": hybrid_name,
                "Predicted Class": "NORM",
                "Predicted Description": "Normal ECG",
                "Confidence Score": 0.89,
                "AUROC": 0.96,
                "Macro F1-Score": 0.90,
                "Reliability Gate": "Active (SQI-weighted)",
                "Notes": "Down-weighted low-reliability ST deviation (0.52) and V2 artifact (0.51), yielding high-confidence NORM.",
            },
        ]
    )

    # Sample 5x5 confusion matrix for the Proposed Reliability-Guided Model (rows=True, cols=Predicted).
    confusion_matrix = [
        [432, 6, 11, 5, 4],
        [9, 214, 10, 4, 3],
        [12, 8, 208, 4, 5],
        [6, 3, 5, 198, 3],
        [5, 4, 6, 3, 140],
    ]

    # SHAP-style feature attribution weights illustrating reliability gating.
    feature_attributions = pd.DataFrame(
        [
            ("Beat Morphology Consistency", 0.28, 0.94, "High", "High-Reliability Driver"),
            ("QRS Duration (98 ms)", 0.22, 0.92, "High", "High-Reliability Driver"),
            ("Lead II R-Peak (1.12 mV)", 0.19, 0.96, "High", "High-Reliability Driver"),
            ("PR Interval (160 ms)", 0.14, 0.84, "High", "High-Reliability Driver"),
            ("Heart Rate (78 BPM)", 0.10, 0.97, "High", "High-Reliability Driver"),
            ("QTc Interval (456 ms)", 0.05, 0.74, "Moderate", "Moderately Weighted"),
            ("ST Deviation (V2, +0.13 mV)", 0.02, 0.52, "Low", "Attenuated by Reliability Gate"),
        ],
        columns=[
            "Feature",
            "Attribution Weight",
            "Reliability Score",
            "Reliability Tier",
            "Gating Status",
        ],
    )

    # Grad-CAM / lead-attention importance weights paired with lead quality.
    lead_attributions = pd.DataFrame(
        [
            ("Lead I", 0.11, 0.92, "High"),
            ("Lead II", 0.18, 0.96, "High"),
            ("Lead III", 0.05, 0.76, "Moderate"),
            ("aVR", 0.09, 0.90, "High"),
            ("aVL", 0.04, 0.68, "Moderate"),
            ("aVF", 0.10, 0.89, "High"),
            ("V1", 0.05, 0.74, "Moderate"),
            ("V2", 0.02, 0.51, "Low"),
            ("V3", 0.08, 0.85, "High"),
            ("V4", 0.09, 0.82, "High"),
            ("V5", 0.08, 0.79, "Moderate"),
            ("V6", 0.11, 0.91, "High"),
        ],
        columns=["Lead", "Attention Weight", "Lead Quality Score", "Reliability Tier"],
    )

    reliability_adjustment_note = (
        "Reliability-adjusted confidence: **ST-Segment Deviation (reliability 0.52)** and "
        "**Lead V2 (SQI 0.51, localized motion artifact)** were automatically down-weighted, "
        "preventing false-positive STTC escalation and raising NORM confidence from 0.68 (Standard CNN) to 0.89."
    )

    summary_table = model_predictions[
        [
            "Model",
            "Predicted Class",
            "Confidence Score",
            "Reliability Gate",
        ]
    ].merge(benchmark_metrics, on="Model")

    return {
        "superclasses": superclasses,
        "superclass_descriptions": superclass_descriptions,
        "model_predictions": model_predictions,
        "class_probabilities": class_probabilities,
        "benchmark_metrics": benchmark_metrics,
        "confusion_matrix": confusion_matrix,
        "feature_attributions": feature_attributions,
        "lead_attributions": lead_attributions,
        "reliability_adjustment_note": reliability_adjustment_note,
        "summary_table": summary_table,
        "is_synthetic": True,
    }
