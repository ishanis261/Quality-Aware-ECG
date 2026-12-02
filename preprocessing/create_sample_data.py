"""Generate synthetic quality-aware 12-lead ECG sample data for local development."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

CLASS_NAMES: Tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
NUM_LEADS = 12
DEFAULT_SAMPLING_RATE = 100
DEFAULT_DURATION_SEC = 10


def _gaussian_wave(t: np.ndarray, center: float, width: float, amplitude: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)


def _generate_beat(
    beat_len: int,
    sampling_rate: int,
    label: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a single 1-lead P-QRS-T heartbeat template with class-specific morphology."""
    t = np.linspace(0.0, beat_len / sampling_rate, beat_len, endpoint=False)
    p_amp = 0.12 + rng.normal(0.0, 0.015)
    q_amp = -0.10 + rng.normal(0.0, 0.015)
    r_amp = 1.00 + rng.normal(0.0, 0.06)
    s_amp = -0.22 + rng.normal(0.0, 0.025)
    t_amp = 0.28 + rng.normal(0.0, 0.03)
    qrs_width = 0.016
    st_offset = 0.0

    if label == "MI":
        # Pathological Q wave + ST elevation + inverted/biphasic T wave
        q_amp = -0.42 + rng.normal(0.0, 0.04)
        st_offset = 0.18 + rng.normal(0.0, 0.03)
        t_amp = -0.18 + rng.normal(0.0, 0.04)
    elif label == "STTC":
        # ST depression + T-wave inversion
        st_offset = -0.16 + rng.normal(0.0, 0.03)
        t_amp = -0.26 + rng.normal(0.0, 0.04)
    elif label == "CD":
        # Widened QRS complex (conduction disturbance)
        qrs_width = 0.036
        r_amp = 0.85 + rng.normal(0.0, 0.06)
        s_amp = -0.35 + rng.normal(0.0, 0.04)
    elif label == "HYP":
        # Tall R wave + strain-pattern T-wave inversion (hypertrophy)
        r_amp = 1.55 + rng.normal(0.0, 0.08)
        s_amp = -0.40 + rng.normal(0.0, 0.04)
        t_amp = -0.15 + rng.normal(0.0, 0.03)

    beat = (
        _gaussian_wave(t, 0.18, 0.030, p_amp)
        + _gaussian_wave(t, 0.31, 0.012, q_amp)
        + _gaussian_wave(t, 0.34, qrs_width, r_amp)
        + _gaussian_wave(t, 0.37, 0.014, s_amp)
        + _gaussian_wave(t, 0.45, 0.045, st_offset)
        + _gaussian_wave(t, 0.56, 0.055, t_amp)
    )
    return beat


def synthesize_12_lead_ecg(
    label: str,
    sqi_score: float,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    duration_sec: int = DEFAULT_DURATION_SEC,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Create a synthetic (12, T) ECG signal degraded according to ``sqi_score``."""
    if rng is None:
        rng = np.random.default_rng()

    num_samples = sampling_rate * duration_sec
    heart_rate_bpm = rng.uniform(58.0, 96.0)
    beat_len = max(int(round(60.0 / heart_rate_bpm * sampling_rate)), 40)

    base_beat = _generate_beat(beat_len, sampling_rate, label, rng)
    repeats = int(np.ceil(num_samples / beat_len)) + 1
    rhythm = np.tile(base_beat, repeats)[:num_samples]

    # Standard approximate lead projection gains across 12 leads
    lead_gains = np.array(
        [0.85, 1.05, 0.45, -0.95, 0.55, 0.75, 0.40, 0.80, 1.10, 1.20, 1.00, 0.85],
        dtype=np.float32,
    )
    lead_gains += rng.normal(0.0, 0.08, size=NUM_LEADS).astype(np.float32)

    t_axis = np.linspace(0.0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    signals = np.outer(lead_gains, rhythm).astype(np.float32)

    # Inject quality-dependent noise: lower SQI => stronger noise & baseline wander
    noise_level = max(0.02, (1.0 - sqi_score) * 0.65)
    gaussian_noise = rng.normal(0.0, noise_level, size=signals.shape).astype(np.float32)
    wander_freq = rng.uniform(0.15, 0.45, size=(NUM_LEADS, 1)).astype(np.float32)
    wander_phase = rng.uniform(0.0, 2.0 * np.pi, size=(NUM_LEADS, 1)).astype(np.float32)
    baseline_wander = (noise_level * 0.9) * np.sin(2.0 * np.pi * wander_freq * t_axis + wander_phase)

    return (signals + gaussian_noise + baseline_wander).astype(np.float32)


def extract_quality_aware_features(signal: np.ndarray, sqi_score: float) -> Dict[str, float]:
    """Compute summary statistical and quality-aware features from a (12, T) ECG array."""
    features: Dict[str, float] = {"sqi_score": float(sqi_score)}

    lead_means = signal.mean(axis=1)
    lead_stds = signal.std(axis=1)
    lead_mins = signal.min(axis=1)
    lead_maxs = signal.max(axis=1)
    lead_rms = np.sqrt(np.mean(signal ** 2, axis=1))
    lead_ptp = lead_maxs - lead_mins
    lead_diff_std = np.std(np.diff(signal, axis=1), axis=1)

    for lead_idx in range(signal.shape[0]):
        prefix = f"lead_{lead_idx + 1:02d}"
        features[f"{prefix}_mean"] = float(lead_means[lead_idx])
        features[f"{prefix}_std"] = float(lead_stds[lead_idx])
        features[f"{prefix}_min"] = float(lead_mins[lead_idx])
        features[f"{prefix}_max"] = float(lead_maxs[lead_idx])
        features[f"{prefix}_rms"] = float(lead_rms[lead_idx])
        features[f"{prefix}_ptp"] = float(lead_ptp[lead_idx])
        features[f"{prefix}_diff_std"] = float(lead_diff_std[lead_idx])

    # Cross-lead aggregate quality proxies
    features["global_rms_mean"] = float(np.mean(lead_rms))
    features["global_std_mean"] = float(np.mean(lead_stds))
    features["global_ptp_max"] = float(np.max(lead_ptp))
    features["high_freq_noise_proxy"] = float(np.mean(lead_diff_std / (lead_stds + 1e-6)))
    return features


def create_sample_dataset(
    output_dir: Path,
    num_samples: int = 300,
    seed: int = 42,
) -> Tuple[Path, Path, Path]:
    """Generate synthetic signals, metadata, and tabular features in ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    signals = np.zeros((num_samples, NUM_LEADS, DEFAULT_SAMPLING_RATE * DEFAULT_DURATION_SEC), dtype=np.float32)
    metadata_rows: List[Dict[str, object]] = []
    feature_rows: List[Dict[str, float | int | str]] = []

    for idx in range(num_samples):
        label_idx = idx % len(CLASS_NAMES)
        label_name = CLASS_NAMES[label_idx]
        patient_id = 1000 + (idx // 2)  # ~2 recordings per patient to test group splits
        strat_fold = (idx % 10) + 1
        sqi_score = float(np.clip(rng.beta(4.0, 1.8), 0.20, 0.99))

        ecg = synthesize_12_lead_ecg(label=label_name, sqi_score=sqi_score, rng=rng)
        signals[idx] = ecg

        metadata_rows.append(
            {
                "ecg_id": idx + 1,
                "patient_id": patient_id,
                "scp_codes": f"{{'{label_name}': 100.0}}",
                "superclass": label_name,
                "label": label_idx,
                "is_abnormal": int(label_name != "NORM"),
                "sqi_score": round(sqi_score, 4),
                "strat_fold": strat_fold,
                "sample_index": idx,
            }
        )

        feat = extract_quality_aware_features(ecg, sqi_score)
        feat["ecg_id"] = idx + 1
        feat["patient_id"] = patient_id
        feat["label"] = label_idx
        feat["superclass"] = label_name
        feat["strat_fold"] = strat_fold
        feature_rows.append(feat)

    signals_path = output_dir / "sample_signals.npy"
    metadata_path = output_dir / "sample_metadata.csv"
    features_path = output_dir / "sample_features.csv"

    np.save(signals_path, signals)
    pd.DataFrame(metadata_rows).to_csv(metadata_path, index=False)
    pd.DataFrame(feature_rows).to_csv(features_path, index=False)

    return signals_path, metadata_path, features_path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Create synthetic 12-lead ECG sample dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "sample",
        help="Directory where sample dataset files will be saved.",
    )
    parser.add_argument("--num-samples", type=int, default=300, help="Number of synthetic ECG records.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    signals_path, metadata_path, features_path = create_sample_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    print(f"Saved sample signals to: {signals_path}")
    print(f"Saved sample metadata to: {metadata_path}")
    print(f"Saved sample features to: {features_path}")


if __name__ == "__main__":
    main()
