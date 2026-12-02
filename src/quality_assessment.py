"""Lead-wise signal quality estimates for preprocessed PTB-XL ECG recordings.

The SNR and quality score are transparent engineering approximations, not
clinically validated diagnostic measures. The input file is only read; it is
never modified.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal as sp_signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_preprocessed.npz"
DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_quality_report.csv"
)
DEFAULT_PLOT_PATH = PROJECT_ROOT / "outputs" / "plots" / "lead_quality_scores.png"

BASELINE_CUTOFF_HZ = 0.5
HIGH_FREQUENCY_CUTOFF_HZ = 30.0
FILTER_ORDER = 2
SCORE_MIN_SNR_DB = -5.0
SCORE_MAX_SNR_DB = 30.0


def load_preprocessed_ecg(
    input_path: str | Path = DEFAULT_INPUT_PATH,
) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
    """Load and validate the required signal arrays and metadata from an NPZ."""
    file_path = Path(input_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Preprocessed ECG file not found: {file_path}")

    try:
        with np.load(file_path, allow_pickle=False) as archive:
            required_keys = {"signal", "raw_signal", "fs", "lead_names"}
            missing_keys = required_keys.difference(archive.files)
            if missing_keys:
                raise ValueError(
                    f"Preprocessed ECG file is missing required keys: "
                    f"{', '.join(sorted(missing_keys))}"
                )

            ecg = np.asarray(archive["signal"], dtype=np.float64)
            raw_ecg = np.asarray(archive["raw_signal"], dtype=np.float64)
            fs_value = np.asarray(archive["fs"])
            lead_names_value = np.asarray(archive["lead_names"])
    except (OSError, EOFError) as exc:
        raise ValueError(f"Could not read preprocessed ECG file {file_path}: {exc}") from exc

    if ecg.ndim != 2 or raw_ecg.ndim != 2:
        raise ValueError(
            "Expected 'signal' and 'raw_signal' to be 2D arrays "
            "(samples, leads); got "
            f"{ecg.shape} and {raw_ecg.shape}."
        )
    if ecg.shape != raw_ecg.shape:
        raise ValueError(
            f"'signal' and 'raw_signal' dimensions differ: "
            f"{ecg.shape} vs {raw_ecg.shape}."
        )
    if ecg.shape[0] < 2 or ecg.shape[1] < 1:
        raise ValueError(f"ECG array must contain samples and leads, got {ecg.shape}.")
    if not np.all(np.isfinite(ecg)):
        raise ValueError("'signal' contains NaN or infinite values.")
    if not np.all(np.isfinite(raw_ecg)):
        raise ValueError("'raw_signal' contains NaN or infinite values.")

    if fs_value.size != 1:
        raise ValueError(f"'fs' must contain one sampling frequency, got {fs_value.shape}.")
    fs = float(fs_value.reshape(-1)[0])
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    lead_names = [str(name) for name in lead_names_value.reshape(-1).tolist()]
    if len(lead_names) != ecg.shape[1]:
        raise ValueError(
            f"Found {len(lead_names)} lead names for {ecg.shape[1]} signal leads."
        )
    if any(not name.strip() for name in lead_names):
        raise ValueError("Lead names must not be empty.")

    return ecg, raw_ecg, fs, lead_names


def assess_lead_quality(
    ecg: np.ndarray,
    fs: float,
    lead_names: list[str],
) -> pd.DataFrame:
    """Calculate approximate SNR, baseline/high-frequency RMS, and score per lead.

    SNR approximation: RMS energy from the 0.5 Hz-to-high-frequency-cutoff
    passband is treated as ECG signal. RMS energy from a low-pass (<0.5 Hz)
    baseline estimate and a high-pass (>the high-frequency cutoff) estimate is
    treated as noise. SNR is 10*log10(signal power / estimated noise power).

    The high-frequency cutoff is 30 Hz when the sampling rate permits it, and
    otherwise 80% of Nyquist. This keeps the filters valid for sampling rates
    other than 500 Hz. The score linearly maps -5 dB SNR to 0 and 30 dB to 1,
    clipping values outside that range. This is a simple heuristic, not a
    clinical threshold.
    """
    ecg_array = np.asarray(ecg, dtype=np.float64)
    if ecg_array.ndim != 2:
        raise ValueError(
            f"Expected ECG array with shape (samples, leads), got {ecg_array.shape}."
        )
    if ecg_array.shape[0] < 2 or ecg_array.shape[1] < 1:
        raise ValueError(f"ECG array must contain samples and leads, got {ecg_array.shape}.")
    if not np.all(np.isfinite(ecg_array)):
        raise ValueError("ECG signal contains NaN or infinite values.")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")
    if len(lead_names) != ecg_array.shape[1]:
        raise ValueError(
            f"Found {len(lead_names)} lead names for {ecg_array.shape[1]} signal leads."
        )

    nyquist_hz = fs / 2.0
    high_cutoff_hz = min(HIGH_FREQUENCY_CUTOFF_HZ, 0.8 * nyquist_hz)
    if high_cutoff_hz <= BASELINE_CUTOFF_HZ:
        raise ValueError(
            "Sampling frequency is too low for the requested ECG bands; "
            f"need fs > {2.0 * BASELINE_CUTOFF_HZ / 0.8:g} Hz, got {fs:g} Hz."
        )

    # Separate baseline drift, the main ECG band, and the high-frequency tail.
    baseline_sos = sp_signal.butter(
        FILTER_ORDER,
        BASELINE_CUTOFF_HZ,
        btype="lowpass",
        fs=fs,
        output="sos",
    )
    ecg_band_sos = sp_signal.butter(
        FILTER_ORDER,
        [BASELINE_CUTOFF_HZ, high_cutoff_hz],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    high_frequency_sos = sp_signal.butter(
        FILTER_ORDER,
        high_cutoff_hz,
        btype="highpass",
        fs=fs,
        output="sos",
    )

    try:
        baseline = sp_signal.sosfiltfilt(baseline_sos, ecg_array, axis=0)
        ecg_band = sp_signal.sosfiltfilt(ecg_band_sos, ecg_array, axis=0)
        high_frequency = sp_signal.sosfiltfilt(high_frequency_sos, ecg_array, axis=0)
    except ValueError as exc:
        raise ValueError(
            f"Could not filter ECG with {ecg_array.shape[0]} samples per lead: {exc}"
        ) from exc

    # RMS is the square root of mean squared amplitude; the source signals are mV.
    signal_rms = np.sqrt(np.mean(np.square(ecg_band), axis=0))
    baseline_rms = np.sqrt(np.mean(np.square(baseline), axis=0))
    high_frequency_rms = np.sqrt(np.mean(np.square(high_frequency), axis=0))

    # Combine the two estimated noise powers, then express the signal/noise
    # power ratio in decibels. The tiny floor handles a perfectly quiet input.
    signal_power = np.square(signal_rms)
    noise_power = np.square(baseline_rms) + np.square(high_frequency_rms)
    epsilon = np.finfo(np.float64).tiny
    snr_db = 10.0 * np.log10(np.maximum(signal_power, epsilon) / np.maximum(noise_power, epsilon))

    # Map SNR to [0, 1]: <= -5 dB is 0, >= 30 dB is 1, with linear values between.
    quality_score = np.clip(
        (snr_db - SCORE_MIN_SNR_DB) / (SCORE_MAX_SNR_DB - SCORE_MIN_SNR_DB),
        0.0,
        1.0,
    )
    # A true flatline has no usable ECG component and must not score as clean.
    quality_score = np.where(signal_power <= epsilon, 0.0, quality_score)

    results = pd.DataFrame(
        {
            "lead": lead_names,
            "snr_db": snr_db,
            "baseline_wander_rms_mv": baseline_rms,
            "high_frequency_noise_rms_mv": high_frequency_rms,
            "quality_score": quality_score,
        }
    )
    if not np.all(np.isfinite(results.select_dtypes(include=[np.number]).to_numpy())):
        raise ValueError("Quality metrics produced NaN or infinite values.")
    if not results["quality_score"].between(0.0, 1.0).all():
        raise ValueError("Quality scores must all be between 0 and 1.")
    return results


def save_quality_report(
    report: pd.DataFrame,
    output_path: str | Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Write lead-wise metrics to a CSV file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_file, index=False, float_format="%.8g")
    return output_file


def plot_quality_scores(
    report: pd.DataFrame,
    output_path: str | Path = DEFAULT_PLOT_PATH,
) -> Path:
    """Save a horizontal bar chart of per-lead scores on a fixed 0-to-1 scale."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    bars = ax.barh(
        report["lead"],
        report["quality_score"],
        color=plt.get_cmap("viridis")(report["quality_score"].to_numpy()),
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Signal quality score (0-1)")
    ax.set_ylabel("ECG lead")
    ax.set_title("Lead-wise ECG Signal Quality")
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    fig.savefig(output_file, dpi=150)
    plt.close(fig)
    return output_file


def main() -> None:
    """Assess the existing preprocessed ECG and write its report and plot."""
    ecg, _raw_ecg, fs, lead_names = load_preprocessed_ecg()
    report = assess_lead_quality(ecg, fs, lead_names)

    report_path = save_quality_report(report)
    plot_path = plot_quality_scores(report)

    print(f"Sampling frequency: {fs:g} Hz")
    print(f"ECG shape: {ecg.shape} (samples, leads)")
    print("\nLead-wise signal quality:")
    print(report.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved quality report: {report_path}")
    print(f"Saved quality plot:   {plot_path}")


if __name__ == "__main__":
    main()
