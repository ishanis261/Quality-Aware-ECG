"""Basic ECG, exploratory HRV, and frequency-domain feature extraction.

R peaks and validated RR intervals are read from existing CSV outputs; this
script does not detect peaks again. HRV values from this 10-second record are
exploratory and are not clinically validated. LF/HF ratios are intentionally
not calculated for this short recording.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal as sp_signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_preprocessed.npz"
DEFAULT_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_features.csv"
DEFAULT_R_PEAKS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_waveform_delineation.csv"
)
DEFAULT_INTERVALS_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_intervals.csv"
DEFAULT_FREQUENCY_FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_frequency_features.csv"
)
DEFAULT_R_PEAK_PLOT_PATH = PROJECT_ROOT / "outputs" / "plots" / "r_peak_detection.png"
DEFAULT_FREQUENCY_PLOT_PATH = (
    PROJECT_ROOT / "outputs" / "plots" / "frequency_domain_psd.png"
)
HRV_LIMITATION = (
    "Exploratory only: HRV estimates from this 10-second record are not "
    "clinically validated."
)


def load_preprocessed_ecg(
    input_path: str | Path = DEFAULT_INPUT_PATH,
) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
    """Load the preprocessed ECG and its metadata without modifying the source."""
    file_path = Path(input_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Preprocessed ECG file not found: {file_path}")

    try:
        with np.load(file_path, allow_pickle=False) as archive:
            required_keys = {"signal", "raw_signal", "fs", "lead_names"}
            missing_keys = required_keys.difference(archive.files)
            if missing_keys:
                raise ValueError(
                    "Preprocessed ECG file is missing required keys: "
                    + ", ".join(sorted(missing_keys))
                )
            ecg = np.asarray(archive["signal"], dtype=np.float64)
            raw_ecg = np.asarray(archive["raw_signal"], dtype=np.float64)
            fs_value = np.asarray(archive["fs"])
            lead_names_value = np.asarray(archive["lead_names"])
    except (OSError, EOFError) as exc:
        raise ValueError(f"Could not read preprocessed ECG file {file_path}: {exc}") from exc

    if ecg.ndim != 2 or raw_ecg.ndim != 2:
        raise ValueError(
            "Expected 'signal' and 'raw_signal' to have shape (samples, leads); "
            f"got {ecg.shape} and {raw_ecg.shape}."
        )
    if ecg.shape != raw_ecg.shape:
        raise ValueError(
            f"'signal' and 'raw_signal' dimensions differ: {ecg.shape} vs {raw_ecg.shape}."
        )
    if ecg.shape[0] == 0 or ecg.shape[1] == 0:
        raise ValueError(f"ECG input must contain samples and leads, got {ecg.shape}.")
    if not np.all(np.isfinite(ecg)) or not np.all(np.isfinite(raw_ecg)):
        raise ValueError("ECG input contains NaN or infinite values.")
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


def load_detected_r_peaks(
    waveform_path: str | Path,
    sample_count: int,
) -> np.ndarray:
    """Read R-peak samples from the existing waveform-delineation CSV."""
    file_path = Path(waveform_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Waveform delineation CSV not found: {file_path}")
    table = pd.read_csv(file_path)
    if not {"wave_name", "sample_index"}.issubset(table.columns):
        raise ValueError("Waveform CSV must contain wave_name and sample_index columns.")

    if "lead" in table.columns:
        table = table.loc[
            table["lead"].astype(str).str.strip().str.upper() == "II"
        ]
    r_rows = table.loc[
        table["wave_name"].astype(str).str.strip().str.upper() == "R",
        "sample_index",
    ]
    values = pd.to_numeric(r_rows, errors="coerce").to_numpy(dtype=np.float64)
    valid = [
        int(value)
        for value in values
        if np.isfinite(value)
        and value.is_integer()
        and 0 <= value < sample_count
    ]
    return np.asarray(sorted(set(valid)), dtype=np.int64)


def load_valid_rr_intervals(
    intervals_path: str | Path,
    r_peaks: np.ndarray,
    fs: float,
) -> list[tuple[int, float]]:
    """Load available RR values linked to consecutive detected R peaks only."""
    file_path = Path(intervals_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Interval CSV not found: {file_path}")
    table = pd.read_csv(file_path)
    required = {
        "beat_number",
        "r_peak_sample",
        "next_r_peak_sample",
        "rr_interval_ms",
        "rr_status",
    }
    if not required.issubset(table.columns):
        missing = sorted(required.difference(table.columns))
        raise ValueError(f"Interval CSV is missing required columns: {', '.join(missing)}")

    r_peak_list = np.asarray(r_peaks, dtype=np.int64)
    consecutive_pairs = {
        (int(current), int(following))
        for current, following in zip(r_peak_list[:-1], r_peak_list[1:])
    }
    valid_intervals: list[tuple[int, float]] = []

    for _, row in table.iterrows():
        status = str(row["rr_status"]).strip().lower()
        if status != "available" or "suspicious" in status or "unavailable" in status:
            continue
        # Honor any explicit RR confidence column if a later pipeline adds one.
        if "rr_confidence" in table.columns:
            confidence = str(row["rr_confidence"]).strip().lower()
            if confidence not in {"high", "valid", "available"}:
                continue
        try:
            beat_number = int(row["beat_number"])
            current_peak = int(row["r_peak_sample"])
            next_peak = int(row["next_r_peak_sample"])
            rr_ms = float(row["rr_interval_ms"])
        except (TypeError, ValueError, OverflowError):
            continue
        if (
            not np.isfinite(rr_ms)
            or rr_ms <= 0.0
            or (current_peak, next_peak) not in consecutive_pairs
        ):
            continue

        # Confirm the stored interval agrees with its consecutive detected peaks.
        expected_rr_ms = (next_peak - current_peak) * 1000.0 / fs
        if not np.isclose(rr_ms, expected_rr_ms, rtol=0.0, atol=0.02):
            continue
        valid_intervals.append((beat_number, rr_ms))

    return sorted(valid_intervals, key=lambda item: item[0])


def calculate_time_domain_hrv(
    valid_rr_intervals: Sequence[tuple[int, float]],
) -> dict[str, float | int | str]:
    """Calculate exploratory HRV metrics, without bridging excluded intervals."""
    selected = sorted(
        [
            (int(beat), float(rr))
            for beat, rr in valid_rr_intervals
            if np.isfinite(rr) and rr > 0.0
        ],
        key=lambda item: item[0],
    )
    rr_values = np.asarray([rr for _, rr in selected], dtype=np.float64)
    beat_numbers = [beat for beat, _ in selected]

    mean_rr = float(np.mean(rr_values)) if rr_values.size else np.nan
    heart_rate = (
        60000.0 / mean_rr if np.isfinite(mean_rr) and mean_rr > 0.0 else np.nan
    )
    # Only neighboring RR intervals from adjacent beats contribute differences.
    differences = np.asarray(
        [
            rr_values[index + 1] - rr_values[index]
            for index in range(max(0, rr_values.size - 1))
            if beat_numbers[index + 1] == beat_numbers[index] + 1
        ],
        dtype=np.float64,
    )
    return {
        "mean_rr_interval_ms": mean_rr,
        "sdnn_ms": float(np.std(rr_values, ddof=1)) if rr_values.size >= 2 else np.nan,
        "rmssd_ms": (
            float(np.sqrt(np.mean(np.square(differences))))
            if differences.size
            else np.nan
        ),
        "pnn50_percent": (
            float(np.mean(np.abs(differences) > 50.0) * 100.0)
            if differences.size
            else np.nan
        ),
        "heart_rate_bpm": heart_rate,
        "hrv_valid_rr_count": int(rr_values.size),
        "hrv_successive_difference_count": int(differences.size),
        "hrv_status": (
            "available" if rr_values.size else "insufficient_valid_rr_intervals"
        ),
        "hrv_limitation": HRV_LIMITATION,
    }


def extract_features(
    ecg: np.ndarray,
    lead_names: Sequence[str],
    r_peaks: np.ndarray,
    valid_rr_intervals: Sequence[tuple[int, float]],
    hrv_features: dict[str, float | int | str],
) -> pd.DataFrame:
    """Preserve existing amplitude features and add shared valid-RR HRV values."""
    signal_array = np.asarray(ecg, dtype=np.float64)
    if signal_array.ndim != 2:
        raise ValueError(f"Expected ECG shape (samples, leads), got {signal_array.shape}.")
    if signal_array.shape[0] == 0 or signal_array.shape[1] == 0:
        raise ValueError(f"ECG input must contain samples and leads, got {signal_array.shape}.")
    if not np.all(np.isfinite(signal_array)):
        raise ValueError("ECG signal contains NaN or infinite values.")
    if len(lead_names) != signal_array.shape[1]:
        raise ValueError(
            f"Found {len(lead_names)} lead names for {signal_array.shape[1]} signal leads."
        )

    # Existing statistical features are kept: mean, standard deviation, min,
    # max, and RMS amplitude for each filtered lead.
    rr_values = np.asarray([rr for _, rr in valid_rr_intervals], dtype=np.float64)
    mean_rr = float(np.mean(rr_values)) if rr_values.size else np.nan
    mean_hr = (
        60000.0 / mean_rr if np.isfinite(mean_rr) and mean_rr > 0.0 else np.nan
    )
    rr_values_json = json.dumps(rr_values.tolist())
    unavailable_intervals = np.full(signal_array.shape[1], np.nan, dtype=np.float64)
    return pd.DataFrame(
        {
            "lead": list(lead_names),
            "mean_amplitude_mv": np.mean(signal_array, axis=0),
            "standard_deviation_mv": np.std(signal_array, axis=0),
            "minimum_amplitude_mv": np.min(signal_array, axis=0),
            "maximum_amplitude_mv": np.max(signal_array, axis=0),
            "rms_amplitude_mv": np.sqrt(np.mean(np.square(signal_array), axis=0)),
            "r_peak_count": np.full(signal_array.shape[1], len(r_peaks), dtype=np.int64),
            "rr_intervals_ms": [rr_values_json] * signal_array.shape[1],
            "average_rr_interval_ms": np.full(signal_array.shape[1], mean_rr),
            "average_heart_rate_bpm": np.full(signal_array.shape[1], mean_hr),
            "r_peak_detection_lead": ["II"] * signal_array.shape[1],
            "pr_interval_ms": unavailable_intervals,
            "qrs_duration_ms": unavailable_intervals.copy(),
            "qt_interval_ms": unavailable_intervals.copy(),
            **{
                feature_name: [feature_value] * signal_array.shape[1]
                for feature_name, feature_value in hrv_features.items()
            },
        }
    )


def get_filtered_frequency_range(
    input_path: str | Path,
    fs: float,
) -> tuple[float, float]:
    """Read stored filter cutoffs, or safely use the measurable Nyquist range."""
    nyquist = fs / 2.0
    low_hz, high_hz = 0.0, nyquist
    with np.load(input_path, allow_pickle=False) as archive:
        if "lowcut_hz" in archive.files and "highcut_hz" in archive.files:
            low_hz = float(np.asarray(archive["lowcut_hz"]).item())
            high_hz = float(np.asarray(archive["highcut_hz"]).item())
    if not np.isfinite(low_hz) or low_hz < 0.0:
        low_hz = 0.0
    if not np.isfinite(high_hz) or high_hz > nyquist:
        high_hz = nyquist
    if high_hz <= low_hz:
        raise ValueError(
            f"Invalid filtered frequency range {low_hz:g}-{high_hz:g} Hz "
            f"for Nyquist frequency {nyquist:g} Hz."
        )
    return low_hz, high_hz


def calculate_frequency_features(
    ecg: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    low_hz: float,
    high_hz: float,
) -> tuple[pd.DataFrame, list[tuple[np.ndarray, np.ndarray]]]:
    """Calculate Welch PSD, dominant frequency, entropy, and total band power."""
    signal_array = np.asarray(ecg, dtype=np.float64)
    if signal_array.ndim != 2 or signal_array.shape[1] != len(lead_names):
        raise ValueError(
            f"Expected ECG shape (samples, {len(lead_names)} leads), got {signal_array.shape}."
        )
    if signal_array.shape[0] < 2:
        raise ValueError("At least two samples per lead are required for PSD.")
    if not np.all(np.isfinite(signal_array)):
        raise ValueError("ECG signal contains NaN or infinite values.")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    # Welch averages overlapping periodograms to produce a stable PSD estimate.
    nperseg = min(2048, signal_array.shape[0])
    feature_rows = []
    spectra: list[tuple[np.ndarray, np.ndarray]] = []
    for lead_index, lead_name in enumerate(lead_names):
        frequencies, psd = sp_signal.welch(
            signal_array[:, lead_index],
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
        spectra.append((frequencies, psd))

        # Compute summaries only in the filter's stored passband and exclude DC.
        band_mask = (
            (frequencies >= low_hz)
            & (frequencies <= high_hz)
            & (frequencies > 0.0)
        )
        band_frequencies = frequencies[band_mask]
        band_psd = psd[band_mask]
        if band_psd.size >= 2:
            total_power = float(np.trapezoid(band_psd, band_frequencies))
            psd_sum = float(np.sum(band_psd))
            if psd_sum > 0.0 and np.isfinite(psd_sum):
                probabilities = band_psd / psd_sum
                nonzero_probabilities = probabilities[probabilities > 0.0]
                entropy = float(
                    -np.sum(nonzero_probabilities * np.log(nonzero_probabilities))
                    / np.log(band_psd.size)
                ) if band_psd.size > 1 else np.nan
                dominant_frequency = float(
                    band_frequencies[int(np.argmax(band_psd))]
                )
            else:
                entropy = np.nan
                dominant_frequency = np.nan
        else:
            total_power = np.nan
            entropy = np.nan
            dominant_frequency = np.nan

        feature_rows.append(
            {
                "lead": lead_name,
                "dominant_frequency_hz": dominant_frequency,
                "spectral_entropy_normalized": entropy,
                "total_spectral_power_mv2": total_power,
                "power_frequency_range_low_hz": low_hz,
                "power_frequency_range_high_hz": high_hz,
                "psd_frequency_resolution_hz": float(frequencies[1] - frequencies[0]),
                "psd_nperseg_samples": nperseg,
                "spectral_status": (
                    "available"
                    if np.isfinite(total_power) and np.isfinite(entropy)
                    else "insufficient_power_bins"
                ),
            }
        )

    return pd.DataFrame(feature_rows), spectra


def plot_r_peak_detection(
    ecg: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    r_peaks: np.ndarray,
    detection_lead: str = "II",
    output_path: str | Path = DEFAULT_R_PEAK_PLOT_PATH,
) -> Path:
    """Plot all leads with already-detected R-peak locations."""
    signal_array = np.asarray(ecg, dtype=np.float64)
    time_seconds = np.arange(signal_array.shape[0], dtype=np.float64) / fs
    peak_times = np.asarray(r_peaks, dtype=np.float64) / fs
    n_leads = signal_array.shape[1]
    n_columns = 2
    n_rows = int(np.ceil(n_leads / n_columns))
    detection_index = next(
        (
            index
            for index, name in enumerate(lead_names)
            if name.strip().upper() == detection_lead.strip().upper()
        ),
        0,
    )
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(15, 2.2 * n_rows),
        sharex=True,
        constrained_layout=True,
    )
    axes_flat = np.asarray(axes).reshape(-1)

    for index, lead_name in enumerate(lead_names):
        ax = axes_flat[index]
        ax.plot(time_seconds, signal_array[:, index], color="#1f4e79", linewidth=0.8)
        if r_peaks.size:
            for peak_time in peak_times:
                ax.axvline(peak_time, color="#d62728", linewidth=0.6, alpha=0.2)
            if index == detection_index:
                valid_peaks = np.asarray(r_peaks, dtype=np.int64)
                ax.scatter(
                    peak_times,
                    signal_array[valid_peaks, index],
                    color="#d62728",
                    marker="o",
                    s=22,
                    zorder=3,
                    label="Detected R-peak",
                )
        ax.set_title(f"Lead {lead_name}", loc="left", fontsize=9, fontweight="bold")
        ax.set_ylabel("Amplitude (mV)", fontsize=8)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
        if index == detection_index and r_peaks.size:
            ax.legend(loc="upper right", fontsize=8)

    for ax in axes_flat[n_leads:]:
        ax.axis("off")
    for ax in axes_flat[max(0, n_leads - n_columns) : n_leads]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(
        f"Detected R-peaks from waveform CSV (lead: {detection_lead} | {fs:g} Hz)",
        fontsize=12,
        fontweight="bold",
    )

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=150)
    plt.close(fig)
    return output_file


def plot_frequency_spectra(
    spectra: Sequence[tuple[np.ndarray, np.ndarray]],
    frequency_features: pd.DataFrame,
    lead_names: Sequence[str],
    low_hz: float,
    high_hz: float,
    output_path: str | Path = DEFAULT_FREQUENCY_PLOT_PATH,
) -> Path:
    """Visualize each lead's Welch PSD in the available filtered band."""
    n_leads = len(lead_names)
    n_columns = 2
    n_rows = int(np.ceil(n_leads / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(14, 2.4 * n_rows),
        sharex=True,
        constrained_layout=True,
    )
    axes_flat = np.asarray(axes).reshape(-1)

    for index, (lead_name, (frequencies, psd)) in enumerate(zip(lead_names, spectra)):
        ax = axes_flat[index]
        mask = (frequencies >= low_hz) & (frequencies <= high_hz)
        ax.plot(frequencies[mask], psd[mask], color="#1f4e79", linewidth=0.9)
        dominant = float(frequency_features.iloc[index]["dominant_frequency_hz"])
        if np.isfinite(dominant):
            ax.axvline(
                dominant,
                color="#d62728",
                linestyle="--",
                linewidth=0.9,
                label=f"Dominant {dominant:.2f} Hz",
            )
            ax.legend(loc="upper right", fontsize=7)
        ax.set_title(f"Lead {lead_name}", loc="left", fontsize=9, fontweight="bold")
        ax.set_ylabel("PSD (mV^2/Hz)", fontsize=8)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)

    for ax in axes_flat[n_leads:]:
        ax.axis("off")
    for ax in axes_flat[max(0, n_leads - n_columns) : n_leads]:
        ax.set_xlabel("Frequency (Hz)")
    fig.suptitle(
        f"Welch Power Spectral Density by Lead ({low_hz:g}-{high_hz:g} Hz)",
        fontsize=12,
        fontweight="bold",
    )

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=150)
    plt.close(fig)
    return output_file


def main() -> None:
    """Build features using saved R detections, RR validation, and filtered signals."""
    ecg, _raw_ecg, fs, lead_names = load_preprocessed_ecg()
    r_peaks = load_detected_r_peaks(DEFAULT_R_PEAKS_PATH, ecg.shape[0])
    valid_rr_intervals = load_valid_rr_intervals(
        DEFAULT_INTERVALS_PATH,
        r_peaks,
        fs,
    )
    hrv_features = calculate_time_domain_hrv(valid_rr_intervals)
    report = extract_features(
        ecg,
        lead_names,
        r_peaks,
        valid_rr_intervals,
        hrv_features,
    )

    low_hz, high_hz = get_filtered_frequency_range(DEFAULT_INPUT_PATH, fs)
    frequency_features, spectra = calculate_frequency_features(
        ecg,
        fs,
        lead_names,
        low_hz,
        high_hz,
    )

    r_peak_plot = plot_r_peak_detection(ecg, fs, lead_names, r_peaks)
    features_path = Path(DEFAULT_FEATURES_PATH)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(features_path, index=False, float_format="%.8g")
    frequency_path = Path(DEFAULT_FREQUENCY_FEATURES_PATH)
    frequency_path.parent.mkdir(parents=True, exist_ok=True)
    frequency_features.to_csv(frequency_path, index=False, float_format="%.8g")
    frequency_plot = plot_frequency_spectra(
        spectra,
        frequency_features,
        lead_names,
        low_hz,
        high_hz,
    )

    print("=== ECG Feature Extraction Summary ===")
    print(f"Sampling frequency: {fs:g} Hz")
    print(f"Signal dimensions: {ecg.shape} (samples, leads)")
    print(f"R-peaks loaded from waveform CSV: {len(r_peaks)}")
    print(f"Validated RR intervals used for HRV: {hrv_features['hrv_valid_rr_count']}")
    print(f"Adjacent RR differences used: {hrv_features['hrv_successive_difference_count']}")
    print(f"HRV status: {hrv_features['hrv_status']}")
    print(f"Limitation: {hrv_features['hrv_limitation']}")
    for feature_name in (
        "mean_rr_interval_ms",
        "sdnn_ms",
        "rmssd_ms",
        "pnn50_percent",
        "heart_rate_bpm",
    ):
        value = float(hrv_features[feature_name])
        unit = "%" if feature_name == "pnn50_percent" else (
            " BPM" if feature_name == "heart_rate_bpm" else " ms"
        )
        print(
            f"{feature_name}: {value:.3f}{unit}"
            if np.isfinite(value)
            else f"{feature_name}: unavailable"
        )

    print("\nBasic amplitude features by lead:")
    print(
        report[
            [
                "lead",
                "mean_amplitude_mv",
                "standard_deviation_mv",
                "minimum_amplitude_mv",
                "maximum_amplitude_mv",
                "rms_amplitude_mv",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print(f"\nFrequency features ({low_hz:g}-{high_hz:g} Hz):")
    print(
        frequency_features[
            [
                "lead",
                "dominant_frequency_hz",
                "spectral_entropy_normalized",
                "total_spectral_power_mv2",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6g}")
    )
    print("\nLF/HF ratio: not calculated (10-second record is too short).")
    print(f"Saved feature report: {features_path}")
    print(f"Saved frequency features: {frequency_path}")
    print(f"Saved R-peak plot: {r_peak_plot}")
    print(f"Saved PSD visualization: {frequency_plot}")


if __name__ == "__main__":
    main()
