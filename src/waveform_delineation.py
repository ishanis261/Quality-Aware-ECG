"""Detect and plot PQRST wave locations on the preprocessed ECG lead II."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import neurokit2 as nk
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_preprocessed.npz"
DEFAULT_CSV_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_waveform_delineation.csv"
)
DEFAULT_PLOT_PATH = (
    PROJECT_ROOT / "outputs" / "plots" / "pqrst_waveform_detection.png"
)

WAVE_DELINEATION_KEYS = {
    "P": "ECG_P_Peaks",
    "Q": "ECG_Q_Peaks",
    "S": "ECG_S_Peaks",
    "T": "ECG_T_Peaks",
}
WAVE_STYLES = {
    "P": {"color": "#1f77b4", "marker": "o"},
    "Q": {"color": "#2ca02c", "marker": "v"},
    "R": {"color": "#d62728", "marker": "*"},
    "S": {"color": "#9467bd", "marker": "x"},
    "T": {"color": "#ff7f0e", "marker": "s"},
}
CSV_COLUMNS = [
    "lead",
    "beat_number",
    "wave_name",
    "sample_index",
    "time_seconds",
    "matched_r_peak_sample",
    "pqrst_peak_status",
]
MINIMUM_PEAK_DETECTION_SECONDS = 0.75


def load_preprocessed_ecg(
    input_path: str | Path = DEFAULT_INPUT_PATH,
) -> tuple[np.ndarray, float, list[str], int]:
    """Load signal, sampling frequency, and lead names; find lead II by name."""
    file_path = Path(input_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Preprocessed ECG file not found: {file_path}")

    try:
        with np.load(file_path, allow_pickle=False) as archive:
            required_keys = {"signal", "fs", "lead_names"}
            missing_keys = required_keys.difference(archive.files)
            if missing_keys:
                raise ValueError(
                    "Preprocessed ECG file is missing required keys: "
                    + ", ".join(sorted(missing_keys))
                )
            ecg = np.asarray(archive["signal"], dtype=np.float64)
            fs_value = np.asarray(archive["fs"])
            lead_names_value = np.asarray(archive["lead_names"])
    except (OSError, EOFError) as exc:
        raise ValueError(f"Could not read preprocessed ECG file {file_path}: {exc}") from exc

    if ecg.ndim != 2 or ecg.shape[0] == 0 or ecg.shape[1] == 0:
        raise ValueError(
            f"'signal' must have shape (samples, leads) with nonzero dimensions; got {ecg.shape}."
        )
    if not np.all(np.isfinite(ecg)):
        raise ValueError("'signal' contains NaN or infinite values.")
    if fs_value.size != 1:
        raise ValueError(f"'fs' must contain one sampling frequency, got {fs_value.shape}.")
    fs = float(fs_value.reshape(-1)[0])
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    lead_names = [str(name) for name in lead_names_value.reshape(-1).tolist()]
    if len(lead_names) != ecg.shape[1]:
        raise ValueError(
            f"Found {len(lead_names)} lead names for {ecg.shape[1]} signal columns."
        )
    lead_ii_indices = [
        index for index, name in enumerate(lead_names) if name.strip().upper() == "II"
    ]
    if not lead_ii_indices:
        raise ValueError("Lead II was not found in the NPZ 'lead_names' array.")
    if len(lead_ii_indices) > 1:
        raise ValueError("Multiple lead II entries were found; cannot select unambiguously.")

    return ecg, fs, lead_names, lead_ii_indices[0]


def _valid_sample_indices(values: Any, sample_count: int) -> list[int]:
    """Keep only real, finite, in-range sample indices returned by NeuroKit2."""
    if values is None:
        return []

    valid: list[int] = []
    for value in np.asarray(values, dtype=object).reshape(-1):
        if value is None:
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if (
            np.isfinite(numeric_value)
            and numeric_value.is_integer()
            and 0 <= numeric_value < sample_count
        ):
            valid.append(int(numeric_value))
    return valid


def _aligned_sample_indices(
    values: Any,
    beat_count: int,
    sample_count: int,
) -> list[int | None]:
    """Keep wave positions aligned to R beats and retain missing detections."""
    aligned: list[int | None] = [None] * beat_count
    if values is None:
        return aligned

    for beat_index, value in enumerate(
        np.asarray(values, dtype=object).reshape(-1)[:beat_count]
    ):
        if value is None:
            continue
        try:
            sample_index = float(value)
        except (TypeError, ValueError):
            continue
        if (
            np.isfinite(sample_index)
            and sample_index.is_integer()
            and 0 <= sample_index < sample_count
        ):
            aligned[beat_index] = int(sample_index)
    return aligned


def _nearest_candidate_in_window(
    candidates: list[int],
    low: float,
    high: float,
    target: float,
) -> int | None:
    """Return the candidate nearest ``target`` inside ``[low, high]``."""
    if not candidates:
        return None
    if not (np.isfinite(low) and np.isfinite(high) and np.isfinite(target)):
        return None
    if high < low:
        return None
    in_window = [candidate for candidate in candidates if low <= candidate <= high]
    if not in_window:
        return None
    return min(in_window, key=lambda candidate: (abs(candidate - target), candidate))


def _window_matched_wave_samples(
    candidates: list[int],
    r_peaks: list[int],
    qrs_onsets: list[int | None],
    qrs_offsets: list[int | None],
    fs: float,
    sample_count: int,
    wave_name: str,
) -> list[int | None]:
    """Assign Q/S/T candidates to beats with the project's beat windows.

    Candidates are matched per beat by proximity to established windows
    around QRS boundaries instead of by list position, so a missing or extra
    detection for one beat cannot shift every later beat's landmark. Beats
    without a candidate inside their window remain ``None``.
    """
    matched: list[int | None] = [None] * len(r_peaks)
    for beat_index, r_peak in enumerate(r_peaks):
        onset = qrs_onsets[beat_index] if beat_index < len(qrs_onsets) else None
        offset = qrs_offsets[beat_index] if beat_index < len(qrs_offsets) else None
        if wave_name == "Q":
            low = onset - 0.002 * fs if onset is not None else r_peak - 0.160 * fs
            high = float(r_peak)
            target = (low + high) / 2.0
        elif wave_name == "S":
            low = float(r_peak)
            high = float(offset) if offset is not None and offset >= r_peak else r_peak + 0.070 * fs
            target = (low + high) / 2.0
        elif wave_name == "T":
            base_offset = (
                float(offset)
                if offset is not None and offset >= r_peak
                else r_peak + 0.070 * fs
            )
            if beat_index + 1 < len(r_peaks):
                rr_samples = r_peaks[beat_index + 1] - r_peak
            elif beat_index > 0:
                rr_samples = r_peak - r_peaks[beat_index - 1]
            else:
                rr_samples = int(round(0.800 * fs))
            if rr_samples <= 0:
                rr_samples = int(round(0.800 * fs))
            low = base_offset
            high = base_offset + 0.350 * rr_samples
            if beat_index + 1 < len(r_peaks):
                high = min(high, r_peaks[beat_index + 1] - 0.050 * fs)
            if high <= low:
                high = low + 0.350 * rr_samples
            target = base_offset + 0.200 * fs
        else:
            return matched
        low = max(0.0, min(float(sample_count - 1), low))
        high = max(0.0, min(float(sample_count - 1), high))
        matched[beat_index] = _nearest_candidate_in_window(
            candidates, low, high, max(low, min(high, target))
        )
    return matched


def delineate_pqrst(
    lead_ii: np.ndarray,
    fs: float,
) -> dict[str, list[int | None]]:
    """Detect R-peaks and use DWT to delineate waves on filtered lead II.

    P peaks keep the existing beat-index alignment (they are explicitly
    re-matched to R peaks during interval extraction). Q, S, and T peaks are
    instead assigned to beats by the QRS-boundary windows in
    :func:`_window_matched_wave_samples`, so one beat's missing detection
    cannot shift later beats' landmarks.
    """
    ecg = np.asarray(lead_ii, dtype=np.float64)
    if ecg.ndim != 1:
        raise ValueError(f"Expected a one-dimensional lead II signal, got {ecg.shape}.")
    if ecg.size < 3:
        raise ValueError("At least 3 lead II samples are required for peak detection.")
    if not np.all(np.isfinite(ecg)):
        raise ValueError("Lead II signal contains NaN or infinite values.")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    detected: dict[str, list[int | None]] = {
        wave_name: [] for wave_name in ("P", "Q", "R", "S", "T")
    }
    # NeuroKit2's default peak method uses a 0.75-second averaging window.
    # Shorter excerpts cannot support that window, so return no invented peaks.
    if ecg.size < int(np.ceil(MINIMUM_PEAK_DETECTION_SECONDS * fs)):
        warnings.warn(
            "Lead II is shorter than NeuroKit2's peak-detection averaging window; "
            "no wave positions were returned.",
            RuntimeWarning,
            stacklevel=2,
        )
        return detected

    # This argument is the preprocessed bandpass-filtered signal, not raw_signal.
    # Give NeuroKit2 a copy so its processing cannot alter the loaded ECG array.
    signal_for_detection = ecg.copy()
    _, peak_info = nk.ecg_peaks(
        signal_for_detection,
        sampling_rate=fs,
        method="elgendi2010",
    )
    r_peaks = _valid_sample_indices(
        peak_info.get("ECG_R_Peaks"),
        sample_count=ecg.size,
    )

    detected["R"] = list(r_peaks)
    for wave_name in WAVE_DELINEATION_KEYS:
        detected[wave_name] = [None] * len(r_peaks)

    # DWT delineation requires detected R-peaks. If none are available, leave
    # the other wave lists empty rather than attempting to infer their locations.
    if r_peaks:
        try:
            _, delineation = nk.ecg_delineate(
                signal_for_detection,
                rpeaks=np.asarray(r_peaks, dtype=np.int64),
                sampling_rate=fs,
                method="dwt",
                show=False,
            )
        except ValueError as exc:
            if "too small to be segmented" not in str(exc):
                raise
            warnings.warn(
                "NeuroKit2 DWT could not segment this short ECG excerpt; "
                "P/Q/S/T positions are unavailable.",
                RuntimeWarning,
                stacklevel=2,
            )
            return detected
        detected["P"] = _aligned_sample_indices(
            delineation.get(WAVE_DELINEATION_KEYS["P"]),
            beat_count=len(r_peaks),
            sample_count=ecg.size,
        )
        qrs_onsets = _aligned_sample_indices(
            delineation.get("ECG_R_Onsets"),
            beat_count=len(r_peaks),
            sample_count=ecg.size,
        )
        qrs_offsets = _aligned_sample_indices(
            delineation.get("ECG_R_Offsets"),
            beat_count=len(r_peaks),
            sample_count=ecg.size,
        )
        for wave_name in ("Q", "S", "T"):
            candidates = _valid_sample_indices(
                delineation.get(WAVE_DELINEATION_KEYS[wave_name]),
                sample_count=ecg.size,
            )
            detected[wave_name] = _window_matched_wave_samples(
                candidates,
                r_peaks,
                qrs_onsets,
                qrs_offsets,
                fs,
                ecg.size,
                wave_name,
            )

    return detected


def create_waveform_table(
    detected_waves: dict[str, list[int]],
    fs: float,
    lead_name: str = "II",
) -> pd.DataFrame:
    """Convert detected sample indices to time and return a CSV-ready table."""
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    rows = []
    r_peaks = detected_waves.get("R", [])
    for beat_index, r_peak in enumerate(r_peaks):
        if r_peak is None:
            continue
        peak_set_complete = all(
            beat_index < len(detected_waves.get(wave_name, []))
            and detected_waves[wave_name][beat_index] is not None
            for wave_name in ("P", "Q", "R", "S", "T")
        )
        peak_set_status = (
            "complete_peak_set" if peak_set_complete else "incomplete_peak_set"
        )
        for wave_name in ("P", "Q", "R", "S", "T"):
            wave_samples = detected_waves.get(wave_name, [])
            sample_index = wave_samples[beat_index] if beat_index < len(wave_samples) else None
            # Every emitted P/Q/S/T is linked to this beat's actual R peak.
            if sample_index is None:
                continue
            rows.append(
                {
                    "lead": lead_name,
                    "beat_number": beat_index + 1,
                    "wave_name": wave_name,
                    "sample_index": int(sample_index),
                    "time_seconds": float(sample_index / fs),
                    "matched_r_peak_sample": int(r_peak),
                    "pqrst_peak_status": peak_set_status,
                }
            )
    wave_order = ("P", "Q", "R", "S", "T")
    rows.sort(
        key=lambda row: (
            row["sample_index"],
            wave_order.index(row["wave_name"]),
        )
    )
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def save_waveform_plot(
    lead_ii: np.ndarray,
    fs: float,
    detected_waves: dict[str, list[int]],
    output_path: str | Path = DEFAULT_PLOT_PATH,
) -> Path:
    """Plot the unchanged lead II waveform with each returned PQRST peak."""
    ecg = np.asarray(lead_ii, dtype=np.float64)
    time_seconds = np.arange(ecg.size, dtype=np.float64) / fs

    fig, ax = plt.subplots(figsize=(15, 5), constrained_layout=True)
    ax.plot(time_seconds, ecg, color="#263746", linewidth=0.85, label="Lead II ECG")

    for wave_name in ("P", "Q", "R", "S", "T"):
        sample_indices = detected_waves.get(wave_name, [])
        valid_indices = [index for index in sample_indices if index is not None]
        if valid_indices:
            indices = np.asarray(valid_indices, dtype=np.int64)
            ax.scatter(
                time_seconds[indices],
                ecg[indices],
                color=WAVE_STYLES[wave_name]["color"],
                marker=WAVE_STYLES[wave_name]["marker"],
                s=58 if wave_name == "R" else 38,
                zorder=3,
            )

    # Include every wave in the legend even when NeuroKit2 did not detect it.
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=WAVE_STYLES[wave_name]["color"],
            marker=WAVE_STYLES[wave_name]["marker"],
            linestyle="None",
            label=f"{wave_name}-peak",
        )
        for wave_name in ("P", "Q", "R", "S", "T")
    ]
    legend_handles.insert(
        0,
        Line2D([0], [0], color="#263746", linewidth=0.85, label="Lead II ECG"),
    )
    ax.legend(handles=legend_handles, loc="upper right", ncol=3)
    ax.set_title(f"Lead II PQRST Wave Detection ({fs:g} Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.set_xlim(0.0, ecg.size / fs)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    plot_path = Path(output_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def main() -> None:
    """Run NeuroKit2 peak detection and DWT delineation on the stored lead II."""
    ecg, fs, lead_names, lead_ii_index = load_preprocessed_ecg()
    # Use the lead II column resolved from lead_names, not an assumed index.
    lead_ii = ecg[:, lead_ii_index].copy()
    detected_waves = delineate_pqrst(lead_ii, fs)
    waveform_table = create_waveform_table(detected_waves, fs, lead_names[lead_ii_index])

    csv_path = Path(DEFAULT_CSV_PATH)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    waveform_table.to_csv(csv_path, index=False, float_format="%.8g")
    plot_path = save_waveform_plot(lead_ii, fs, detected_waves)

    print("=== NeuroKit2 PQRST Waveform Delineation ===")
    print(f"NeuroKit2 version: {nk.__version__}")
    print(f"Lead: {lead_names[lead_ii_index]} (column {lead_ii_index})")
    print(f"Sampling frequency: {fs:g} Hz")
    print(f"Signal duration: {lead_ii.size / fs:.2f} s")
    for wave_name in ("P", "Q", "R", "S", "T"):
        count = sum(sample is not None for sample in detected_waves[wave_name])
        print(f"Detected {wave_name}-waves: {count}")
    print("Non-R detections are stored only when matched to an R-peak in the same beat.")
    print(f"Saved waveform table: {csv_path}")
    print(f"Saved waveform plot:  {plot_path}")


if __name__ == "__main__":
    main()
