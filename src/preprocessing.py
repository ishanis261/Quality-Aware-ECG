"""ECG signal preprocessing pipeline for PTB-XL 12-lead recordings (500 Hz).

Implements zero-phase 4th-order Butterworth bandpass filtering (0.5-40 Hz)
using second-order sections (``scipy.signal.sosfiltfilt``), evaluates 50 Hz
power-line attenuation, saves the processed signal to ``data/processed/``,
and generates an original-vs-processed comparison plot in ``outputs/plots/``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

# Support running either as `python -m src.preprocessing` or `python src/preprocessing.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ecg_loader import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    DEFAULT_RECORD_PATH,
    load_ecg_record,
)

DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_preprocessed.npz"
DEFAULT_COMPARISON_PLOT_PATH = (
    PROJECT_ROOT / "outputs" / "plots" / "preprocessing_comparison.png"
)

LOWCUT_HZ = 0.5
HIGHCUT_HZ = 40.0
FILTER_ORDER = 4
POWERLINE_HZ = 50.0


def design_bandpass_filter(
    fs: float,
    lowcut_hz: float = LOWCUT_HZ,
    highcut_hz: float = HIGHCUT_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Design a Butterworth bandpass filter in second-order sections (SOS) form."""
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}.")
    nyquist = fs / 2.0
    if not (0.0 < lowcut_hz < highcut_hz < nyquist):
        raise ValueError(
            f"Invalid cutoff frequencies [{lowcut_hz}, {highcut_hz}] Hz for fs={fs} Hz "
            f"(must satisfy 0 < lowcut < highcut < {nyquist} Hz)."
        )
    if order < 1:
        raise ValueError(f"Filter order must be >= 1, got {order}.")

    sos = sp_signal.butter(
        N=order,
        Wn=[lowcut_hz, highcut_hz],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return sos


def preprocess_ecg_signal(
    raw_signal: np.ndarray,
    fs: float,
    lowcut_hz: float = LOWCUT_HZ,
    highcut_hz: float = HIGHCUT_HZ,
    order: int = FILTER_ORDER,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply zero-phase Butterworth bandpass filtering to all 12 ECG leads.

    Note on 50 Hz power-line interference:
        Applying a 4th-order Butterworth bandpass filter (0.5-40 Hz) via
        ``sosfiltfilt`` performs forward and backward passes (effective 8th-order
        magnitude response). At 50 Hz (above the 40 Hz high cutoff), this
        already provides substantial attenuation. Therefore, a separate 50 Hz
        notch filter is NOT applied by default; evaluate residual 50 Hz power
        with ``evaluate_powerline_attenuation`` before adding one, as redundant
        filtering does not provide extra benefit when 50 Hz is already suppressed.
    """
    signal_arr = np.asarray(raw_signal, dtype=np.float64)
    if signal_arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG array (n_samples, n_leads), got {signal_arr.shape}.")
    if not np.all(np.isfinite(signal_arr)):
        raise ValueError("Input raw ECG signal contains NaN or infinite values.")

    sos = design_bandpass_filter(
        fs=fs,
        lowcut_hz=lowcut_hz,
        highcut_hz=highcut_hz,
        order=order,
    )

    # Filter along time axis (axis=0) across all leads simultaneously
    processed_signal = sp_signal.sosfiltfilt(sos, signal_arr, axis=0)
    return processed_signal, sos


def evaluate_powerline_attenuation(
    sos: np.ndarray,
    raw_signal: np.ndarray,
    processed_signal: np.ndarray,
    fs: float,
    powerline_hz: float = POWERLINE_HZ,
) -> dict[str, float | bool]:
    """Evaluate theoretical and empirical attenuation near 50 Hz.

    Because ``sosfiltfilt`` applies the SOS filter twice (forward + backward),
    the zero-phase magnitude response is ``|H(f)|^2``.
    """
    _, h = sp_signal.sosfreqz(sos, worN=[powerline_hz], fs=fs)
    single_pass_mag = float(np.abs(h[0]))
    zero_phase_mag = single_pass_mag**2
    attenuation_db = float(-20.0 * np.log10(max(zero_phase_mag, 1e-15)))

    # Measure empirical signal power in the 49-51 Hz band via Welch PSD
    freqs, psd_raw = sp_signal.welch(raw_signal, fs=fs, nperseg=min(1024, raw_signal.shape[0]), axis=0)
    _, psd_proc = sp_signal.welch(processed_signal, fs=fs, nperseg=min(1024, processed_signal.shape[0]), axis=0)
    band_mask = (freqs >= powerline_hz - 1.0) & (freqs <= powerline_hz + 1.0)

    raw_band_power = float(np.mean(psd_raw[band_mask])) if np.any(band_mask) else 0.0
    proc_band_power = float(np.mean(psd_proc[band_mask])) if np.any(band_mask) else 0.0
    if raw_band_power > 0 and proc_band_power > 0:
        empirical_reduction_db = float(10.0 * np.log10(raw_band_power / proc_band_power))
    else:
        empirical_reduction_db = float("inf") if proc_band_power == 0.0 else 0.0

    # A separate notch filter is unnecessary if zero-phase attenuation >= 12 dB
    # and residual 50 Hz-band power is strongly suppressed.
    separate_notch_needed = attenuation_db < 12.0

    print("=== 50 Hz Power-Line Interference Evaluation ===")
    print(f"Single-pass filter gain at {powerline_hz:g} Hz : {single_pass_mag:.4f}")
    print(f"Zero-phase (sosfiltfilt) gain at {powerline_hz:g} Hz : {zero_phase_mag:.4f}")
    print(f"Theoretical zero-phase attenuation  : {attenuation_db:.2f} dB")
    print(f"Mean 49-51 Hz PSD (raw -> processed): {raw_band_power:.3e} -> {proc_band_power:.3e} mV^2/Hz")
    print(f"Empirical 49-51 Hz reduction        : {empirical_reduction_db:.2f} dB")
    print(
        "Separate 50 Hz notch filter needed? : "
        f"{'YES' if separate_notch_needed else 'NO (0.5-40 Hz sosfiltfilt already attenuates 50 Hz)'}"
    )

    return {
        "single_pass_gain": single_pass_mag,
        "zero_phase_gain": zero_phase_mag,
        "theoretical_attenuation_db": attenuation_db,
        "raw_band_power": raw_band_power,
        "processed_band_power": proc_band_power,
        "empirical_reduction_db": empirical_reduction_db,
        "separate_notch_needed": separate_notch_needed,
    }


def verify_processed_ecg(
    processed_signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
) -> dict[str, object]:
    """Verify shape, sampling rate, duration, and numerical validity."""
    if processed_signal.ndim != 2:
        raise ValueError(f"Expected 2D processed signal, got shape {processed_signal.shape}.")

    n_samples, n_leads = processed_signal.shape
    duration_sec = n_samples / fs
    has_nan = bool(np.isnan(processed_signal).any())
    has_inf = bool(np.isinf(processed_signal).any())
    all_finite = not (has_nan or has_inf)

    checks_passed = (
        fs == 500.0
        and n_leads == 12
        and n_samples == 5000
        and np.isclose(duration_sec, 10.0)
        and all_finite
    )

    print("=== Processed ECG Verification ===")
    print(f"Sampling frequency : {fs:g} Hz")
    print(f"Number of leads    : {n_leads} ({', '.join(lead_names)})")
    print(f"Number of samples  : {n_samples}")
    print(f"Duration           : {duration_sec:.2f} s")
    print(f"Signal shape       : {processed_signal.shape}")
    print(f"Contains NaN       : {has_nan}")
    print(f"Contains Inf       : {has_inf}")
    print(f"All checks passed  : {'YES' if checks_passed else 'NO'}")

    if not all_finite:
        raise ValueError("Processed ECG signal contains NaN or infinite values.")

    return {
        "fs": fs,
        "n_leads": n_leads,
        "n_samples": n_samples,
        "duration_sec": duration_sec,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "checks_passed": checks_passed,
    }


def save_processed_ecg(
    output_path: str | Path,
    raw_signal: np.ndarray,
    processed_signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    units: Sequence[str],
    record_path: str,
    lowcut_hz: float = LOWCUT_HZ,
    highcut_hz: float = HIGHCUT_HZ,
    order: int = FILTER_ORDER,
    attenuation_50hz_db: float | None = None,
) -> Path:
    """Save raw and preprocessed ECG signals with filter metadata."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    raw_arr = np.asarray(raw_signal, dtype=np.float64)
    processed_arr = np.asarray(processed_signal, dtype=np.float64)
    if raw_arr.shape != processed_arr.shape:
        raise ValueError(
            f"Raw and processed signal shapes must match, got "
            f"{raw_arr.shape} and {processed_arr.shape}."
        )
    if not np.all(np.isfinite(raw_arr)):
        raise ValueError("Raw ECG signal contains NaN or infinite values.")
    if not np.all(np.isfinite(processed_arr)):
        raise ValueError("Processed ECG signal contains NaN or infinite values.")

    np.savez(
        out_file,
        raw_signal=raw_arr,
        signal=processed_arr,
        fs=np.float64(fs),
        lead_names=np.asarray(list(lead_names)),
        units=np.asarray(list(units)),
        record_path=np.asarray(record_path),
        filter_type=np.asarray("butterworth_bandpass"),
        filter_order=np.int64(order),
        lowcut_hz=np.float64(lowcut_hz),
        highcut_hz=np.float64(highcut_hz),
        zero_phase=np.bool_(True),
        filter_method=np.asarray("scipy.signal.sosfiltfilt"),
        notch_filter_applied=np.bool_(False),
        attenuation_50hz_db=np.float64(
            attenuation_50hz_db if attenuation_50hz_db is not None else np.nan
        ),
    )
    return out_file


def plot_preprocessing_comparison(
    raw_signal: np.ndarray,
    processed_signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    units: Sequence[str] | None = None,
    selected_leads: Sequence[str] = ("I", "II", "III", "V1"),
    output_path: str | Path = DEFAULT_COMPARISON_PLOT_PATH,
    record_label: str = DEFAULT_RECORD_PATH,
) -> Path:
    """Plot original vs. processed ECG waveforms for selected leads."""
    lead_to_idx = {name: i for i, name in enumerate(lead_names)}
    chosen = [lead for lead in selected_leads if lead in lead_to_idx]
    if not chosen:
        chosen = list(lead_names[: min(4, len(lead_names))])

    n_samples = raw_signal.shape[0]
    time_sec = np.arange(n_samples, dtype=np.float64) / fs
    lead_units = list(units) if units is not None else ["mV"] * len(lead_names)

    fig, axes = plt.subplots(
        len(chosen),
        1,
        figsize=(14, 3.0 * len(chosen)),
        sharex=True,
        constrained_layout=True,
    )
    if len(chosen) == 1:
        axes = [axes]

    for ax, lead in zip(axes, chosen):
        idx = lead_to_idx[lead]
        unit = lead_units[idx] if idx < len(lead_units) and lead_units[idx] else "mV"

        ax.plot(
            time_sec,
            raw_signal[:, idx],
            color="#9aa5b1",
            linewidth=0.85,
            alpha=0.85,
            label="Original (raw)",
        )
        ax.plot(
            time_sec,
            processed_signal[:, idx],
            color="#0b5394",
            linewidth=1.05,
            label="Processed (0.5-40 Hz Butterworth)",
        )
        ax.set_title(f"Lead {lead}: Original vs. Preprocessed", fontsize=10, fontweight="bold", loc="left")
        ax.set_ylabel(f"Amplitude ({unit})", fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    fig.suptitle(
        f"ECG Preprocessing Comparison ({record_label} | 4th-order Butterworth 0.5-40 Hz, sosfiltfilt)",
        fontsize=12,
        fontweight="bold",
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def main() -> None:
    """Run preprocessing on the sample PTB-XL 500 Hz recording and verify outputs."""
    try:
        # 1. Load raw ECG using existing loader without modifying raw data
        loaded_signal, fs, lead_names, units = load_ecg_record(
            record_path=DEFAULT_RECORD_PATH,
            dataset_dir=DEFAULT_DATASET_DIR,
            return_units=True,
        )
        # 2. Preserve original signal in a separate variable
        original_signal = loaded_signal.copy()

        # 3-6. Apply 4th-order Butterworth bandpass (0.5-40 Hz) via zero-phase sosfiltfilt
        processed_signal, sos = preprocess_ecg_signal(
            raw_signal=original_signal,
            fs=fs,
            lowcut_hz=LOWCUT_HZ,
            highcut_hz=HIGHCUT_HZ,
            order=FILTER_ORDER,
        )

        # 5. Evaluate 50 Hz power-line interference suppression
        powerline_stats = evaluate_powerline_attenuation(
            sos=sos,
            raw_signal=original_signal,
            processed_signal=processed_signal,
            fs=fs,
            powerline_hz=POWERLINE_HZ,
        )

        # 9. Verify output dimensions, sampling rate, duration, and numerical validity
        verify_processed_ecg(processed_signal, fs, lead_names)

        # Confirm original signal remained unmodified
        max_raw_diff = float(np.max(np.abs(original_signal - loaded_signal)))
        print(f"Original signal preserved (max diff): {max_raw_diff:.1f}")

        # 7. Save processed ECG and filter metadata to data/processed/
        saved_npz = save_processed_ecg(
            output_path=DEFAULT_PROCESSED_PATH,
            raw_signal=original_signal,
            processed_signal=processed_signal,
            fs=fs,
            lead_names=lead_names,
            units=units,
            record_path=DEFAULT_RECORD_PATH,
            lowcut_hz=LOWCUT_HZ,
            highcut_hz=HIGHCUT_HZ,
            order=FILTER_ORDER,
            attenuation_50hz_db=float(powerline_stats["theoretical_attenuation_db"]),
        )
        print(f"Saved processed .npz: {saved_npz}")

        # 8. Save original-vs-processed comparison plot to outputs/plots/
        saved_plot = plot_preprocessing_comparison(
            raw_signal=original_signal,
            processed_signal=processed_signal,
            fs=fs,
            lead_names=lead_names,
            units=units,
            selected_leads=("I", "II", "III", "V1"),
            output_path=DEFAULT_COMPARISON_PLOT_PATH,
            record_label=DEFAULT_RECORD_PATH,
        )
        print(f"Saved comparison plot: {saved_plot}")

    except Exception as exc:
        print(f"ERROR during ECG preprocessing: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
