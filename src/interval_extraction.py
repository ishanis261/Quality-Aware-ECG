"""Extract per-beat ECG intervals using NeuroKit2 onset and offset markers.

Bazett QT correction is calculated as QT / sqrt(RR in seconds). Bazett's
formula can overcorrect at high heart rates and undercorrect at low heart
rates, so QTc values should be interpreted cautiously, especially at extremes.
"""

from __future__ import annotations

from collections.abc import Mapping
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ECG_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_preprocessed.npz"
DEFAULT_DELINEATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_waveform_delineation.csv"
)
DEFAULT_INTERVALS_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_intervals.csv"
DEFAULT_SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_interval_summary.csv"
)
DEFAULT_PLOT_PATH = PROJECT_ROOT / "outputs" / "plots" / "ecg_interval_measurements.png"

BOUNDARY_KEYS = {
    "p_onset": "ECG_P_Onsets",
    "p_offset": "ECG_P_Offsets",
    "qrs_onset": "ECG_R_Onsets",
    "qrs_offset": "ECG_R_Offsets",
    "t_onset": "ECG_T_Onsets",
    "t_offset": "ECG_T_Offsets",
}
INTERVAL_COLUMNS = {
    "RR": "rr_interval_ms",
    "PR": "pr_interval_ms",
    "QRS duration": "qrs_duration_ms",
    "QT": "qt_interval_ms",
    "QTc (Bazett)": "qtc_bazett_ms",
    "QTc (Fridericia)": "qtc_fridericia_ms",
}
BOUNDARY_NAMES = (
    "p_onset",
    "p_offset",
    "qrs_onset",
    "qrs_offset",
    "t_onset",
    "t_offset",
)
PR_LOW_OUTLIER_MAD_MULTIPLIER = 1.5
QT_MEDIAN_DEVIATION_LIMIT = 0.20
PER_BEAT_COLUMNS = [
    "lead",
    "beat_number",
    "r_peak_sample",
    "r_peak_time_seconds",
    "next_r_peak_sample",
    "next_r_peak_time_seconds",
    "p_peak_sample",
    "p_peak_matched_r_peak_sample",
    "p_wave_r_match_status",
    "p_onset_sample",
    "p_onset_time_seconds",
    "qrs_onset_sample",
    "qrs_onset_time_seconds",
    "qrs_offset_sample",
    "qrs_offset_time_seconds",
    "t_offset_sample",
    "t_offset_time_seconds",
    "rr_interval_ms",
    "pr_interval_ms",
    "pr_status",
    "pr_confidence",
    "qrs_duration_ms",
    "qrs_status",
    "qrs_confidence",
    "qrs_r_match_status",
    "qt_interval_ms",
    "qt_deviation_from_median_percent",
    "qtc_bazett_ms",
    "qtc_fridericia_ms",
    "qt_low_confidence",
    "qt_status",
    "qt_confidence",
    "beat_status",
    "rr_status",
]
RESEARCH_MEASUREMENT_COLUMNS = [
    "p_amplitude_mv",
    "q_amplitude_mv",
    "r_amplitude_mv",
    "s_amplitude_mv",
    "t_amplitude_mv",
    "st_j60_mv",
    "st_j80_mv",
    "st_measurement_status",
]


def load_inputs(
    ecg_path: str | Path = DEFAULT_ECG_PATH,
    delineation_path: str | Path = DEFAULT_DELINEATION_PATH,
) -> tuple[np.ndarray, float, list[str], int, pd.DataFrame]:
    """Load the preprocessed ECG and prior peak table, and locate lead II."""
    ecg_file = Path(ecg_path)
    if not ecg_file.is_file():
        raise FileNotFoundError(f"Preprocessed ECG file not found: {ecg_file}")
    try:
        with np.load(ecg_file, allow_pickle=False) as archive:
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
        raise ValueError(f"Could not read preprocessed ECG file {ecg_file}: {exc}") from exc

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
    if len(lead_ii_indices) != 1:
        raise ValueError(
            f"Expected exactly one lead II in 'lead_names', found {len(lead_ii_indices)}."
        )

    delineation_file = Path(delineation_path)
    if not delineation_file.is_file():
        raise FileNotFoundError(f"Waveform delineation CSV not found: {delineation_file}")
    delineation_table = pd.read_csv(delineation_file)
    required_columns = {"wave_name", "sample_index"}
    missing_columns = required_columns.difference(delineation_table.columns)
    if missing_columns:
        raise ValueError(
            "Waveform delineation CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if "lead" in delineation_table.columns:
        lead_mask = delineation_table["lead"].astype(str).str.strip().str.upper() == "II"
        delineation_table = delineation_table.loc[lead_mask].copy()

    return ecg, fs, lead_names, lead_ii_indices[0], delineation_table


def extract_r_peaks(
    delineation_table: pd.DataFrame,
    sample_count: int,
) -> np.ndarray:
    """Read valid R-peak sample indices from the existing delineation CSV."""
    wave_names = delineation_table["wave_name"].astype(str).str.strip().str.upper()
    r_rows = delineation_table.loc[wave_names == "R", "sample_index"]
    numeric_indices = pd.to_numeric(r_rows, errors="coerce").to_numpy(dtype=np.float64)

    valid_indices = [
        int(index)
        for index in numeric_indices
        if np.isfinite(index)
        and index.is_integer()
        and 0 <= index < sample_count
    ]
    # Sorting and de-duplicating ensures consecutive intervals are well-defined.
    return np.asarray(sorted(set(valid_indices)), dtype=np.int64)


def extract_p_peak_matches(
    delineation_table: pd.DataFrame,
    r_peaks: np.ndarray,
    sample_count: int,
) -> dict[int, tuple[int | None, str]]:
    """Map each recorded P peak to its explicitly associated R peak.

    The waveform table's ``matched_r_peak_sample`` is used instead of guessing
    a beat association from timing. If that field is absent or inconsistent,
    the PR result can still be calculated from boundaries but is marked low
    confidence.
    """
    matches = {
        int(r_peak): (None, "missing_match_metadata")
        for r_peak in r_peaks
    }
    if "matched_r_peak_sample" not in delineation_table.columns:
        return matches

    wave_names = delineation_table["wave_name"].astype(str).str.strip().str.upper()
    p_rows = delineation_table.loc[wave_names == "P"]
    r_peak_set = set(matches)
    grouped_p_peaks: dict[int, list[int]] = {}
    invalid_p_peak_r: set[int] = set()

    for _, row in p_rows.iterrows():
        matched_r = pd.to_numeric(
            pd.Series([row["matched_r_peak_sample"]]), errors="coerce"
        ).iloc[0]
        if (
            pd.isna(matched_r)
            or not float(matched_r).is_integer()
            or int(matched_r) not in r_peak_set
        ):
            continue
        matched_r = int(matched_r)

        p_peak = pd.to_numeric(pd.Series([row["sample_index"]]), errors="coerce").iloc[0]
        if (
            pd.isna(p_peak)
            or not float(p_peak).is_integer()
            or not 0 <= int(p_peak) < sample_count
        ):
            invalid_p_peak_r.add(matched_r)
            continue
        grouped_p_peaks.setdefault(matched_r, []).append(int(p_peak))

    for r_peak in matches:
        p_peaks = grouped_p_peaks.get(r_peak, [])
        if len(p_peaks) == 1:
            matches[r_peak] = (p_peaks[0], "matched_to_r_peak")
        elif len(p_peaks) > 1:
            matches[r_peak] = (None, "ambiguous_multiple_p_peaks")
        elif r_peak in invalid_p_peak_r:
            matches[r_peak] = (None, "invalid_p_peak_sample")
        else:
            matches[r_peak] = (None, "no_matched_p_peak")
    return matches


def _aligned_boundary_samples(
    values: Any,
    r_peaks: np.ndarray,
    sample_count: int,
    boundary_name: str,
    fs: float,
) -> list[int | None]:
    """Associate sparse delineator proposals to R peaks by beat-specific windows."""
    aligned: list[int | None] = [None] * len(r_peaks)
    if values is None:
        return aligned
    try:
        candidates = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return aligned
    candidates = candidates[np.isfinite(candidates)]
    windows = {
        "p_onset": (-0.38, -0.07, -0.20),
        "p_offset": (-0.30, -0.04, -0.10),
        "qrs_onset": (-0.16, 0.015, -0.045),
        "qrs_offset": (0.005, 0.22, 0.07),
        "t_onset": (0.04, 0.45, 0.18),
        "t_offset": (0.10, 0.72, 0.42),
    }
    low_s, high_s, target_s = windows[boundary_name]
    for beat_index, r_peak in enumerate(r_peaks):
        low = r_peak + low_s * fs
        high = r_peak + high_s * fs
        if boundary_name == "p_onset" and beat_index:
            low = max(low, (r_peaks[beat_index - 1] + r_peak) / 2.0)
        if boundary_name == "t_offset" and beat_index + 1 < len(r_peaks):
            rr = r_peaks[beat_index + 1] - r_peak
            high = min(high, r_peak + 0.95 * rr)
        if boundary_name == "t_onset" and beat_index + 1 < len(r_peaks):
            rr = r_peaks[beat_index + 1] - r_peak
            high = min(high, r_peak + 0.80 * rr)
        viable = candidates[(candidates >= low) & (candidates <= high)]
        if viable.size:
            nearest = float(viable[np.argmin(np.abs(viable - (r_peak + target_s * fs)))])
            if nearest.is_integer() and 0 <= nearest < sample_count:
                aligned[beat_index] = int(nearest)
    return aligned


def delineate_boundaries(
    lead_ii: np.ndarray,
    fs: float,
    r_peaks: np.ndarray,
    *,
    allow_prominence_fallback: bool = True,
) -> dict[str, list[int | None]]:
    """Match delineator boundaries to R peaks.

    The prominence pass fills missing DWT proposals for legacy callers. M4 can
    disable it so missing boundaries remain explicitly unavailable.
    """
    signal = np.asarray(lead_ii, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"Expected lead II signal to be one-dimensional, got {signal.shape}.")
    if not np.all(np.isfinite(signal)):
        raise ValueError("Lead II signal contains NaN or infinite values.")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    boundaries = {name: [None] * len(r_peaks) for name in BOUNDARY_NAMES}
    if len(r_peaks) == 0:
        return boundaries

    # The signal is copied so NeuroKit2 cannot alter the stored preprocessed data.
    delineations: list[Mapping[str, Any]] = []
    methods = ("dwt", "prominence") if allow_prominence_fallback else ("dwt",)
    for method in methods:
        try:
            _, delineation = nk.ecg_delineate(
                signal.copy(),
                rpeaks=np.asarray(r_peaks, dtype=np.int64),
                sampling_rate=fs,
                method=method,
                show=False,
                **({"check": False} if method == "prominence" else {}),
            )
            delineations.append(delineation)
        except (ValueError, RuntimeError, TypeError) as exc:
            if method == "dwt" and "too small to be segmented" in str(exc):
                warnings.warn(
                    "NeuroKit2 DWT could not segment this ECG excerpt; interval "
                    "measurements requiring wave boundaries may be unavailable.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            continue

    if not delineations:
        return boundaries

    for boundary_name, neurokit_key in BOUNDARY_KEYS.items():
        for delineation in delineations:
            candidate_matches = _aligned_boundary_samples(
                delineation.get(neurokit_key),
                np.asarray(r_peaks, dtype=np.int64),
                sample_count=signal.size,
                boundary_name=boundary_name,
                fs=fs,
            )
            boundaries[boundary_name] = [
                current if current is not None else candidate
                for current, candidate in zip(boundaries[boundary_name], candidate_matches)
            ]
    return boundaries


def _sample_time(sample_index: int | None, fs: float) -> float:
    """Convert a valid sample index to seconds; preserve missing markers as NaN."""
    return float(sample_index / fs) if sample_index is not None else np.nan


def calculate_per_beat_intervals(
    r_peaks: np.ndarray,
    boundaries: dict[str, list[int | None]],
    fs: float,
    lead_name: str = "II",
    p_peak_matches: dict[int, tuple[int | None, str]] | None = None,
) -> pd.DataFrame:
    """Calculate intervals and attach independent confidence/status flags.

    Suspect but numerically computable measurements remain in the output. PR
    low outliers are identified relative to this record's median and MAD, and
    QT values more than 20% from this record's median are flagged. These are
    review heuristics, not clinical reference limits or rejection rules.
    """
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    if p_peak_matches is None:
        p_peak_matches = {}

    rows = []
    for beat_index, r_peak in enumerate(r_peaks):
        current_r_peak = int(r_peak)
        next_r_peak = (
            int(r_peaks[beat_index + 1]) if beat_index + 1 < len(r_peaks) else None
        )
        p_peak, p_match_status = p_peak_matches.get(
            current_r_peak,
            (None, "missing_match_metadata"),
        )
        p_onset = boundaries["p_onset"][beat_index]
        qrs_onset = boundaries["qrs_onset"][beat_index]
        qrs_offset = boundaries["qrs_offset"][beat_index]
        t_offset = boundaries["t_offset"][beat_index]

        # RR belongs to the interval from this R peak to the next R peak.
        rr_ms = (
            (next_r_peak - current_r_peak) * 1000.0 / fs
            if next_r_peak is not None and next_r_peak > current_r_peak
            else np.nan
        )
        rr_status = (
            "available"
            if np.isfinite(rr_ms)
            else "no_following_r_peak"
            if next_r_peak is None
            else "invalid_r_peak_order"
        )

        # PR is measured from P onset to QRS onset, never peak-to-peak.
        pr_boundaries_ordered = (
            p_onset is not None
            and qrs_onset is not None
            and p_onset < qrs_onset < current_r_peak
        )
        pr_ms = (
            (qrs_onset - p_onset) * 1000.0 / fs if pr_boundaries_ordered else np.nan
        )
        if p_onset is None or qrs_onset is None:
            pr_status = "missing_boundary"
            pr_confidence = "unavailable"
        elif not pr_boundaries_ordered:
            pr_status = "invalid_boundary_order"
            pr_confidence = "low"
        elif p_match_status != "matched_to_r_peak" or p_peak is None:
            pr_status = "suspicious_p_peak_r_match"
            pr_confidence = "low"
        elif p_peak < p_onset:
            pr_status = "suspicious_p_peak_before_onset"
            pr_confidence = "low"
        elif p_peak >= qrs_onset:
            pr_status = "suspicious_p_wave_overlaps_qrs_onset"
            pr_confidence = "low"
        else:
            pr_status = "valid"
            pr_confidence = "high"

        # NeuroKit2's R onset/offset markers delimit the QRS complex.
        qrs_brackets_r = (
            qrs_onset is not None
            and qrs_offset is not None
            and qrs_onset < current_r_peak <= qrs_offset
        )
        qrs_duration_ms = (
            (qrs_offset - qrs_onset) * 1000.0 / fs if qrs_brackets_r else np.nan
        )
        if qrs_onset is None or qrs_offset is None:
            qrs_status = "missing_boundary"
            qrs_confidence = "unavailable"
            qrs_r_match_status = "missing_qrs_boundary"
        elif not qrs_brackets_r:
            qrs_status = "invalid_boundary_order"
            qrs_confidence = "low"
            qrs_r_match_status = "does_not_bracket_r_peak"
        else:
            qrs_status = "valid"
            qrs_confidence = "high"
            qrs_r_match_status = "confirmed_same_r_peak"

        # QT spans QRS onset to T offset, using the DWT delineation boundaries.
        qt_candidate_ms = (
            (t_offset - qrs_onset) * 1000.0 / fs
            if (
                qrs_onset is not None
                and t_offset is not None
                and qrs_onset < current_r_peak < t_offset
                and (qrs_offset is None or qrs_offset < t_offset)
            )
            else np.nan
        )
        if qrs_onset is None or t_offset is None:
            qt_status = "missing_boundary"
            qt_confidence = "unavailable"
        elif not np.isfinite(qt_candidate_ms):
            qt_status = "invalid_boundary_order"
            qt_confidence = "low"
        else:
            qt_status = "candidate"
            qt_confidence = "high"

        # Keep edge beats in the table, but explicitly identify missing
        # boundaries rather than dropping the beat or fabricating markers.
        beat_is_complete = (
            p_onset is not None
            and qrs_onset is not None
            and qrs_offset is not None
            and t_offset is not None
            and p_onset < qrs_onset < current_r_peak <= qrs_offset < t_offset
        )

        rows.append(
            {
                "lead": lead_name,
                "beat_number": beat_index + 1,
                "r_peak_sample": current_r_peak,
                "r_peak_time_seconds": _sample_time(current_r_peak, fs),
                "next_r_peak_sample": next_r_peak,
                "next_r_peak_time_seconds": _sample_time(next_r_peak, fs),
                "p_peak_sample": p_peak,
                "p_peak_matched_r_peak_sample": (
                    current_r_peak if p_match_status == "matched_to_r_peak" else np.nan
                ),
                "p_wave_r_match_status": p_match_status,
                "p_onset_sample": p_onset,
                "p_onset_time_seconds": _sample_time(p_onset, fs),
                "qrs_onset_sample": qrs_onset,
                "qrs_onset_time_seconds": _sample_time(qrs_onset, fs),
                "qrs_offset_sample": qrs_offset,
                "qrs_offset_time_seconds": _sample_time(qrs_offset, fs),
                "t_offset_sample": t_offset,
                "t_offset_time_seconds": _sample_time(t_offset, fs),
                "rr_interval_ms": rr_ms,
                "pr_interval_ms": pr_ms,
                "pr_status": pr_status,
                "pr_confidence": pr_confidence,
                "qrs_duration_ms": qrs_duration_ms,
                "qrs_status": qrs_status,
                "qrs_confidence": qrs_confidence,
                "qrs_r_match_status": qrs_r_match_status,
                "qt_interval_ms": qt_candidate_ms,
                "qt_deviation_from_median_percent": np.nan,
                "qtc_bazett_ms": np.nan,
                "qtc_fridericia_ms": np.nan,
                "qt_low_confidence": False,
                "qt_status": qt_status,
                "qt_confidence": qt_confidence,
                "beat_status": "complete" if beat_is_complete else "incomplete_boundaries",
                "rr_status": rr_status,
            }
        )

    # Flag PR values that are unusually low relative to this recording's own
    # spread. This review flag retains the observed interval and is not a
    # population or clinical cutoff.
    candidate_pr = np.asarray([row["pr_interval_ms"] for row in rows], dtype=np.float64)
    valid_pr = candidate_pr[np.isfinite(candidate_pr)]
    if valid_pr.size:
        median_pr = float(np.median(valid_pr))
        mad_pr = float(np.median(np.abs(valid_pr - median_pr)))
        if mad_pr > 0.0:
            low_pr_review_limit = median_pr - PR_LOW_OUTLIER_MAD_MULTIPLIER * mad_pr
            for row in rows:
                if (
                    np.isfinite(row["pr_interval_ms"])
                    and row["pr_interval_ms"] < low_pr_review_limit
                    and row["pr_status"] == "valid"
                ):
                    row["pr_status"] = "suspicious_within_record_low_outlier"
                    row["pr_confidence"] = "low"

    # Flag, but retain, QT values differing by more than 20% from the median.
    candidate_qt = np.asarray([row["qt_interval_ms"] for row in rows], dtype=np.float64)
    valid_qt = candidate_qt[np.isfinite(candidate_qt)]
    if valid_qt.size:
        median_qt = float(np.median(valid_qt))
        for row in rows:
            qt_ms = row["qt_interval_ms"]
            if not np.isfinite(qt_ms):
                continue
            deviation = (
                abs(qt_ms - median_qt) / abs(median_qt)
                if median_qt != 0.0
                else np.inf
            )
            row["qt_deviation_from_median_percent"] = deviation * 100.0
            if deviation > QT_MEDIAN_DEVIATION_LIMIT:
                row["qt_low_confidence"] = True
                row["qt_status"] = "suspicious_deviation_from_median"
                row["qt_confidence"] = "low"
            else:
                row["qt_status"] = "valid"
                row["qt_confidence"] = "high"

            # Keep QTc for flagged QT values too; its confidence follows QT.
            rr_ms = row["rr_interval_ms"]
            if np.isfinite(rr_ms) and rr_ms > 0.0:
                # Bazett correction uses the current beat's following RR in seconds.
                row["qtc_bazett_ms"] = qt_ms / np.sqrt(rr_ms / 1000.0)
                row["qtc_fridericia_ms"] = qt_ms / np.cbrt(rr_ms / 1000.0)

    return pd.DataFrame(rows, columns=PER_BEAT_COLUMNS)


def _research_sample_value(signal: np.ndarray, sample: Any) -> float | None:
    try:
        index = float(sample)
    except (TypeError, ValueError):
        return None
    if (
        not np.isfinite(index)
        or not index.is_integer()
        or not 0 <= int(index) < signal.size
    ):
        return None
    value = float(signal[int(index)])
    return value if np.isfinite(value) else None


def _matched_wave_samples_by_r(
    delineation_table: pd.DataFrame | None,
    wave_name: str,
    sample_count: int,
) -> dict[int, int]:
    """Map R-peak samples to a single-window-matched wave sample, if unambiguous."""
    if delineation_table is None:
        return {}
    if not {"wave_name", "sample_index", "matched_r_peak_sample"}.issubset(
        delineation_table.columns
    ):
        return {}
    wave_names = delineation_table["wave_name"].astype(str).str.strip().str.upper()
    grouped: dict[int, list[int]] = {}
    for _, row in delineation_table.loc[wave_names == wave_name].iterrows():
        matched_r = pd.to_numeric(
            pd.Series([row["matched_r_peak_sample"]]), errors="coerce"
        ).iloc[0]
        sample = pd.to_numeric(
            pd.Series([row["sample_index"]]), errors="coerce"
        ).iloc[0]
        if pd.isna(matched_r) or pd.isna(sample):
            continue
        if not float(matched_r).is_integer() or not float(sample).is_integer():
            continue
        if not 0 <= int(sample) < sample_count:
            continue
        grouped.setdefault(int(matched_r), []).append(int(sample))
    return {
        r_peak: samples[0]
        for r_peak, samples in grouped.items()
        if len(samples) == 1
    }


def add_research_measurements(
    per_beat: pd.DataFrame,
    lead_ii_signal: np.ndarray,
    fs: float,
    delineation_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Append per-beat fiducial amplitudes and ST levels as research estimates.

    Amplitudes are read from ``lead_ii_signal`` at the matched P/Q/R/S/T
    samples (P from the existing per-beat table, Q/S/T from the waveform
    delineation table's explicit R matches). ST levels at J+60 ms and
    J+80 ms are interpolated from the signal relative to a pre-QRS baseline
    (median of the 40 ms window ending 10 ms before QRS onset), following
    the existing QRS bracket rule. Missing or inconsistent landmarks yield
    NaN values with an explicit ``st_measurement_status``; nothing is
    fabricated. These additive columns are research outputs only: they are
    never selected by the 183/184-feature model contracts, reliability
    scoring, or risk assessment.
    """
    signal = np.asarray(lead_ii_signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(
            f"Expected a one-dimensional lead II signal, got {signal.shape}."
        )
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling frequency must be finite and positive, got {fs}.")

    result = per_beat.copy()
    for column in RESEARCH_MEASUREMENT_COLUMNS:
        result[column] = np.nan
    result["st_measurement_status"] = "unavailable"

    required = {
        "r_peak_sample",
        "p_peak_sample",
        "qrs_onset_sample",
        "qrs_offset_sample",
    }
    if not required.issubset(result.columns):
        result["st_measurement_status"] = "missing_landmark_columns"
        return result

    matched_by_wave = {
        wave_name: _matched_wave_samples_by_r(
            delineation_table, wave_name, signal.size
        )
        for wave_name in ("Q", "S", "T")
    }

    def interpolated(offset_sample: int, delay_ms: float) -> float | None:
        position = offset_sample + delay_ms * fs / 1000.0
        if position < 0.0 or position > signal.size - 1:
            return None
        low_index = int(np.floor(position))
        high_index = int(np.ceil(position))
        low_value = float(signal[low_index])
        high_value = float(signal[high_index])
        if not (np.isfinite(low_value) and np.isfinite(high_value)):
            return None
        if low_index == high_index:
            return low_value
        fraction = position - low_index
        return low_value + fraction * (high_value - low_value)

    for index, row in result.iterrows():
        r_peak = row["r_peak_sample"]
        amplitudes = {
            "p_amplitude_mv": _research_sample_value(signal, row["p_peak_sample"]),
            "q_amplitude_mv": None,
            "r_amplitude_mv": _research_sample_value(signal, r_peak),
            "s_amplitude_mv": None,
            "t_amplitude_mv": None,
        }
        try:
            r_key = int(float(r_peak))
        except (TypeError, ValueError):
            r_key = None
        if r_key is not None:
            for wave_name, column in (
                ("Q", "q_amplitude_mv"),
                ("S", "s_amplitude_mv"),
                ("T", "t_amplitude_mv"),
            ):
                matched_sample = matched_by_wave[wave_name].get(r_key)
                if matched_sample is not None:
                    amplitudes[column] = _research_sample_value(
                        signal, matched_sample
                    )
        for column, value in amplitudes.items():
            result.at[index, column] = np.nan if value is None else value

        onset_value = _research_sample_value(signal, row["qrs_onset_sample"])
        offset_value = _research_sample_value(signal, row["qrs_offset_sample"])
        onset = row["qrs_onset_sample"]
        offset = row["qrs_offset_sample"]
        try:
            onset_int = int(float(onset))
            offset_int = int(float(offset))
            r_int = int(float(r_peak))
        except (TypeError, ValueError):
            result.at[index, "st_measurement_status"] = "missing_boundary"
            continue
        if onset_value is None or offset_value is None:
            result.at[index, "st_measurement_status"] = "missing_boundary"
            continue
        if not onset_int < r_int <= offset_int:
            result.at[index, "st_measurement_status"] = "invalid_boundary_order"
            continue

        baseline_start = onset_int - int(round(0.040 * fs))
        baseline_end = onset_int - int(round(0.010 * fs))
        if baseline_start < 0 or baseline_end <= baseline_start:
            result.at[index, "st_measurement_status"] = "baseline_unavailable"
            continue
        baseline_segment = signal[baseline_start:baseline_end]
        finite_baseline = baseline_segment[np.isfinite(baseline_segment)]
        if finite_baseline.size == 0:
            result.at[index, "st_measurement_status"] = "baseline_unavailable"
            continue
        baseline = float(np.median(finite_baseline))

        j60 = interpolated(offset_int, 60.0)
        j80 = interpolated(offset_int, 80.0)
        if j60 is not None:
            result.at[index, "st_j60_mv"] = j60 - baseline
        if j80 is not None:
            result.at[index, "st_j80_mv"] = j80 - baseline
        result.at[index, "st_measurement_status"] = (
            "measured" if j60 is not None else "out_of_range"
        )
    return result


def summarize_intervals(per_beat: pd.DataFrame) -> pd.DataFrame:
    """Summarize interval values while separating valid and flagged counts."""
    rows = []
    for interval_name, column_name in INTERVAL_COLUMNS.items():
        values = pd.to_numeric(per_beat[column_name], errors="coerce").to_numpy(dtype=float)
        finite_mask = np.isfinite(values)
        if interval_name == "RR":
            statuses = per_beat["rr_status"].astype(str).to_numpy()
            valid_mask = statuses == "available"
            suspicious_mask = statuses == "invalid_r_peak_order"
        else:
            status_column = {
                "PR": "pr_status",
                "QRS duration": "qrs_status",
                "QT": "qt_status",
                "QTc (Bazett)": "qt_status",
                "QTc (Fridericia)": "qt_status",
            }[interval_name]
            statuses = per_beat[status_column].astype(str).to_numpy()
            valid_mask = statuses == "valid"
            suspicious_mask = np.char.startswith(statuses.astype(str), "suspicious")

        valid_count = int(np.sum(finite_mask & valid_mask))
        suspicious_count = int(np.sum(finite_mask & suspicious_mask))
        measured_values = values[finite_mask]
        rows.append(
            {
                "interval": interval_name,
                "measured_count": int(measured_values.size),
                "valid_measurements": valid_count,
                "suspicious_measurements": suspicious_count,
                "unavailable_measurements": int(len(values) - measured_values.size),
                "low_confidence_measurements": suspicious_count,
                "mean_ms": float(np.mean(measured_values)) if measured_values.size else np.nan,
                "median_ms": (
                    float(np.median(measured_values)) if measured_values.size else np.nan
                ),
                "minimum_ms": float(np.min(measured_values)) if measured_values.size else np.nan,
                "maximum_ms": float(np.max(measured_values)) if measured_values.size else np.nan,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "interval",
            "measured_count",
            "valid_measurements",
            "suspicious_measurements",
            "unavailable_measurements",
            "low_confidence_measurements",
            "mean_ms",
            "median_ms",
            "minimum_ms",
            "maximum_ms",
        ],
    )


def plot_interval_measurements(
    lead_ii: np.ndarray,
    fs: float,
    per_beat: pd.DataFrame,
    output_path: str | Path = DEFAULT_PLOT_PATH,
) -> Path:
    """Plot the ECG with delineation boundaries and per-beat interval values."""
    signal = np.asarray(lead_ii, dtype=np.float64)
    time_seconds = np.arange(signal.size, dtype=np.float64) / fs
    fig, (ecg_ax, interval_ax) = plt.subplots(
        2,
        1,
        figsize=(15, 9),
        gridspec_kw={"height_ratios": [2, 1]},
        constrained_layout=True,
    )

    ecg_ax.plot(time_seconds, signal, color="#263746", linewidth=0.8, label="Lead II")
    boundary_styles = {
        "p_onset": ("P onset", "#1f77b4", "o"),
        "qrs_onset": ("QRS onset", "#2ca02c", "^"),
        "qrs_offset": ("QRS offset", "#9467bd", "v"),
        "t_offset": ("T offset", "#ff7f0e", "s"),
    }
    for column, (label, color, marker) in boundary_styles.items():
        index_column = f"{column}_sample"
        valid_samples = pd.to_numeric(per_beat[index_column], errors="coerce").dropna()
        indices = valid_samples.astype(int).to_numpy()
        if indices.size:
            ecg_ax.scatter(
                indices / fs,
                signal[indices],
                color=color,
                marker=marker,
                s=34,
                label=label,
                zorder=3,
            )
    r_samples = per_beat["r_peak_sample"].to_numpy(dtype=np.int64)
    ecg_ax.scatter(
        r_samples / fs,
        signal[r_samples],
        color="#d62728",
        marker="*",
        s=65,
        label="R peak",
        zorder=4,
    )
    ecg_ax.set_title("Lead II ECG with NeuroKit2 DWT boundaries")
    ecg_ax.set_ylabel("Amplitude (mV)")
    ecg_ax.set_xlim(0.0, signal.size / fs)
    ecg_ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ecg_ax.legend(loc="upper right", ncol=3, fontsize=8)

    beat_numbers = per_beat["beat_number"].to_numpy(dtype=np.int64)
    plot_series = [
        ("rr_interval_ms", "RR", "#1f77b4"),
        ("pr_interval_ms", "PR", "#2ca02c"),
        ("qrs_duration_ms", "QRS duration", "#9467bd"),
        ("qt_interval_ms", "QT", "#ff7f0e"),
        ("qtc_bazett_ms", "QTc (Bazett)", "#d62728"),
        ("qtc_fridericia_ms", "QTc (Fridericia)", "#8c564b"),
    ]
    for column, label, color in plot_series:
        values = per_beat[column].to_numpy(dtype=np.float64)
        if np.isfinite(values).any():
            interval_ax.plot(
                beat_numbers,
                values,
                marker="o",
                linewidth=1.2,
                markersize=4,
                color=color,
                label=label,
            )
    confidence_sources = {
        "pr_interval_ms": "pr_confidence",
        "qrs_duration_ms": "qrs_confidence",
        "qt_interval_ms": "qt_confidence",
        "qtc_bazett_ms": "qt_confidence",
        "qtc_fridericia_ms": "qt_confidence",
    }
    flagged_legend_added = False
    for interval_column, confidence_column in confidence_sources.items():
        values = per_beat[interval_column].to_numpy(dtype=np.float64)
        low_confidence = (
            per_beat[confidence_column].astype(str).to_numpy() == "low"
        ) & np.isfinite(values)
        if np.any(low_confidence):
            interval_ax.scatter(
                beat_numbers[low_confidence],
                values[low_confidence],
                marker="x",
                s=58,
                linewidths=1.8,
                color="#a61c00",
                label="Flagged (low confidence)" if not flagged_legend_added else None,
                zorder=5,
            )
            flagged_legend_added = True
    interval_ax.set_title("Per-beat interval measurements")
    interval_ax.set_xlabel("Heartbeat number")
    interval_ax.set_ylabel("Duration (ms)")
    interval_ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    low_confidence_qt_beats = per_beat.loc[
        per_beat["qt_low_confidence"].astype(bool), "beat_number"
    ].tolist()
    if low_confidence_qt_beats:
        interval_ax.text(
            0.01,
            0.98,
            "QT low-confidence beats: " + ", ".join(map(str, low_confidence_qt_beats)),
            transform=interval_ax.transAxes,
            va="top",
            fontsize=8,
            color="#a61c00",
        )
    if interval_ax.lines:
        interval_ax.legend(loc="best", ncol=3, fontsize=8)

    plot_file = Path(output_path)
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)
    return plot_file


def main() -> None:
    """Load the ECG and peak CSV, delineate boundaries, and save interval outputs."""
    ecg, fs, lead_names, lead_ii_index, delineation_table = load_inputs()
    lead_ii = ecg[:, lead_ii_index].copy()
    r_peaks = extract_r_peaks(delineation_table, sample_count=lead_ii.size)
    p_peak_matches = extract_p_peak_matches(
        delineation_table,
        r_peaks,
        sample_count=lead_ii.size,
    )
    boundaries = delineate_boundaries(lead_ii, fs, r_peaks)
    per_beat = calculate_per_beat_intervals(
        r_peaks,
        boundaries,
        fs,
        lead_name=lead_names[lead_ii_index],
        p_peak_matches=p_peak_matches,
    )
    per_beat = add_research_measurements(
        per_beat, lead_ii, fs, delineation_table
    )
    summary = summarize_intervals(per_beat)

    intervals_path = Path(DEFAULT_INTERVALS_PATH)
    intervals_path.parent.mkdir(parents=True, exist_ok=True)
    per_beat.to_csv(intervals_path, index=False, float_format="%.8g")

    summary_path = Path(DEFAULT_SUMMARY_PATH)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, float_format="%.8g")

    plot_path = plot_interval_measurements(lead_ii, fs, per_beat)

    print("=== Per-beat ECG Interval Measurements ===")
    print(f"NeuroKit2 version: {nk.__version__}")
    print(f"Lead: {lead_names[lead_ii_index]} (column {lead_ii_index})")
    print(f"Sampling frequency: {fs:g} Hz")
    print(f"Heartbeats in report: {len(per_beat)}")
    incomplete_beats = per_beat.loc[
        per_beat["beat_status"] != "complete", "beat_number"
    ].tolist()
    print(
        "Incomplete boundary beats retained and flagged: "
        + (", ".join(map(str, incomplete_beats)) if incomplete_beats else "none")
    )
    low_confidence_beats = per_beat.loc[
        per_beat["qt_low_confidence"], "beat_number"
    ].tolist()
    print(
        "QT low-confidence beats (>20% from median, retained and flagged): "
        + (", ".join(map(str, low_confidence_beats)) if low_confidence_beats else "none")
    )
    print("\nValid measurements and summary statistics:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    suspicious_pr = per_beat.loc[
        per_beat["pr_confidence"] == "low",
        [
            "beat_number",
            "r_peak_sample",
            "p_peak_sample",
            "p_onset_sample",
            "qrs_onset_sample",
            "pr_interval_ms",
            "p_wave_r_match_status",
            "pr_status",
        ],
    ]
    if not suspicious_pr.empty:
        print("\nPR measurements flagged for review (values retained):")
        print(
            suspicious_pr.to_string(
                index=False,
                float_format=lambda value: f"{value:.2f}",
            )
        )
    print(
        "\nPR/QRS/QT flags are review signals based on boundary consistency and "
        "within-record variation, not diagnoses or definitive clinical cutoffs."
    )
    print(
        "QTc uses Bazett's formula (QT / sqrt(RR in seconds)); it may "
        "overcorrect at high heart rates and undercorrect at low heart rates."
    )
    print(f"Saved per-beat intervals: {intervals_path}")
    print(f"Saved interval summary:   {summary_path}")
    print(f"Saved interval plot:      {plot_path}")


if __name__ == "__main__":
    main()
