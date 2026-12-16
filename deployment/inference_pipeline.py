"""In-memory feature and reliability extraction for model-compatible ECG records."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re
from pathlib import Path
from typing import Any, Sequence
import zipfile

import numpy as np
import pandas as pd

from src import (
    feature_extraction,
    interval_extraction,
    preprocessing,
    quality_assessment,
    reliability,
    stage4_validation,
    waveform_delineation,
)


MODEL_LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
MODEL_SAMPLING_RATE_HZ = 500.0
MODEL_SAMPLE_COUNT = 5000

_LEAD_ALIASES = {
    "i": "I",
    "ii": "II",
    "iii": "III",
    "avr": "AVR",
    "avl": "AVL",
    "avf": "AVF",
    **{f"v{index}": f"V{index}" for index in range(1, 7)},
}


@dataclass(frozen=True)
class ECGAnalysis:
    """Validated signal and outputs from the training-compatible ECG pipeline."""

    raw_signal: np.ndarray
    filtered_signal: np.ndarray
    sampling_rate: float
    lead_names: tuple[str, ...]
    model_features: pd.DataFrame
    intervals: pd.DataFrame
    quality_report: pd.DataFrame
    lead_reliability: pd.DataFrame
    feature_reliability: pd.DataFrame
    record_reliability: pd.DataFrame
    hrv_features: dict[str, Any]

    @property
    def reliability_score(self) -> float:
        return float(self.record_reliability.loc[0, "record_reliability_score"])


def _model_lead_name(value: object) -> str:
    compact = re.sub(r"[^a-z0-9]", "", str(value).strip().lower())
    if compact.startswith("lead"):
        compact = compact[4:]
    try:
        return _LEAD_ALIASES[compact]
    except KeyError as exc:
        raise ValueError(f"Unrecognized ECG lead name: {value!r}.") from exc


def validate_ecg_signal(
    signal: np.ndarray,
    sampling_rate: float,
    lead_names: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Validate and order physical-mV samples to match the training contract."""
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"ECG signal must have shape (samples, 12); received {array.shape}.")
    if array.shape != (MODEL_SAMPLE_COUNT, len(MODEL_LEADS)):
        raise ValueError(
            "The trained models require exactly 5000 samples and 12 leads "
            f"(received {array.shape})."
        )
    if not np.isfinite(array).all():
        raise ValueError("ECG signal contains NaN or infinite values.")
    if not np.isfinite(sampling_rate) or not np.isclose(
        sampling_rate, MODEL_SAMPLING_RATE_HZ
    ):
        raise ValueError(
            "The trained models require a sampling rate of 500 Hz "
            f"(received {sampling_rate!r} Hz)."
        )

    canonical_names = tuple(_model_lead_name(name) for name in lead_names)
    if len(canonical_names) != array.shape[1]:
        raise ValueError(
            f"Found {len(canonical_names)} lead names for {array.shape[1]} signal columns."
        )
    if len(set(canonical_names)) != len(canonical_names):
        raise ValueError("ECG input contains duplicate lead names.")
    missing = sorted(set(MODEL_LEADS).difference(canonical_names))
    extra = sorted(set(canonical_names).difference(MODEL_LEADS))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected: {', '.join(extra)}")
        raise ValueError("ECG input must contain the standard 12 leads (" + "; ".join(details) + ").")

    order = [canonical_names.index(name) for name in MODEL_LEADS]
    return array[:, order].copy(), MODEL_LEADS


def load_uploaded_ecg(
    contents: bytes,
    filename: str,
    sampling_rate_hz: float | None = None,
) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """Read an uploaded NPZ (with raw_signal) or labeled CSV ECG."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".npz":
        try:
            archive = np.load(BytesIO(contents), allow_pickle=False)
        except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Could not read ECG NPZ upload: {exc}") from exc
        with archive:
            required = {"raw_signal", "fs", "lead_names", "units"}
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(
                    "NPZ upload is missing required arrays: "
                    + ", ".join(sorted(missing))
                    + ". The models require raw_signal, fs, lead_names, and units."
                )
            signal = np.asarray(archive["raw_signal"], dtype=np.float64)
            fs_values = np.asarray(archive["fs"])
            names = tuple(str(value) for value in archive["lead_names"].reshape(-1))
            units = tuple(
                str(value).strip().lower()
                for value in archive["units"].reshape(-1)
            )
        if fs_values.size != 1:
            raise ValueError("NPZ 'fs' must contain one sampling rate.")
        if (
            len(units) != len(names)
            or any(unit not in {"mv", "millivolt", "millivolts"} for unit in units)
        ):
            raise ValueError("NPZ signal units must be millivolts (mV) for every lead.")
        fs = float(fs_values.reshape(-1)[0])
    elif suffix == ".csv":
        if sampling_rate_hz is None:
            raise ValueError("Specify the CSV sampling rate in Hz.")
        try:
            frame = pd.read_csv(BytesIO(contents))
            signal = frame.to_numpy(dtype=np.float64)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
            raise ValueError(f"Could not read ECG CSV upload: {exc}") from exc
        names = tuple(str(column) for column in frame.columns)
        fs = float(sampling_rate_hz)
    else:
        raise ValueError("Supported ECG upload formats are .npz and .csv.")

    ordered, canonical_names = validate_ecg_signal(signal, fs, names)
    return ordered, fs, canonical_names


def _valid_rr_intervals(
    intervals: pd.DataFrame,
    r_peaks: np.ndarray,
    sampling_rate: float,
) -> list[tuple[int, float]]:
    consecutive = {
        (int(current), int(following))
        for current, following in zip(r_peaks[:-1], r_peaks[1:])
    }
    valid: list[tuple[int, float]] = []
    for _, row in intervals.iterrows():
        if str(row.get("rr_status", "")).strip().lower() != "available":
            continue
        if "rr_confidence" in intervals.columns:
            confidence = str(row["rr_confidence"]).strip().lower()
            if confidence not in {"high", "valid", "available"}:
                continue
        try:
            beat = int(row["beat_number"])
            current = int(row["r_peak_sample"])
            following = int(row["next_r_peak_sample"])
            rr_ms = float(row["rr_interval_ms"])
        except (TypeError, ValueError, OverflowError):
            continue
        expected = (following - current) * 1000.0 / sampling_rate
        if (
            np.isfinite(rr_ms)
            and rr_ms > 0.0
            and (current, following) in consecutive
            and np.isclose(rr_ms, expected, rtol=0.0, atol=0.02)
        ):
            valid.append((beat, rr_ms))
    return sorted(valid, key=lambda item: item[0])


def analyze_ecg_signal(
    signal: np.ndarray,
    sampling_rate: float,
    lead_names: Sequence[str],
    record_id: str = "inference_record",
) -> ECGAnalysis:
    """Run the same filtering, feature, and reliability code used for training."""
    raw, ordered_leads = validate_ecg_signal(signal, sampling_rate, lead_names)
    filtered, _ = preprocessing.preprocess_ecg_signal(raw, fs=sampling_rate)
    quality_report = quality_assessment.assess_lead_quality(
        filtered, sampling_rate, list(ordered_leads)
    )

    lead_ii = filtered[:, ordered_leads.index("II")].copy()
    detected = waveform_delineation.delineate_pqrst(lead_ii, sampling_rate)
    waveform_table = waveform_delineation.create_waveform_table(detected, sampling_rate, "II")
    r_peaks = interval_extraction.extract_r_peaks(
        waveform_table, sample_count=filtered.shape[0]
    )
    p_peak_matches = interval_extraction.extract_p_peak_matches(
        waveform_table, r_peaks, sample_count=filtered.shape[0]
    )
    boundaries = interval_extraction.delineate_boundaries(lead_ii, sampling_rate, r_peaks)
    intervals = interval_extraction.calculate_per_beat_intervals(
        r_peaks,
        boundaries,
        sampling_rate,
        lead_name="II",
        p_peak_matches=p_peak_matches,
    )
    intervals = interval_extraction.add_research_measurements(
        intervals, lead_ii, sampling_rate, waveform_table
    )

    valid_rr = _valid_rr_intervals(intervals, r_peaks, sampling_rate)
    hrv_features = feature_extraction.calculate_time_domain_hrv(valid_rr)
    amplitude_features = feature_extraction.extract_features(
        filtered,
        ordered_leads,
        r_peaks,
        valid_rr,
        hrv_features,
    )
    frequency_features, _ = feature_extraction.calculate_frequency_features(
        filtered,
        sampling_rate,
        ordered_leads,
        preprocessing.LOWCUT_HZ,
        preprocessing.HIGHCUT_HZ,
    )
    model_features, _, _ = stage4_validation.build_consolidated_dataset(
        record_id,
        sampling_rate,
        list(ordered_leads),
        amplitude_features,
        frequency_features,
        intervals,
        hrv_features,
    )
    model_features.loc[0, "duration_seconds"] = filtered.shape[0] / sampling_rate

    lead_reliability = reliability.build_lead_reliability(quality_report)
    quality_scores = dict(
        zip(
            lead_reliability["lead"].astype(str),
            lead_reliability["normalized_lead_reliability_score"].astype(float),
        )
    )
    feature_reliability = reliability.build_feature_reliability(
        quality_scores,
        model_features,
        intervals,
    )
    if "beat_number" in feature_reliability.columns:
        feature_reliability["beat_number"] = pd.to_numeric(
            feature_reliability["beat_number"], errors="coerce"
        ).astype("Int64")
    record_reliability = reliability.build_record_reliability(
        record_id,
        lead_reliability,
        feature_reliability,
    )
    score = float(record_reliability.loc[0, "record_reliability_score"])
    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("The record reliability pipeline returned an invalid score.")

    return ECGAnalysis(
        raw_signal=raw,
        filtered_signal=filtered,
        sampling_rate=float(sampling_rate),
        lead_names=ordered_leads,
        model_features=model_features,
        intervals=intervals,
        quality_report=quality_report,
        lead_reliability=lead_reliability,
        feature_reliability=feature_reliability,
        record_reliability=record_reliability,
        hrv_features=hrv_features,
    )
