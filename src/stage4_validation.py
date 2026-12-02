"""Validate Stage 4 ECG features and write a consolidated record-level dataset.

This script reads existing ECG and CSV outputs only. It does not rerun
preprocessing, waveform delineation, interval detection, quality assessment,
or feature extraction, and it does not overwrite any source report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.feature_extraction import (
    DEFAULT_FEATURES_PATH,
    DEFAULT_FREQUENCY_FEATURES_PATH,
    DEFAULT_INPUT_PATH,
    DEFAULT_INTERVALS_PATH,
    DEFAULT_R_PEAKS_PATH,
    calculate_time_domain_hrv,
    load_detected_r_peaks,
    load_valid_rr_intervals,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTERVAL_SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_interval_summary.csv"
)
DEFAULT_QUALITY_REPORT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_quality_report.csv"
)
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_complete_feature_dataset.csv"
)

AMPLITUDE_COLUMNS = (
    "mean_amplitude_mv",
    "standard_deviation_mv",
    "minimum_amplitude_mv",
    "maximum_amplitude_mv",
    "rms_amplitude_mv",
)
FREQUENCY_COLUMNS = (
    "dominant_frequency_hz",
    "spectral_entropy_normalized",
    "total_spectral_power_mv2",
    "power_frequency_range_low_hz",
    "power_frequency_range_high_hz",
    "psd_frequency_resolution_hz",
    "psd_nperseg_samples",
)
HRV_COLUMNS = (
    "mean_rr_interval_ms",
    "sdnn_ms",
    "rmssd_ms",
    "pnn50_percent",
    "heart_rate_bpm",
)
INTERVALS = {
    "rr": ("rr_interval_ms", "rr_status"),
    "pr": ("pr_interval_ms", "pr_status"),
    "qrs": ("qrs_duration_ms", "qrs_status"),
    "qt": ("qt_interval_ms", "qt_status"),
}
SUMMARY_STATISTICS = ("mean", "median", "minimum", "maximum")


class ValidationReport:
    """Collect and print named PASS/FAIL validation checks."""

    def __init__(self) -> None:
        self.checks: list[tuple[str, bool, str]] = []

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append((name, bool(passed), detail))
        label = "PASS" if passed else "FAIL"
        print(f"[{label}] {name}: {detail}")

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(passed for _, passed, _ in self.checks)


def _read_npz() -> tuple[np.ndarray, float, list[str], str]:
    """Load the filtered array and record metadata without changing the NPZ."""
    if not DEFAULT_INPUT_PATH.is_file():
        raise FileNotFoundError(f"Preprocessed NPZ not found: {DEFAULT_INPUT_PATH}")
    with np.load(DEFAULT_INPUT_PATH, allow_pickle=False) as archive:
        required = {"signal", "fs", "lead_names"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Preprocessed NPZ missing keys: {', '.join(sorted(missing))}")
        ecg = np.asarray(archive["signal"], dtype=np.float64)
        fs_value = np.asarray(archive["fs"])
        lead_names = [str(name) for name in archive["lead_names"].reshape(-1).tolist()]
        record_path = (
            str(np.asarray(archive["record_path"]).item())
            if "record_path" in archive.files
            else DEFAULT_INPUT_PATH.stem
        )

    if ecg.ndim != 2 or ecg.shape[0] == 0 or ecg.shape[1] == 0:
        raise ValueError(f"Invalid preprocessed ECG dimensions: {ecg.shape}")
    if not np.all(np.isfinite(ecg)):
        raise ValueError("Preprocessed ECG signal contains NaN or Inf.")
    if fs_value.size != 1:
        raise ValueError("NPZ sampling frequency must be a scalar.")
    fs = float(fs_value.reshape(-1)[0])
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Invalid sampling frequency: {fs}")
    if len(lead_names) != ecg.shape[1]:
        raise ValueError(
            f"NPZ has {ecg.shape[1]} leads but {len(lead_names)} lead names."
        )
    return ecg, fs, lead_names, record_path


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} CSV not found: {path}")
    return pd.read_csv(path)


def _all_finite(frame: pd.DataFrame, columns: tuple[str, ...]) -> bool:
    values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=np.float64
    )
    return bool(np.isfinite(values).all())


def _close_or_both_nan(actual: Any, expected: float, *, atol: float = 1e-6) -> bool:
    try:
        value = float(actual)
    except (TypeError, ValueError):
        return False
    if np.isnan(expected):
        return bool(np.isnan(value))
    return bool(np.isfinite(value) and np.isclose(value, expected, rtol=1e-6, atol=atol))


def _status_category(status: Any, value: Any) -> str:
    """Classify an interval row as valid, suspicious, or unavailable."""
    status_text = str(status).strip().lower()
    has_value = pd.notna(value) and np.isfinite(pd.to_numeric(value, errors="coerce"))
    if status_text == "valid" or status_text == "available":
        return "valid" if has_value else "unavailable"
    if "suspicious" in status_text or "invalid" in status_text:
        return "suspicious"
    return "unavailable"


def _valid_interval_values(
    intervals: pd.DataFrame,
    value_column: str,
    status_column: str,
) -> np.ndarray:
    """Return finite measurements with a usable status, excluding flagged rows."""
    statuses = intervals[status_column].astype(str).str.strip().str.lower()
    values = pd.to_numeric(intervals[value_column], errors="coerce")
    usable_statuses = statuses.isin({"valid", "available"})
    valid_mask = usable_statuses & np.isfinite(values.to_numpy(dtype=float))
    return values.loc[valid_mask].to_numpy(dtype=np.float64)


def _interval_statistics(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {statistic: np.nan for statistic in SUMMARY_STATISTICS}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def build_consolidated_dataset(
    record_id: str,
    fs: float,
    lead_names: list[str],
    feature_table: pd.DataFrame,
    frequency_table: pd.DataFrame,
    interval_table: pd.DataFrame,
    hrv_features: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, dict[str, int]], dict[str, np.ndarray]]:
    """Create one wide record row and return its interval stats and counts."""
    row: dict[str, Any] = {
        "record_id": record_id,
        "sampling_frequency_hz": fs,
        "lead_count": len(lead_names),
        "duration_seconds": None,
    }
    interval_stats: dict[str, dict[str, int]] = {}
    valid_values_by_interval: dict[str, np.ndarray] = {}

    for column, value in hrv_features.items():
        row[column] = value

    for lead_name in lead_names:
        feature_row = feature_table.loc[feature_table["lead"] == lead_name].iloc[0]
        frequency_row = frequency_table.loc[
            frequency_table["lead"] == lead_name
        ].iloc[0]
        prefix = f"lead_{lead_name}_"
        for column in AMPLITUDE_COLUMNS:
            row[prefix + column] = float(feature_row[column])
        for column in FREQUENCY_COLUMNS:
            row[prefix + column] = float(frequency_row[column])
        row[prefix + "spectral_status"] = str(frequency_row["spectral_status"])

    for name, (value_column, status_column) in INTERVALS.items():
        values = pd.to_numeric(interval_table[value_column], errors="coerce")
        categories = [
            _status_category(status, value)
            for status, value in zip(interval_table[status_column], values)
        ]
        counts = {
            "valid": categories.count("valid"),
            "suspicious": categories.count("suspicious"),
            "unavailable": categories.count("unavailable"),
            "measured": int(np.isfinite(values.to_numpy(dtype=float)).sum()),
            "beat_rows": int(len(interval_table)),
        }
        interval_stats[name] = counts

        valid_values = _valid_interval_values(
            interval_table,
            value_column,
            status_column,
        )
        valid_values_by_interval[name] = valid_values
        row[f"{name}_interval_valid_count"] = counts["valid"]
        row[f"{name}_interval_suspicious_count"] = counts["suspicious"]
        row[f"{name}_interval_unavailable_count"] = counts["unavailable"]
        row[f"{name}_interval_measured_count"] = counts["measured"]
        for statistic, statistic_value in _interval_statistics(valid_values).items():
            row[f"{name}_interval_valid_{statistic}_ms"] = statistic_value

    return pd.DataFrame([row]), interval_stats, valid_values_by_interval


def run_validation() -> tuple[ValidationReport, Path | None]:
    """Validate Stage 4 reports and write a consolidated row on success."""
    report = ValidationReport()
    try:
        ecg, fs, lead_names, source_record_path = _read_npz()
        features = _read_csv(DEFAULT_FEATURES_PATH, "Per-lead feature")
        frequency = _read_csv(DEFAULT_FREQUENCY_FEATURES_PATH, "Frequency-domain feature")
        intervals = _read_csv(DEFAULT_INTERVALS_PATH, "Per-beat interval")
        waveform = _read_csv(DEFAULT_R_PEAKS_PATH, "Waveform delineation")
        interval_summary = _read_csv(DEFAULT_INTERVAL_SUMMARY_PATH, "Interval summary")
        quality_report = _read_csv(DEFAULT_QUALITY_REPORT_PATH, "Quality assessment")
    except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
        report.add("Required input reports load", False, str(exc))
        return report, None

    report.add(
        "Preprocessed signal validity",
        bool(ecg.shape[1] == 12 and len(lead_names) == 12 and np.isfinite(fs) and fs > 0),
        f"shape={ecg.shape}, fs={fs:g} Hz, leads={len(lead_names)}",
    )

    # Validate report schemas, exact lead coverage, and numeric values.
    lead_sets_match = (
        len(features) == 12
        and len(frequency) == 12
        and features["lead"].astype(str).tolist() == lead_names
        and frequency["lead"].astype(str).tolist() == lead_names
    )
    report.add(
        "All 12 leads represented in both feature reports",
        lead_sets_match,
        f"amplitude rows={len(features)}, frequency rows={len(frequency)}",
    )

    amplitude_columns_present = set(AMPLITUDE_COLUMNS).issubset(features.columns)
    amplitude_finite = (
        amplitude_columns_present and _all_finite(features, AMPLITUDE_COLUMNS)
    )
    report.add(
        "Basic amplitude features finite for all leads",
        amplitude_finite,
        "required mean/std/min/max/RMS values are present and finite",
    )

    frequency_columns_present = set(FREQUENCY_COLUMNS).issubset(frequency.columns)
    frequency_finite = (
        frequency_columns_present and _all_finite(frequency, FREQUENCY_COLUMNS)
    )
    spectral_status_valid = (
        "spectral_status" in frequency.columns
        and frequency["spectral_status"].astype(str).eq("available").all()
    )
    entropy_valid = (
        frequency_columns_present
        and pd.to_numeric(
            frequency["spectral_entropy_normalized"], errors="coerce"
        ).between(0.0, 1.0).all()
    )
    power_nonnegative = (
        frequency_columns_present
        and (
            pd.to_numeric(
                frequency["total_spectral_power_mv2"], errors="coerce"
            ) >= 0.0
        ).all()
    )
    report.add(
        "Frequency-domain features finite and valid for all leads",
        bool(frequency_finite and spectral_status_valid and entropy_valid and power_nonnegative),
        "PSD summaries include finite dominant frequency, entropy [0,1], and nonnegative power",
    )

    # Use the saved R detections and interval table. No detector is called here.
    r_peaks = load_detected_r_peaks(DEFAULT_R_PEAKS_PATH, ecg.shape[0])
    valid_rr = load_valid_rr_intervals(DEFAULT_INTERVALS_PATH, r_peaks, fs)
    hrv = calculate_time_domain_hrv(valid_rr)
    hrv_fields_present = set(HRV_COLUMNS).issubset(features.columns)
    hrv_matches = hrv_fields_present and bool(len(features) == 12)
    if hrv_matches:
        for column in HRV_COLUMNS:
            values = pd.to_numeric(features[column], errors="coerce").to_numpy(dtype=float)
            if not all(_close_or_both_nan(value, float(hrv[column])) for value in values):
                hrv_matches = False
                break
    rr_json_matches = False
    if "rr_intervals_ms" in features.columns and len(features):
        try:
            stored_rr = np.asarray(json.loads(str(features.iloc[0]["rr_intervals_ms"])), dtype=float)
            expected_rr = np.asarray([value for _, value in valid_rr], dtype=float)
            rr_json_matches = bool(np.allclose(stored_rr, expected_rr, rtol=1e-6, atol=1e-6))
        except (TypeError, ValueError, json.JSONDecodeError):
            rr_json_matches = False
    report.add(
        "HRV uses only available, consecutive RR intervals",
        bool(hrv_matches and rr_json_matches and len(valid_rr) > 0),
        f"{len(r_peaks)} saved R peaks; {len(valid_rr)} validated RR intervals",
    )

    # Ensure no unavailable / suspicious interval has been silently filled.
    required_interval_columns = {
        column
        for value_column, status_column in INTERVALS.values()
        for column in (value_column, status_column)
    }
    interval_columns_present = required_interval_columns.issubset(intervals.columns)
    interval_status_consistent = interval_columns_present
    if interval_status_consistent:
        for value_column, status_column in INTERVALS.values():
            values = pd.to_numeric(intervals[value_column], errors="coerce")
            for value, status in zip(values, intervals[status_column]):
                category = _status_category(status, value)
                status_text = str(status).strip().lower()
                if category == "valid" and not np.isfinite(value):
                    interval_status_consistent = False
                if category == "unavailable" and np.isfinite(value):
                    interval_status_consistent = False
                if (
                    ("missing" in status_text or "no_following" in status_text)
                    and np.isfinite(value)
                ):
                    interval_status_consistent = False
    incomplete_count = (
        int(intervals["beat_status"].astype(str).ne("complete").sum())
        if "beat_status" in intervals.columns
        else -1
    )
    edge_rr_missing = (
        "rr_status" in intervals.columns
        and intervals["rr_status"].astype(str).str.contains("no_following", case=False).any()
        and pd.to_numeric(
            intervals.loc[
                intervals["rr_status"].astype(str).str.contains(
                    "no_following", case=False
                ),
                "rr_interval_ms",
            ],
            errors="coerce",
        ).isna().all()
    )
    report.add(
        "Incomplete beats and unavailable intervals remain missing",
        bool(interval_status_consistent and incomplete_count >= 0 and edge_rr_missing),
        f"incomplete beats={incomplete_count}; final missing RR retained",
    )

    # Compute valid-only interval aggregates from per-beat status, keeping
    # suspicious measurements out of valid PR stats without editing source files.
    consolidated, interval_counts, valid_interval_values = build_consolidated_dataset(
        Path(source_record_path).name,
        fs,
        lead_names,
        features,
        frequency,
        intervals,
        hrv,
    )
    pr_suspicious_mask = intervals["pr_status"].astype(str).str.startswith(
        "suspicious"
    )
    pr_suspicious_values = pd.to_numeric(
        intervals.loc[pr_suspicious_mask, "pr_interval_ms"],
        errors="coerce",
    )
    pr_valid_values = valid_interval_values["pr"]
    pr_valid_stats_exclude_suspicious = (
        pr_suspicious_values.notna().all()
        and interval_counts["pr"]["suspicious"] == int(pr_suspicious_mask.sum())
        and interval_counts["pr"]["valid"] == int(pr_valid_values.size)
        and not np.isin(pr_suspicious_values.to_numpy(dtype=float), pr_valid_values).any()
    )
    report.add(
        "Suspicious PR excluded from valid PR statistics",
        bool(pr_valid_stats_exclude_suspicious),
        f"valid PR={interval_counts['pr']['valid']}, suspicious PR="
        f"{interval_counts['pr']['suspicious']}, suspicious values retained in source report",
    )

    original_flags_retained = (
        "pr_confidence" in intervals.columns
        and intervals.loc[pr_suspicious_mask, "pr_confidence"]
        .astype(str)
        .str.lower()
        .eq("low")
        .all()
        and pr_suspicious_values.notna().all()
    )
    report.add(
        "Original suspicious PR values and flags are present",
        bool(original_flags_retained),
        "interval report is read-only; flagged values remain available",
    )

    # Validate the existing quality report's lead coverage without adding
    # quality scores to the Stage 4 feature dataset.
    quality_leads_match = (
        len(quality_report) == 12
        and "lead" in quality_report.columns
        and quality_report["lead"].astype(str).tolist() == lead_names
    )
    report.add(
        "Quality-assessment report available for all 12 leads",
        bool(quality_leads_match),
        f"quality rows={len(quality_report)}",
    )

    no_lf_hf = not any(
        "lf_hf" in str(column).lower() or "lf/hf" in str(column).lower()
        for column in consolidated.columns
    )
    report.add(
        "LF/HF is not included",
        no_lf_hf,
        "no LF/HF ratio calculated for this short record",
    )

    # Include source duration and format its single row as a record-level table.
    consolidated.loc[0, "duration_seconds"] = ecg.shape[0] / fs
    consolidated = consolidated.replace({np.inf: np.nan, -np.inf: np.nan})
    output_path = DEFAULT_OUTPUT_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    consolidated.to_csv(output_path, index=False, float_format="%.8g")

    report.add(
        "Consolidated record dataset written",
        output_path.is_file() and len(consolidated) == 1,
        f"{output_path} (one wide record row)",
    )

    # Check values explicitly marked valid in the consolidated output.
    valid_summary_finite = True
    for name, values in valid_interval_values.items():
        for statistic, value in _interval_statistics(values).items():
            column = f"{name}_interval_valid_{statistic}_ms"
            if values.size and not np.isfinite(
                pd.to_numeric(consolidated.loc[0, column], errors="coerce")
            ):
                valid_summary_finite = False
    for lead_name in lead_names:
        for column in AMPLITUDE_COLUMNS:
            if not np.isfinite(consolidated.loc[0, f"lead_{lead_name}_{column}"]):
                valid_summary_finite = False
        for column in FREQUENCY_COLUMNS:
            if not np.isfinite(consolidated.loc[0, f"lead_{lead_name}_{column}"]):
                valid_summary_finite = False
    report.add(
        "Valid consolidated values remain finite",
        valid_summary_finite,
        "no unavailable measurement was replaced with zero",
    )

    return report, output_path


def main() -> None:
    print("=== Stage 4 Feature Validation ===")
    report, output_path = run_validation()
    passed_count = sum(passed for _, passed, _ in report.checks)
    failed_count = len(report.checks) - passed_count
    print(f"\nValidation result: {'PASS' if report.passed else 'FAIL'}")
    print(f"Checks passed: {passed_count}; failed: {failed_count}")
    if output_path is not None:
        print(f"Consolidated dataset: {output_path}")
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
