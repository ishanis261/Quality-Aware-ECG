"""Process selected PTB-XL 500 Hz ECG records independently.

The existing single-record modules and their calculations are reused through
their public functions. Record outputs are isolated in per-record directories;
the raw PTB-XL dataset is only read.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import (
    ecg_loader,
    feature_extraction,
    interval_extraction,
    preprocessing,
    quality_assessment,
    reliability,
    stage4_validation,
    waveform_delineation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ecg_loader.DEFAULT_DATASET_DIR
DATABASE_PATH = DATASET_DIR / "ptbxl_database.csv"
SCP_STATEMENTS_PATH = DATASET_DIR / "scp_statements.csv"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "multi_record"
PLOT_ROOT = PROJECT_ROOT / "outputs" / "plots" / "multi_record"

DEFAULT_RECORDS = [
    "00001_hr",
    "00002_hr",
    "00003_hr",
    "00004_hr",
    "00005_hr",
]

DIAGNOSTIC_METADATA_COLUMNS = (
    "ptbxl_ecg_id",
    "patient_id",
    "filename_hr",
    "scp_codes_original",
    "diagnostic_codes_json",
    "diagnostic_labels_json",
    "diagnostic_label_count",
)


def _record_paths(record_id: str) -> dict[str, Path]:
    """Build isolated data and plot paths for a single record."""
    data_dir = OUTPUT_ROOT / record_id
    plot_dir = PLOT_ROOT / record_id
    prefix = record_id
    return {
        "data_dir": data_dir,
        "loading_plot": plot_dir / f"{prefix}_12_lead_ecg.png",
        "preprocessed": data_dir / f"{prefix}_preprocessed.npz",
        "preprocessing_plot": plot_dir / f"{prefix}_preprocessing_comparison.png",
        "quality": data_dir / f"{prefix}_quality_report.csv",
        "quality_plot": plot_dir / f"{prefix}_lead_quality.png",
        "waveform": data_dir / f"{prefix}_waveform_delineation.csv",
        "waveform_plot": plot_dir / f"{prefix}_pqrst_detection.png",
        "intervals": data_dir / f"{prefix}_intervals.csv",
        "interval_summary": data_dir / f"{prefix}_interval_summary.csv",
        "interval_plot": plot_dir / f"{prefix}_interval_measurements.png",
        "features": data_dir / f"{prefix}_features.csv",
        "frequency_features": data_dir / f"{prefix}_frequency_features.csv",
        "r_peak_plot": plot_dir / f"{prefix}_r_peak_detection.png",
        "frequency_plot": plot_dir / f"{prefix}_frequency_domain_psd.png",
        "complete_features": data_dir / f"{prefix}_complete_feature_dataset.csv",
        "lead_reliability": data_dir / f"{prefix}_lead_reliability.csv",
        "feature_reliability": data_dir / f"{prefix}_feature_reliability.csv",
        "record_reliability": data_dir / f"{prefix}_record_reliability.csv",
        "reliability_plot": plot_dir / f"{prefix}_lead_reliability.png",
    }


def _load_metadata() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Series]]:
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(f"PTB-XL metadata not found: {DATABASE_PATH}")
    if not SCP_STATEMENTS_PATH.is_file():
        raise FileNotFoundError(
            f"PTB-XL SCP statement metadata not found: {SCP_STATEMENTS_PATH}"
        )

    database = pd.read_csv(DATABASE_PATH, dtype={"scp_codes": str})
    statements = pd.read_csv(SCP_STATEMENTS_PATH, index_col=0)
    if not {"ecg_id", "filename_hr", "scp_codes"}.issubset(database.columns):
        raise ValueError("PTB-XL database metadata is missing required columns.")

    rows_by_record_id: dict[str, pd.Series] = {}
    for _, row in database.iterrows():
        filename = str(row["filename_hr"])
        if filename and filename.lower() != "nan":
            rows_by_record_id[Path(filename).name] = row
            ecg_id = pd.to_numeric(row["ecg_id"], errors="coerce")
            if np.isfinite(ecg_id):
                rows_by_record_id[str(int(ecg_id))] = row
    return database, statements, rows_by_record_id


def _resolve_record(
    requested_id: str,
    rows_by_record_id: dict[str, pd.Series],
) -> tuple[str, pd.Series | None]:
    requested = requested_id.strip()
    if requested.lower().endswith((".hea", ".dat")):
        requested = Path(requested).stem
    else:
        requested = Path(requested).name

    row = rows_by_record_id.get(requested)
    if row is None and requested.isdigit():
        row = rows_by_record_id.get(str(int(requested)))
    if row is None:
        return requested, None
    record_id = Path(str(row["filename_hr"])).name
    return record_id, row


def _diagnostic_labels(
    metadata_row: pd.Series,
    statements: pd.DataFrame,
) -> dict[str, Any]:
    """Keep the original SCP codes and add mapped diagnostic labels."""
    raw_codes = metadata_row["scp_codes"]
    original_codes = str(raw_codes) if pd.notna(raw_codes) else ""
    try:
        parsed_codes = ast.literal_eval(original_codes) if original_codes else {}
    except (ValueError, SyntaxError) as exc:
        raise ValueError(
            f"Could not parse PTB-XL scp_codes for ECG {metadata_row['ecg_id']}: {exc}"
        ) from exc
    if not isinstance(parsed_codes, dict):
        raise ValueError(
            f"PTB-XL scp_codes for ECG {metadata_row['ecg_id']} is not a dictionary."
        )

    diagnostic_labels: list[dict[str, Any]] = []
    for code, likelihood_value in parsed_codes.items():
        code = str(code)
        if code not in statements.index:
            continue
        statement = statements.loc[code]
        if isinstance(statement, pd.DataFrame):
            raise ValueError(f"Duplicate SCP statement metadata for code {code!r}.")
        diagnostic_flag = pd.to_numeric(
            pd.Series([statement.get("diagnostic")]),
            errors="coerce",
        ).iloc[0]
        likelihood = pd.to_numeric(
            pd.Series([likelihood_value]),
            errors="coerce",
        ).iloc[0]
        if pd.isna(diagnostic_flag) or diagnostic_flag != 1.0:
            continue
        if pd.isna(likelihood) or likelihood <= 0.0:
            continue

        diagnostic_labels.append(
            {
                "code": code,
                "likelihood": float(likelihood),
                "description": (
                    str(statement["description"])
                    if pd.notna(statement.get("description"))
                    else ""
                ),
                "diagnostic_class": (
                    str(statement["diagnostic_class"])
                    if pd.notna(statement.get("diagnostic_class"))
                    else ""
                ),
                "diagnostic_subclass": (
                    str(statement["diagnostic_subclass"])
                    if pd.notna(statement.get("diagnostic_subclass"))
                    else ""
                ),
            }
        )

    return {
        "ptbxl_ecg_id": int(metadata_row["ecg_id"]),
        "patient_id": metadata_row.get("patient_id", np.nan),
        "filename_hr": str(metadata_row["filename_hr"]),
        "scp_codes_original": original_codes,
        "diagnostic_codes_json": json.dumps(
            [label["code"] for label in diagnostic_labels],
            ensure_ascii=False,
        ),
        "diagnostic_labels_json": json.dumps(
            diagnostic_labels,
            ensure_ascii=False,
        ),
        "diagnostic_label_count": len(diagnostic_labels),
    }


def _save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.8g")


def _validate_record_features(
    feature_table: pd.DataFrame,
    frequency_table: pd.DataFrame,
    lead_names: list[str],
    intervals: pd.DataFrame,
) -> None:
    """Check core Stage 4 invariants before accepting one record."""
    if feature_table["lead"].astype(str).tolist() != lead_names:
        raise ValueError("Amplitude feature rows do not match the ECG lead order.")
    if frequency_table["lead"].astype(str).tolist() != lead_names:
        raise ValueError("Frequency feature rows do not match the ECG lead order.")
    if len(feature_table) != len(lead_names) or len(frequency_table) != len(lead_names):
        raise ValueError("Expected one amplitude and frequency feature row per lead.")

    amplitude_columns = (
        "mean_amplitude_mv",
        "standard_deviation_mv",
        "minimum_amplitude_mv",
        "maximum_amplitude_mv",
        "rms_amplitude_mv",
    )
    amplitude_values = feature_table[list(amplitude_columns)].to_numpy(dtype=float)
    if not np.isfinite(amplitude_values).all():
        raise ValueError("One or more lead amplitude features are unavailable or invalid.")

    numeric_frequency_columns = (
        "dominant_frequency_hz",
        "spectral_entropy_normalized",
        "total_spectral_power_mv2",
    )
    frequency_values = frequency_table[list(numeric_frequency_columns)].to_numpy(
        dtype=float
    )
    if not np.isfinite(frequency_values).all():
        raise ValueError("One or more lead frequency features are unavailable or invalid.")
    if not frequency_table["spectral_status"].astype(str).eq("available").all():
        raise ValueError("One or more leads have unavailable frequency features.")

    for value_column, status_column in stage4_validation.INTERVALS.values():
        values = pd.to_numeric(intervals[value_column], errors="coerce").to_numpy(
            dtype=float
        )
        statuses = intervals[status_column].astype(str).str.strip().str.lower().to_numpy()
        for value, status in zip(values, statuses):
            if status in {"valid", "available"} and not np.isfinite(value):
                raise ValueError(
                    f"{status_column} marks a measurement available but its value is missing."
                )
            if (
                status not in {"valid", "available"}
                and "suspicious" not in status
                and "invalid" not in status
                and np.isfinite(value)
            ):
                raise ValueError(
                    f"{status_column} marks a measurement unavailable but its value is finite."
                )


def process_record(
    record_id: str,
    metadata_row: pd.Series,
    statements: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    """Run all existing signal and scoring functions for one selected record."""
    paths = _record_paths(record_id)
    for key in ("data_dir", "loading_plot", "preprocessing_plot"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    record_path = str(metadata_row["filename_hr"])

    # 1. Load and visualize this PTB-XL recording. The raw dataset is read only.
    raw_signal, fs, lead_names, units = ecg_loader.load_ecg_record(
        record_path=record_path,
        dataset_dir=DATASET_DIR,
        return_units=True,
    )
    ecg_loader.verify_ecg_data(raw_signal, fs, lead_names)
    ecg_loader.plot_12_lead_ecg(
        signal=raw_signal,
        fs=fs,
        lead_names=lead_names,
        units=units,
        output_path=paths["loading_plot"],
        record_label=record_path,
    )

    # 2. Run the existing Butterworth/sosfiltfilt preprocessing unchanged.
    filtered_signal, sos = preprocessing.preprocess_ecg_signal(
        raw_signal=raw_signal,
        fs=fs,
        lowcut_hz=preprocessing.LOWCUT_HZ,
        highcut_hz=preprocessing.HIGHCUT_HZ,
        order=preprocessing.FILTER_ORDER,
    )
    powerline_stats = preprocessing.evaluate_powerline_attenuation(
        sos=sos,
        raw_signal=raw_signal,
        processed_signal=filtered_signal,
        fs=fs,
        powerline_hz=preprocessing.POWERLINE_HZ,
    )
    preprocessing.verify_processed_ecg(filtered_signal, fs, lead_names)
    preprocessing.save_processed_ecg(
        output_path=paths["preprocessed"],
        raw_signal=raw_signal,
        processed_signal=filtered_signal,
        fs=fs,
        lead_names=lead_names,
        units=units,
        record_path=record_path,
        lowcut_hz=preprocessing.LOWCUT_HZ,
        highcut_hz=preprocessing.HIGHCUT_HZ,
        order=preprocessing.FILTER_ORDER,
        attenuation_50hz_db=float(powerline_stats["theoretical_attenuation_db"]),
    )
    preprocessing.plot_preprocessing_comparison(
        raw_signal=raw_signal,
        processed_signal=filtered_signal,
        fs=fs,
        lead_names=lead_names,
        units=units,
        output_path=paths["preprocessing_plot"],
        record_label=record_path,
    )

    # 3. Assess signal quality using the existing lead-wise algorithm.
    quality_report = quality_assessment.assess_lead_quality(
        filtered_signal,
        fs,
        lead_names,
    )
    quality_assessment.save_quality_report(quality_report, paths["quality"])
    quality_assessment.plot_quality_scores(quality_report, paths["quality_plot"])

    # 4. Delineate PQRST on filtered lead II using the saved preprocessing.
    ecg, stored_fs, stored_leads, lead_ii_index = (
        waveform_delineation.load_preprocessed_ecg(paths["preprocessed"])
    )
    if stored_fs != fs or stored_leads != lead_names:
        raise ValueError("Preprocessed ECG metadata changed unexpectedly.")
    lead_ii = ecg[:, lead_ii_index].copy()
    detected_waves = waveform_delineation.delineate_pqrst(lead_ii, fs)
    waveform_table = waveform_delineation.create_waveform_table(
        detected_waves,
        fs,
        lead_names[lead_ii_index],
    )
    _save_csv(waveform_table, paths["waveform"])
    waveform_delineation.save_waveform_plot(
        lead_ii,
        fs,
        detected_waves,
        output_path=paths["waveform_plot"],
    )

    # 5. Calculate per-beat intervals from the existing delineation output.
    interval_ecg, interval_fs, interval_leads, interval_lead_ii, delineation = (
        interval_extraction.load_inputs(
            paths["preprocessed"],
            paths["waveform"],
        )
    )
    interval_lead = interval_ecg[:, interval_lead_ii].copy()
    r_peaks = interval_extraction.extract_r_peaks(
        delineation,
        sample_count=interval_lead.size,
    )
    p_peak_matches = interval_extraction.extract_p_peak_matches(
        delineation,
        r_peaks,
        sample_count=interval_lead.size,
    )
    boundaries = interval_extraction.delineate_boundaries(
        interval_lead,
        interval_fs,
        r_peaks,
    )
    per_beat = interval_extraction.calculate_per_beat_intervals(
        r_peaks,
        boundaries,
        interval_fs,
        lead_name=interval_leads[interval_lead_ii],
        p_peak_matches=p_peak_matches,
    )
    per_beat = interval_extraction.add_research_measurements(
        per_beat, interval_lead, interval_fs, delineation
    )
    interval_summary = interval_extraction.summarize_intervals(per_beat)
    _save_csv(per_beat, paths["intervals"])
    _save_csv(interval_summary, paths["interval_summary"])
    interval_extraction.plot_interval_measurements(
        interval_lead,
        interval_fs,
        per_beat,
        output_path=paths["interval_plot"],
    )

    # 6. Reuse saved R-peaks and valid RR intervals for feature extraction.
    feature_ecg, _raw_ecg, feature_fs, feature_leads = (
        feature_extraction.load_preprocessed_ecg(paths["preprocessed"])
    )
    detected_r_peaks = feature_extraction.load_detected_r_peaks(
        paths["waveform"],
        feature_ecg.shape[0],
    )
    valid_rr = feature_extraction.load_valid_rr_intervals(
        paths["intervals"],
        detected_r_peaks,
        feature_fs,
    )
    hrv_features = feature_extraction.calculate_time_domain_hrv(valid_rr)
    feature_table = feature_extraction.extract_features(
        feature_ecg,
        feature_leads,
        detected_r_peaks,
        valid_rr,
        hrv_features,
    )
    low_hz, high_hz = feature_extraction.get_filtered_frequency_range(
        paths["preprocessed"],
        feature_fs,
    )
    frequency_table, spectra = feature_extraction.calculate_frequency_features(
        feature_ecg,
        feature_fs,
        feature_leads,
        low_hz,
        high_hz,
    )
    _save_csv(feature_table, paths["features"])
    _save_csv(frequency_table, paths["frequency_features"])
    feature_extraction.plot_r_peak_detection(
        feature_ecg,
        feature_fs,
        feature_leads,
        detected_r_peaks,
        output_path=paths["r_peak_plot"],
    )
    feature_extraction.plot_frequency_spectra(
        spectra,
        frequency_table,
        feature_leads,
        low_hz,
        high_hz,
        output_path=paths["frequency_plot"],
    )

    # 7. Build the existing Stage 4 record schema and check its core invariants.
    _validate_record_features(
        feature_table,
        frequency_table,
        feature_leads,
        per_beat,
    )
    record_dataset, _interval_counts, _valid_intervals = (
        stage4_validation.build_consolidated_dataset(
            record_id,
            feature_fs,
            feature_leads,
            feature_table,
            frequency_table,
            per_beat,
            hrv_features,
        )
    )
    record_dataset.loc[0, "duration_seconds"] = feature_ecg.shape[0] / feature_fs
    record_dataset.loc[0, "record_path"] = record_path
    record_dataset = record_dataset.assign(**_diagnostic_labels(metadata_row, statements))
    _save_csv(record_dataset, paths["complete_features"])

    # 8. Apply the existing rule-based reliability formulas to this record.
    lead_reliability = reliability.build_lead_reliability(quality_report)
    quality_scores = dict(
        zip(
            lead_reliability["lead"].astype(str),
            lead_reliability["normalized_lead_reliability_score"].astype(float),
        )
    )
    feature_reliability = reliability.build_feature_reliability(
        quality_scores,
        record_dataset,
        per_beat,
    )
    record_reliability = reliability.build_record_reliability(
        record_id,
        lead_reliability,
        feature_reliability,
    )
    feature_scores = feature_reliability["feature_reliability_score"].to_numpy(
        dtype=float
    )
    record_score = float(record_reliability.loc[0, "record_reliability_score"])
    if (
        not np.isfinite(feature_scores).all()
        or not ((feature_scores >= 0.0) & (feature_scores <= 1.0)).all()
        or not np.isfinite(record_score)
        or not 0.0 <= record_score <= 1.0
    ):
        raise ValueError("Reliability scores failed finite [0, 1] validation.")

    _save_csv(lead_reliability, paths["lead_reliability"])
    _save_csv(feature_reliability, paths["feature_reliability"])
    _save_csv(record_reliability, paths["record_reliability"])
    reliability.plot_lead_reliability(
        lead_reliability,
        output_path=paths["reliability_plot"],
    )

    expected_outputs = [
        path
        for path in paths.values()
        if path.suffix in {".npz", ".csv", ".png"}
    ]
    missing_outputs = [
        str(path)
        for path in expected_outputs
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_outputs:
        raise FileNotFoundError(
            "Record outputs are missing or empty: " + ", ".join(missing_outputs)
        )

    labels = _diagnostic_labels(metadata_row, statements)
    return (
        record_dataset.iloc[0].to_dict(),
        {
            **record_reliability.iloc[0].to_dict(),
            **{
                key: labels[key]
                for key in DIAGNOSTIC_METADATA_COLUMNS
                if key != "filename_hr"
            },
        },
        paths,
    )


def _combined_outputs(
    failed_record_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine valid per-record outputs, retaining earlier successful records."""
    feature_rows: list[pd.DataFrame] = []
    reliability_rows: list[pd.DataFrame] = []
    if not OUTPUT_ROOT.exists():
        return pd.DataFrame(), pd.DataFrame()

    for record_dir in sorted(path for path in OUTPUT_ROOT.iterdir() if path.is_dir()):
        record_id = record_dir.name
        if record_id in failed_record_ids:
            continue
        feature_path = record_dir / f"{record_id}_complete_feature_dataset.csv"
        reliability_path = record_dir / f"{record_id}_record_reliability.csv"
        if not feature_path.is_file() or not reliability_path.is_file():
            continue
        feature_frame = pd.read_csv(feature_path)
        reliability_frame = pd.read_csv(reliability_path)
        if (
            len(feature_frame) != 1
            or len(reliability_frame) != 1
            or str(feature_frame.loc[0, "record_id"]) != record_id
            or str(reliability_frame.loc[0, "record_id"]) != record_id
        ):
            continue
        feature_rows.append(feature_frame)
        label_columns = [
            column
            for column in DIAGNOSTIC_METADATA_COLUMNS
            if column in feature_frame.columns and column != "filename_hr"
        ]
        reliability_rows.append(
            reliability_frame.merge(
                feature_frame[["record_id", *label_columns]],
                on="record_id",
                how="left",
                validate="one_to_one",
            )
        )

    if not feature_rows:
        return pd.DataFrame(), pd.DataFrame()
    combined_features = pd.concat(feature_rows, ignore_index=True, sort=False)
    combined_reliability = pd.concat(
        reliability_rows,
        ignore_index=True,
        sort=False,
    )
    if combined_features["record_id"].duplicated().any():
        raise ValueError("Combined feature dataset contains duplicate record IDs.")
    if combined_reliability["record_id"].duplicated().any():
        raise ValueError("Combined reliability report contains duplicate record IDs.")
    return combined_features, combined_reliability


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process a selected batch of PTB-XL records at 500 Hz."
    )
    parser.add_argument(
        "--records",
        nargs="+",
        default=DEFAULT_RECORDS,
        metavar="RECORD_ID",
        help=(
            "PTB-XL record stem(s), e.g. 00001_hr 00002_hr; "
            "defaults to the first five records including 00001_hr."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    attempted_records = list(args.records)
    print("=== PTB-XL Multi-Record ECG Pipeline ===")
    print(f"Dataset: {DATASET_DIR}")
    print(f"Selected records: {', '.join(attempted_records)}")

    try:
        _database, statements, rows_by_record_id = _load_metadata()
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Cannot load PTB-XL metadata: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    selections: list[tuple[str, str, pd.Series | None]] = []
    seen_record_ids: set[str] = set()
    for requested in attempted_records:
        record_id, metadata_row = _resolve_record(requested, rows_by_record_id)
        if metadata_row is not None and record_id in seen_record_ids:
            raise SystemExit(f"Duplicate selected record ID: {record_id}")
        if metadata_row is not None:
            seen_record_ids.add(record_id)
        selections.append((requested, record_id, metadata_row))

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    statuses: list[dict[str, Any]] = []
    failed_record_ids: set[str] = set()

    for number, (requested, record_id, metadata_row) in enumerate(selections, start=1):
        print(f"\n[{number}/{len(selections)}] Processing {requested} ({record_id})")
        if metadata_row is None:
            message = "record ID was not found in PTB-XL metadata"
            print(f"  FAIL: {message}")
            statuses.append(
                {
                    "requested_record_id": requested,
                    "record_id": record_id,
                    "status": "failed",
                    "error": message,
                    "output_directory": str(OUTPUT_ROOT / record_id),
                }
            )
            failed_record_ids.add(record_id)
            continue

        try:
            _, reliability_row, paths = process_record(
                record_id,
                metadata_row,
                statements,
            )
            print(
                "  PASS: completed all stages; record reliability="
                f"{float(reliability_row['record_reliability_score']):.4f}"
            )
            statuses.append(
                {
                    "requested_record_id": requested,
                    "record_id": record_id,
                    "status": "processed",
                    "error": "",
                    "output_directory": str(paths["data_dir"]),
                }
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"  FAIL: {message}", file=sys.stderr)
            statuses.append(
                {
                    "requested_record_id": requested,
                    "record_id": record_id,
                    "status": "failed",
                    "error": message,
                    "output_directory": str(OUTPUT_ROOT / record_id),
                }
            )
            failed_record_ids.add(record_id)

    combined_features, combined_reliability = _combined_outputs(failed_record_ids)
    combined_feature_path = OUTPUT_ROOT / "combined_feature_dataset.csv"
    combined_reliability_path = OUTPUT_ROOT / "combined_reliability_report.csv"
    status_path = OUTPUT_ROOT / "batch_record_status.csv"
    failures_path = OUTPUT_ROOT / "batch_failures.csv"

    if combined_features.empty:
        combined_features = pd.DataFrame(
            columns=[
                "record_id",
                "sampling_frequency_hz",
                *DIAGNOSTIC_METADATA_COLUMNS,
            ]
        )
    if combined_reliability.empty:
        combined_reliability = pd.DataFrame(
            columns=[
                "record_id",
                "record_reliability_score",
                *[
                    column
                    for column in DIAGNOSTIC_METADATA_COLUMNS
                    if column != "filename_hr"
                ],
            ]
        )
    _save_csv(combined_features, combined_feature_path)
    _save_csv(combined_reliability, combined_reliability_path)

    status_frame = pd.DataFrame(
        statuses,
        columns=[
            "requested_record_id",
            "record_id",
            "status",
            "error",
            "output_directory",
        ],
    )
    _save_csv(status_frame, status_path)
    _save_csv(
        status_frame.loc[status_frame["status"] == "failed"],
        failures_path,
    )

    attempted_count = len(attempted_records)
    successful_count = int((status_frame["status"] == "processed").sum())
    failed_count = attempted_count - successful_count
    print("\n=== Multi-record batch summary ===")
    print(f"Records attempted: {attempted_count}")
    print(f"Successfully processed: {successful_count}")
    print(f"Failed: {failed_count}")
    print(f"Records in combined feature dataset: {len(combined_features)}")
    print("Output files:")
    print(f"  Per-record outputs: {OUTPUT_ROOT}\\<record_id>\\")
    print(f"  Per-record plots:   {PLOT_ROOT}\\<record_id>\\")
    print(f"  Combined features:  {combined_feature_path}")
    print(f"  Combined reliability: {combined_reliability_path}")
    print(f"  Batch status:       {status_path}")
    print(f"  Failures:           {failures_path}")

    if failed_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
