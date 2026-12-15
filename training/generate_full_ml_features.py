"""Generate the full real PTB-XL numerical feature table for tabular ML.

The runner reuses the project's loader, preprocessing, waveform delineation,
interval extraction, feature extraction, and Stage 4 wide-table builder. It
does not create plots or retain waveforms in memory, and it writes only its
own output files. No synthetic data are used.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.prepare_labels import prepare_multilabel_dataframe
from src import ecg_loader, feature_extraction, interval_extraction, preprocessing, stage4_validation, waveform_delineation


def _valid_rr_intervals(
    intervals: pd.DataFrame,
    r_peaks: np.ndarray,
    fs: float,
) -> list[tuple[int, float]]:
    """Match feature_extraction.load_valid_rr_intervals without temporary files."""
    consecutive = {(int(a), int(b)) for a, b in zip(r_peaks[:-1], r_peaks[1:])}
    valid: list[tuple[int, float]] = []
    for _, row in intervals.iterrows():
        status = str(row.get("rr_status", "")).strip().lower()
        if status != "available" or "suspicious" in status or "unavailable" in status:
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
        expected = (following - current) * 1000.0 / fs
        if np.isfinite(rr_ms) and rr_ms > 0 and (current, following) in consecutive and np.isclose(rr_ms, expected, rtol=0.0, atol=0.02):
            valid.append((beat, rr_ms))
    return sorted(valid, key=lambda item: item[0])


def extract_record(row: pd.Series, raw_dataset_dir: Path) -> dict[str, Any]:
    """Extract one record using the existing project pipeline functions."""
    raw, fs, lead_names, _units = ecg_loader.load_ecg_record(row["filename_hr"], dataset_dir=raw_dataset_dir, return_units=True)
    filtered, _sos = preprocessing.preprocess_ecg_signal(raw, fs=fs, lowcut_hz=preprocessing.LOWCUT_HZ, highcut_hz=preprocessing.HIGHCUT_HZ, order=preprocessing.FILTER_ORDER)
    with contextlib.redirect_stdout(io.StringIO()):
        preprocessing.verify_processed_ecg(filtered, fs, lead_names)

    lead_ii_index = next((i for i, name in enumerate(lead_names) if str(name).strip().upper() == "II"), 1)
    detected = waveform_delineation.delineate_pqrst(filtered[:, lead_ii_index].copy(), fs)
    waveform = waveform_delineation.create_waveform_table(detected, fs, lead_names[lead_ii_index])
    r_peaks = interval_extraction.extract_r_peaks(waveform, sample_count=filtered.shape[0])
    p_matches = interval_extraction.extract_p_peak_matches(waveform, r_peaks, sample_count=filtered.shape[0])
    boundaries = interval_extraction.delineate_boundaries(filtered[:, lead_ii_index].copy(), fs, r_peaks)
    per_beat = interval_extraction.calculate_per_beat_intervals(r_peaks, boundaries, fs, lead_name=lead_names[lead_ii_index], p_peak_matches=p_matches)
    valid_rr = _valid_rr_intervals(per_beat, r_peaks, fs)
    hrv = feature_extraction.calculate_time_domain_hrv(valid_rr)
    amplitude = feature_extraction.extract_features(filtered, lead_names, r_peaks, valid_rr, hrv)
    low_hz, high_hz = preprocessing.LOWCUT_HZ, preprocessing.HIGHCUT_HZ
    frequency, _spectra = feature_extraction.calculate_frequency_features(filtered, fs, lead_names, low_hz, high_hz)
    consolidated, _counts, _valid_values = stage4_validation.build_consolidated_dataset(
        Path(str(row["filename_hr"])).name, fs, lead_names, amplitude, frequency, per_beat, hrv
    )
    consolidated.loc[0, "duration_seconds"] = filtered.shape[0] / fs
    metadata = {
        "ecg_id": int(row["ecg_id"]),
        "ptbxl_ecg_id": int(row["ecg_id"]),
        "patient_id": row["patient_id"],
        "strat_fold": int(row["strat_fold"]),
        "filename_hr": str(row["filename_hr"]),
        "record_path": str(row["filename_hr"]),
        "scp_codes_original": str(row["scp_codes"]),
        "diagnostic_superclasses": str(row["diagnostic_superclasses"]),
        "num_diagnostic_labels": int(row["num_diagnostic_labels"]),
        **{cls: int(row[cls]) for cls in ("NORM", "MI", "STTC", "HYP", "CD")},
    }
    result = {**consolidated.iloc[0].to_dict(), **metadata}
    return result


def _extract_record_worker(
    task: tuple[int, dict[str, Any], str],
) -> tuple[int, dict[str, Any] | None, dict[str, Any]]:
    position, row_data, raw_dataset_dir = task
    row = pd.Series(row_data)
    record_id = Path(str(row["filename_hr"])).name
    try:
        result = extract_record(row, Path(raw_dataset_dir))
        status = {"ecg_id": int(row["ecg_id"]), "record_id": record_id, "status": "processed", "error": ""}
        return position, result, status
    except Exception as exc:  # preserve failures for audit and continue
        status = {
            "ecg_id": int(row["ecg_id"]),
            "record_id": record_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        return position, None, status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dataset-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--status-csv", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Real-record smoke limit; 0 processes all eligible records.")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel record-extraction workers.")
    parser.add_argument("--resume", action="store_true", help="Continue an existing feature CSV, skipping completed ECG IDs.")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    raw = pd.read_csv(args.raw_dataset_dir / "ptbxl_database.csv", dtype={"scp_codes": str})
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.status_csv.parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if not args.output_csv.is_file():
            raise FileNotFoundError(f"Cannot resume without an existing feature table: {args.output_csv}")
        cached_ids: set[int] = set()
        with args.output_csv.open("r", encoding="utf-8-sig", newline="") as feature_file:
            reader = csv.reader(feature_file)
            header = next(reader, [])
            if "ecg_id" not in header:
                raise ValueError(f"Feature table is missing ecg_id: {args.output_csv}")
            id_column = header.index("ecg_id")
            for line_number, row in enumerate(reader, start=2):
                if len(row) <= id_column:
                    raise ValueError(f"Feature table has an incomplete row at line {line_number}.")
                record_id = int(row[id_column])
                if record_id in cached_ids:
                    raise ValueError(f"Feature table contains duplicate ecg_id {record_id}: {args.output_csv}")
                cached_ids.add(record_id)
        raw_ids = set(raw["ecg_id"].astype(int))
        unknown_ids = cached_ids - raw_ids
        if unknown_ids:
            raise ValueError(f"Cached feature table contains ECG IDs outside the PTB-XL data: {sorted(unknown_ids)[:10]}")
        raw_pending = raw.loc[~raw["ecg_id"].astype(int).isin(cached_ids)].copy()
        prepared = prepare_multilabel_dataframe(
            raw_pending,
            scp_statements_path=args.raw_dataset_dir / "scp_statements.csv",
            drop_unlabeled=True,
        )
        statuses: list[dict[str, Any]] = [
            {
                "ecg_id": int(row["ecg_id"]),
                "record_id": Path(str(row["filename_hr"])).name,
                "status": "processed",
                "error": "",
            }
            for _, row in raw.loc[raw["ecg_id"].astype(int).isin(cached_ids)].iterrows()
        ]
        header_written = True
    else:
        if args.output_csv.exists():
            raise FileExistsError(f"Refusing to overwrite existing feature table: {args.output_csv}")
        if args.status_csv.exists():
            raise FileExistsError(f"Refusing to overwrite existing status table: {args.status_csv}")
        cached_ids = set()
        prepared = prepare_multilabel_dataframe(
            raw,
            scp_statements_path=args.raw_dataset_dir / "scp_statements.csv",
            drop_unlabeled=True,
        )
        statuses = []
        header_written = False

    if args.limit > 0:
        prepared = prepared.iloc[:args.limit].copy()
    eligible_count = len(cached_ids) + len(prepared)
    buffer: list[dict[str, Any]] = []
    successes = len(cached_ids)
    failures = 0
    pending_count = len(prepared)
    processed_count = 0

    def tasks():
        for position, (_, row) in enumerate(prepared.iterrows(), start=1):
            yield position, row.to_dict(), str(args.raw_dataset_dir)

    def consume(results) -> None:
        nonlocal header_written, successes, failures, processed_count
        for position, result, status in results:
            statuses.append(status)
            processed_count += 1
            if result is None:
                failures += 1
            else:
                successes += 1
                buffer.append(result)
            if len(buffer) >= 100 or processed_count == pending_count:
                if buffer:
                    pd.DataFrame(buffer).to_csv(args.output_csv, mode="a", header=not header_written, index=False)
                    header_written = True
                    buffer.clear()
            if processed_count % args.progress_every == 0 or processed_count == pending_count:
                print(f"Processed {len(cached_ids) + processed_count}/{eligible_count}; successes={successes}; failures={failures}", flush=True)

    if args.workers > 1:
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[variable] = "1"
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            consume(executor.map(_extract_record_worker, tasks(), chunksize=args.workers * 2))
    else:
        consume(map(_extract_record_worker, tasks()))

    if pending_count == 0:
        print(f"All {eligible_count} records already have cached features.", flush=True)

    if buffer:
        pd.DataFrame(buffer).to_csv(args.output_csv, mode="a", header=not header_written, index=False)
        header_written = True
        buffer.clear()

    pd.DataFrame(statuses).to_csv(args.status_csv, index=False)
    failed = sum(s["status"] == "failed" for s in statuses)
    print(json.dumps({"eligible_records": eligible_count, "processed_records": eligible_count - failed, "failed_records": failed, "output_csv": str(args.output_csv), "status_csv": str(args.status_csv)}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
