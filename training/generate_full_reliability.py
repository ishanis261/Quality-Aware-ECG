"""Generate full PTB-XL reliability outputs using the existing formulas.

This is a streaming, read-only raw-signal pass. It reuses src.quality_assessment,
src.reliability, waveform delineation, and interval extraction. It writes full
record-, lead-, and feature-level CSVs into a new directory and never touches
the existing 12-record reliability outputs.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.prepare_labels import prepare_multilabel_dataframe
from src import ecg_loader, interval_extraction, preprocessing, quality_assessment, reliability, waveform_delineation


def valid_rr_intervals(intervals: pd.DataFrame, r_peaks: np.ndarray, fs: float) -> list[tuple[int, float]]:
    consecutive = {(int(a), int(b)) for a, b in zip(r_peaks[:-1], r_peaks[1:])}
    result: list[tuple[int, float]] = []
    for _, row in intervals.iterrows():
        if str(row.get("rr_status", "")).strip().lower() != "available":
            continue
        try:
            beat = int(row["beat_number"]); current = int(row["r_peak_sample"]); following = int(row["next_r_peak_sample"]); rr = float(row["rr_interval_ms"])
        except (TypeError, ValueError, OverflowError):
            continue
        expected = (following - current) * 1000.0 / fs
        if np.isfinite(rr) and rr > 0 and (current, following) in consecutive and np.isclose(rr, expected, rtol=0.0, atol=0.02):
            result.append((beat, rr))
    return sorted(result, key=lambda item: item[0])


def interval_table(filtered: np.ndarray, fs: float, lead_names: list[str]) -> pd.DataFrame:
    lead_ii = next((i for i, name in enumerate(lead_names) if str(name).strip().upper() == "II"), 1)
    detected = waveform_delineation.delineate_pqrst(filtered[:, lead_ii].copy(), fs)
    waveform = waveform_delineation.create_waveform_table(detected, fs, lead_names[lead_ii])
    r_peaks = interval_extraction.extract_r_peaks(waveform, sample_count=filtered.shape[0])
    p_matches = interval_extraction.extract_p_peak_matches(waveform, r_peaks, sample_count=filtered.shape[0])
    boundaries = interval_extraction.delineate_boundaries(filtered[:, lead_ii].copy(), fs, r_peaks)
    return interval_extraction.calculate_per_beat_intervals(r_peaks, boundaries, fs, lead_name=lead_names[lead_ii], p_peak_matches=p_matches)


def process_one(row: pd.Series, feature_row: pd.DataFrame, raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw, fs, lead_names, _units = ecg_loader.load_ecg_record(row["filename_hr"], dataset_dir=raw_dir, return_units=True)
    filtered, _ = preprocessing.preprocess_ecg_signal(raw, fs=fs, lowcut_hz=preprocessing.LOWCUT_HZ, highcut_hz=preprocessing.HIGHCUT_HZ, order=preprocessing.FILTER_ORDER)
    with contextlib.redirect_stdout(io.StringIO()):
        quality = quality_assessment.assess_lead_quality(filtered, fs, lead_names)
    lead_rel = reliability.build_lead_reliability(quality)
    quality_scores = dict(zip(lead_rel["lead"].astype(str), lead_rel["normalized_lead_reliability_score"].astype(float)))
    intervals = interval_table(filtered, fs, lead_names)
    feature_rel = reliability.build_feature_reliability(quality_scores, feature_row, intervals)
    record_id = str(feature_row.iloc[0]["record_id"])
    record_rel = reliability.build_record_reliability(record_id, lead_rel, feature_rel)
    metadata = {"ecg_id": int(row["ecg_id"]), "patient_id": row["patient_id"], "strat_fold": int(row["strat_fold"]), "filename_hr": str(row["filename_hr"]), "NORM": int(row["NORM"]), "MI": int(row["MI"]), "STTC": int(row["STTC"]), "HYP": int(row["HYP"]), "CD": int(row["CD"])}
    lead_rel = lead_rel.assign(**metadata)
    feature_rel = feature_rel.assign(**metadata)
    record_rel = record_rel.assign(**metadata, reliability_score=record_rel["record_reliability_score"].astype(float))
    return record_rel, lead_rel, feature_rel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dataset-dir", type=Path, required=True)
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true", help="Resume by skipping ECG IDs already committed in record_reliability.csv.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: args.output_dir / f"{name}.csv" for name in ("record_reliability", "lead_reliability", "feature_reliability", "status")}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not args.resume:
        raise FileExistsError("Refusing to overwrite reliability outputs; use --resume to append only missing ECG IDs: " + ", ".join(existing))

    raw = pd.read_csv(args.raw_dataset_dir / "ptbxl_database.csv", dtype={"scp_codes": str})
    eligible = prepare_multilabel_dataframe(raw, scp_statements_path=args.raw_dataset_dir / "scp_statements.csv", drop_unlabeled=True)
    features = pd.read_csv(args.features_csv)
    required = {"record_id", "ecg_id"}
    if not required.issubset(features.columns):
        raise ValueError(f"Full feature dataset is missing required columns: {sorted(required - set(features.columns))}")
    feature_by_id = features.set_index("record_id", drop=False)
    if feature_by_id.index.duplicated().any():
        raise ValueError("Full feature dataset contains duplicate record_id values.")
    if args.limit > 0:
        eligible = eligible.iloc[:args.limit].copy()

    completed_ids: set[int] = set()
    if args.resume and paths["record_reliability"].is_file():
        committed = pd.read_csv(paths["record_reliability"], usecols=["ecg_id", "record_id"])
        completed_ids = set(pd.to_numeric(committed["ecg_id"], errors="raise").astype(int))
        for name, required_column in (("lead_reliability", "ecg_id"), ("feature_reliability", "ecg_id")):
            if paths[name].is_file():
                ids = set(pd.to_numeric(pd.read_csv(paths[name], usecols=[required_column])[required_column], errors="raise").astype(int))
                if ids != completed_ids:
                    raise ValueError(f"Committed reliability coverage mismatch in {name}: record={len(completed_ids)}, {name}={len(ids)}")
        eligible = eligible.loc[~eligible["ecg_id"].isin(completed_ids)].copy()
        if not paths["status"].exists():
            previous = pd.DataFrame({"ecg_id": sorted(completed_ids), "record_id": committed.set_index("ecg_id").loc[sorted(completed_ids), "record_id"].to_numpy(), "status": "already_processed_before_resume", "error": ""})
            previous.to_csv(paths["status"], index=False)
        print(f"Resume mode: {len(completed_ids)} committed records will be skipped; {len(eligible)} records remain.", flush=True)

    buffers: dict[str, list[pd.DataFrame]] = {"record_reliability": [], "lead_reliability": [], "feature_reliability": []}
    statuses: list[dict[str, Any]] = []
    header_written = {key: paths[key].is_file() and paths[key].stat().st_size > 0 for key in buffers}
    for position, (_, row) in enumerate(eligible.iterrows(), start=1):
        record_id = Path(str(row["filename_hr"])).name
        try:
            if record_id not in feature_by_id.index:
                raise KeyError(f"No numerical feature row for {record_id}")
            outputs = process_one(row, feature_by_id.loc[[record_id]], args.raw_dataset_dir)
            for key, frame in zip(("record_reliability", "lead_reliability", "feature_reliability"), outputs):
                buffers[key].append(frame)
            statuses.append({"ecg_id": int(row["ecg_id"]), "record_id": record_id, "status": "processed", "error": ""})
        except Exception as exc:
            statuses.append({"ecg_id": int(row["ecg_id"]), "record_id": record_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        if position % 25 == 0 or position == len(eligible):
            for key, frames in buffers.items():
                if frames:
                    pd.concat(frames, ignore_index=True).to_csv(paths[key], mode="a", header=not header_written[key], index=False)
                    header_written[key] = True
                    buffers[key].clear()
            if statuses:
                pd.DataFrame(statuses).to_csv(paths["status"], mode="a", header=not paths["status"].exists() or paths["status"].stat().st_size == 0, index=False)
                statuses.clear()
        if position % args.progress_every == 0 or position == len(eligible):
            print(f"Processed {position}/{len(eligible)} remaining; committed_total={len(completed_ids) + position}; failures_in_last_batch={sum(s['status']=='failed' for s in statuses)}", flush=True)

    failed = 0
    if paths["status"].is_file():
        status_frame = pd.read_csv(paths["status"])
        failed = int(status_frame["status"].astype(str).eq("failed").sum())
    print(json.dumps({"eligible_records": len(eligible) + len(completed_ids), "newly_processed_records": len(eligible) - failed, "committed_records": len(completed_ids) + len(eligible) - failed, "failed_records": failed, "output_dir": str(args.output_dir), "files": {k: str(v) for k, v in paths.items()}}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
