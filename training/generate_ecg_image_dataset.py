"""M7: Generate a labelled, patient-wise 12-lead ECG graph image dataset from PTB-XL.

Renders original PTB-XL numerical 500 Hz 12-lead recordings onto a calibrated,
fixed-geometry pink ECG grid image suitable for M8 image-based CNN training.

Design & safety guarantees:
- Reuses canonical superclass label mapping (``preprocessing.prepare_labels``) and
  patient-wise fold splits (``preprocessing.split_dataset``: folds 1-8 train,
  fold 9 validation, fold 10 test).
- Explicitly rejects any patient overlap across splits.
- Supports multi-label classification across ``NORM, MI, STTC, HYP, CD``.
- Renders ALL 12 canonical leads (``I, II, III, aVR, aVL, aVF, V1..V6``) for the
  complete 10.0 seconds (5,000 samples) at exact fixed scale (25 mm/s, 10 mm/mV,
  3 px/mm -> 864 x 960 px) with 1 mV x 0.2 s calibration pulses on every row.
- Never draws diagnostic labels, patient IDs, ecg_ids, or fold numbers into image
  pixels (prevents shortcut/label leakage during M8 CNN training).
- Never modifies existing trained models, thresholds, or the native ECG pipeline.
- Tags every record with ``source_type = "ptbxl_rendered_synthetic_image"`` so rendered
  ECG images are never confused with genuine clinical photographs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.inference_pipeline import (
    MODEL_LEADS,
    MODEL_SAMPLE_COUNT,
    MODEL_SAMPLING_RATE_HZ,
)
from preprocessing.prepare_labels import (
    DIAGNOSTIC_CLASSES,
    prepare_multilabel_dataframe,
)
from preprocessing.split_dataset import (
    TEST_FOLD,
    TRAIN_FOLDS,
    VAL_FOLD,
    split_by_ptbxl_folds,
)
from src.ecg_loader import (
    DEFAULT_PTBXL_DATASET_DIR,
    load_ptbxl_metadata,
    load_ptbxl_record,
)

SOURCE_TYPE = "ptbxl_rendered_synthetic_image"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "ecg_image_dataset"

DISPLAY_LEAD_NAMES: dict[str, str] = {
    "I": "I",
    "II": "II",
    "III": "III",
    "AVR": "aVR",
    "AVL": "aVL",
    "AVF": "aVF",
    "V1": "V1",
    "V2": "V2",
    "V3": "V3",
    "V4": "V4",
    "V5": "V5",
    "V6": "V6",
}

SPLIT_DIR_MAP: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test": "test",
}


@dataclass(frozen=True)
class RenderConfig:
    """Immutable, deterministic geometry and styling configuration for M7 PNGs."""

    pixels_per_mm: int = 3
    paper_speed_mm_s: float = 25.0
    gain_mm_per_mv: float = 10.0
    sampling_rate_hz: float = MODEL_SAMPLING_RATE_HZ
    sample_count: int = MODEL_SAMPLE_COUNT
    canvas_width_px: int = 864
    canvas_height_px: int = 1140
    header_height_px: int = 36
    top_padding_px: int = 90  # 30 mm headroom above row 0 (+4.2 mV total from baseline)
    bottom_padding_px: int = 90  # 30 mm footroom below row 11 (-4.2 mV total from baseline)
    footer_height_px: int = 60
    left_margin_px: int = 84  # 28 mm: lead label + 1 mV calibration pulse
    right_margin_px: int = 30  # 10 mm
    row_height_px: int = 72  # 24 mm per lead row (12 * 72 = 864 px)
    center_per_lead_median: bool = True  # removes constant DC offset without rescaling mV gain
    pulse_width_mm: float = 5.0  # 0.2 s at 25 mm/s
    pulse_height_mm: float = 10.0  # 1.0 mV at 10 mm/mV
    layout: str = "12x1_full_10s"
    lead_order: tuple[str, ...] = MODEL_LEADS
    paper_bgr: tuple[int, int, int] = (245, 246, 255)
    minor_grid_bgr: tuple[int, int, int] = (208, 206, 245)
    major_grid_bgr: tuple[int, int, int] = (152, 146, 222)
    waveform_bgr: tuple[int, int, int] = (24, 22, 20)
    label_bgr: tuple[int, int, int] = (30, 26, 24)
    waveform_thickness: int = 1
    png_compression: int = 3

    @property
    def waveform_width_px(self) -> int:
        return int(round((self.sample_count / self.sampling_rate_hz) * self.paper_speed_mm_s * self.pixels_per_mm))

    @property
    def px_per_mv(self) -> float:
        return float(self.gain_mm_per_mv * self.pixels_per_mm)

    @property
    def config_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def baseline_y(self, row_index: int) -> int:
        return (
            self.header_height_px
            + self.top_padding_px
            + row_index * self.row_height_px
            + self.row_height_px // 2
        )


def build_ecg_template(config: RenderConfig = RenderConfig()) -> np.ndarray:
    """Build the reusable calibrated pink-grid 12-lead ECG background canvas (BGR)."""
    w, h = config.canvas_width_px, config.canvas_height_px
    grid_x0 = 0
    grid_x1 = w
    grid_y0 = config.header_height_px
    grid_y1 = h - config.footer_height_px

    if config.left_margin_px + config.waveform_width_px > w:
        raise ValueError("RenderConfig canvas_width_px is too small for the full 10 s waveform.")
    if (
        config.header_height_px
        + config.top_padding_px
        + len(config.lead_order) * config.row_height_px
        + config.bottom_padding_px
        + config.footer_height_px
        != h
    ):
        raise ValueError("RenderConfig vertical heights do not sum to canvas_height_px.")

    canvas = np.empty((h, w, 3), dtype=np.uint8)
    canvas[:, :] = config.paper_bgr

    # Draw minor (1 mm) and major (5 mm) grid lines cleanly inside the recording area.
    step_minor = config.pixels_per_mm
    step_major = config.pixels_per_mm * 5
    for x in range(grid_x0, grid_x1, step_minor):
        is_major = ((x - config.left_margin_px) % step_major) == 0
        color = config.major_grid_bgr if is_major else config.minor_grid_bgr
        cv2.line(canvas, (x, grid_y0), (x, grid_y1 - 1), color, 1, lineType=cv2.LINE_8)
    for y in range(grid_y0, grid_y1, step_minor):
        is_major = ((y - grid_y0) % step_major) == 0
        color = config.major_grid_bgr if is_major else config.minor_grid_bgr
        cv2.line(canvas, (grid_x0, y), (grid_x1 - 1, y), color, 1, lineType=cv2.LINE_8)

    # Outer border around recording grid.
    cv2.rectangle(canvas, (0, grid_y0), (w - 1, grid_y1 - 1), config.major_grid_bgr, 1)

    # Neutral header metadata (ZERO diagnostic/patient/fold leakage into pixels!).
    cv2.putText(
        canvas,
        "12-Lead ECG  |  25 mm/s   10 mm/mV   500 Hz   10.0 s  |  Canonical order: I-V6",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        config.label_bgr,
        1,
        cv2.LINE_AA,
    )

    # Neutral footer scale legend & explicit synthetic-render provenance tag.
    cv2.putText(
        canvas,
        "Grid: 1 mm = 0.04 s, 0.1 mV  |  5 mm = 0.20 s, 0.5 mV  |  Pulse: 1.0 mV x 0.20 s",
        (12, grid_y1 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        config.label_bgr,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Source: PTB-XL numerical recording rendered to grid image (synthetic render; not a clinical photograph)",
        (12, grid_y1 + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (90, 86, 84),
        1,
        cv2.LINE_AA,
    )

    # Lead labels and physical 1 mV x 0.2 s calibration pulses on every row.
    pulse_w = int(round(config.pulse_width_mm * config.pixels_per_mm))
    pulse_h = int(round(config.pulse_height_mm * config.pixels_per_mm))
    pulse_x0 = config.left_margin_px - pulse_w - 12  # leaves 4 mm gap before trace start
    lead_in = 6
    for idx, lead in enumerate(config.lead_order):
        base_y = config.baseline_y(idx)
        display_name = DISPLAY_LEAD_NAMES[lead]
        cv2.putText(
            canvas,
            display_name,
            (10, base_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            config.label_bgr,
            1,
            cv2.LINE_AA,
        )
        # Rectangular 1 mV calibration pulse connected to baseline.
        pulse_pts = np.array(
            [
                [pulse_x0 - lead_in, base_y],
                [pulse_x0, base_y],
                [pulse_x0, base_y - pulse_h],
                [pulse_x0 + pulse_w, base_y - pulse_h],
                [pulse_x0 + pulse_w, base_y],
                [pulse_x0 + pulse_w + lead_in, base_y],
            ],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pulse_pts], isClosed=False, color=config.waveform_bgr, thickness=1, lineType=cv2.LINE_AA)

    return canvas


def reorder_and_validate_signal(
    signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    config: RenderConfig = RenderConfig(),
) -> np.ndarray:
    """Validate shape, sampling rate, finiteness, and reorder leads to canonical order."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG signal array, got shape {arr.shape}.")
    if not np.isfinite(float(fs)) or abs(float(fs) - config.sampling_rate_hz) > 1e-6:
        raise ValueError(
            f"Expected sampling rate {config.sampling_rate_hz:g} Hz, got {fs!r}."
        )
    if arr.shape != (config.sample_count, len(config.lead_order)):
        raise ValueError(
            f"Expected shape ({config.sample_count}, {len(config.lead_order)}), got {arr.shape}."
        )
    if len(lead_names) != len(config.lead_order):
        raise ValueError(
            f"Expected {len(config.lead_order)} lead names, got {len(lead_names)}."
        )
    normalized_map = {str(name).strip().upper(): idx for idx, name in enumerate(lead_names)}
    missing = [lead for lead in config.lead_order if lead not in normalized_map]
    if missing:
        raise ValueError(f"Missing canonical lead(s): {', '.join(missing)}.")
    ordered = arr[:, [normalized_map[lead] for lead in config.lead_order]]
    if not np.isfinite(ordered).all():
        nonfinite_count = int((~np.isfinite(ordered)).sum())
        raise ValueError(f"Signal contains {nonfinite_count} non-finite sample(s) (NaN/Inf).")
    return ordered


def render_12_lead_ecg_image(
    signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    *,
    config: RenderConfig = RenderConfig(),
    template: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Render one validated 12-lead ECG onto a calibrated pink-grid BGR image.

    Returns ``(image_bgr, clipped_sample_count)``. Every single sample is plotted
    with 1/16-pixel subpixel precision without downsampling or per-lead rescaling.
    """
    ordered = reorder_and_validate_signal(signal, fs, lead_names, config=config)
    canvas = template.copy() if template is not None else build_ecg_template(config)

    n_samples = ordered.shape[0]
    x_shift = 4  # 1/16 px subpixel precision in cv2.polylines
    scale_factor = float(1 << x_shift)
    x_coords = (
        config.left_margin_px
        + np.arange(n_samples, dtype=np.float64)
        * (config.waveform_width_px / float(max(n_samples - 1, 1)))
    )
    x_int = np.rint(x_coords * scale_factor).astype(np.int32)

    y_min_px = config.header_height_px + 1
    y_max_px = config.canvas_height_px - config.footer_height_px - 2
    clipped_total = 0

    for idx in range(len(config.lead_order)):
        base_y = float(config.baseline_y(idx))
        lead_mv = ordered[:, idx]
        if config.center_per_lead_median:
            # Constant vertical shift per lead removes DC offset while preserving
            # exact 10 mm/mV gain, slope, QRS voltage, and ST/T morphology.
            lead_mv = lead_mv - float(np.median(lead_mv))
        y_float = base_y - lead_mv * config.px_per_mv
        clipped_mask = (y_float < y_min_px) | (y_float > y_max_px)
        clipped_total += int(clipped_mask.sum())
        y_clamped = np.clip(y_float, y_min_px, y_max_px)
        y_int = np.rint(y_clamped * scale_factor).astype(np.int32)
        pts = np.column_stack((x_int, y_int)).reshape((-1, 1, 2))
        cv2.polylines(
            canvas,
            [pts],
            isClosed=False,
            color=config.waveform_bgr,
            thickness=config.waveform_thickness,
            lineType=cv2.LINE_AA,
            shift=x_shift,
        )

    return canvas, clipped_total


def verify_no_patient_leakage(records_df: pd.DataFrame) -> dict[str, Any]:
    """Independently verify zero patient overlap across train/validation/test splits."""
    split_patients: dict[str, set[Any]] = {}
    for split_name in ("train", "validation", "test"):
        part = records_df.loc[records_df["split"] == split_name]
        split_patients[split_name] = set(part["patient_id"].dropna().unique())
    tv = len(split_patients["train"] & split_patients["validation"])
    tt = len(split_patients["train"] & split_patients["test"])
    vt = len(split_patients["validation"] & split_patients["test"])
    leakage_free = (tv == 0) and (tt == 0) and (vt == 0)
    if not leakage_free:
        raise ValueError(
            f"Patient leakage detected: train∩validation={tv}, "
            f"train∩test={tt}, validation∩test={vt}."
        )
    return {
        "leakage_free": True,
        "train_patients": len(split_patients["train"]),
        "validation_patients": len(split_patients["validation"]),
        "test_patients": len(split_patients["test"]),
        "overlap_train_validation": tv,
        "overlap_train_test": tt,
        "overlap_validation_test": vt,
    }


def _classify_load_error(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return "missing_wfdb_file"
    msg = str(exc).lower()
    if "non-finite" in msg:
        return "corrupted_nonfinite_signal"
    if "sampling rate" in msg or "expected shape" in msg or "expected 2d" in msg:
        return "invalid_shape_or_fs"
    if "lead" in msg:
        return "missing_or_invalid_lead"
    return "load_error"


def _process_one_row(
    row_dict: dict[str, Any],
    *,
    dataset_dir: Path,
    output_dir: Path,
    config: RenderConfig,
    template: np.ndarray,
    overwrite: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    ecg_id = int(row_dict["ecg_id"])
    split_name = str(row_dict["split"])
    filename_hr = str(row_dict["filename_hr"])
    rel_image = f"{split_name}/{ecg_id:05d}.png"
    out_path = output_dir / rel_image

    try:
        signal, fs, lead_names, _units = load_ptbxl_record(filename_hr, dataset_dir)
        image_bgr, clipped_count = render_12_lead_ecg_image(
            signal,
            fs,
            lead_names,
            config=config,
            template=template,
        )
        if overwrite or not out_path.is_file():
            ok, encoded = cv2.imencode(
                ".png",
                image_bgr,
                [cv2.IMWRITE_PNG_COMPRESSION, config.png_compression],
            )
            if not ok:
                raise RuntimeError("cv2.imencode failed for PNG output.")
            out_path.write_bytes(encoded.tobytes())
        size_bytes = int(out_path.stat().st_size)
    except Exception as exc:
        return None, {
            "ecg_id": ecg_id,
            "patient_id": row_dict.get("patient_id"),
            "strat_fold": row_dict.get("strat_fold"),
            "split": split_name,
            "filename_hr": filename_hr,
            "reason": _classify_load_error(exc),
            "detail": str(exc),
        }

    meta_row = {
        "ecg_id": ecg_id,
        "patient_id": int(row_dict["patient_id"]),
        "strat_fold": int(row_dict["strat_fold"]),
        "split": split_name,
        "source_type": SOURCE_TYPE,
        "filename_hr": filename_hr,
        "image_rel_path": rel_image,
        "image_width": config.canvas_width_px,
        "image_height": config.canvas_height_px,
        "file_size_bytes": size_bytes,
        "scp_codes": str(row_dict["scp_codes"]),
        "diagnostic_superclasses": str(row_dict["diagnostic_superclasses"]),
        "num_diagnostic_labels": int(row_dict["num_diagnostic_labels"]),
        **{cls: int(row_dict[cls]) for cls in DIAGNOSTIC_CLASSES},
        "sampling_rate_hz": config.sampling_rate_hz,
        "sample_count": config.sample_count,
        "duration_seconds": config.sample_count / config.sampling_rate_hz,
        "clipped_sample_count": clipped_count,
        "rendering_config_id": config.config_id,
    }
    return meta_row, None


def compute_dataset_statistics(
    records_df: pd.DataFrame,
    skipped_df: pd.DataFrame,
    config: RenderConfig,
) -> dict[str, Any]:
    """Compute complete split, class, multilabel, clipping, and leakage statistics."""
    leakage = verify_no_patient_leakage(records_df) if not records_df.empty else {"leakage_free": True}
    per_split: dict[str, Any] = {}
    for split_name in ("train", "validation", "test"):
        part = records_df.loc[records_df["split"] == split_name]
        per_split[split_name] = {
            "image_count": int(len(part)),
            "unique_patients": int(part["patient_id"].nunique()) if not part.empty else 0,
            "class_counts": {cls: int(part[cls].sum()) for cls in DIAGNOSTIC_CLASSES},
            "multilabel_counts": {
                str(k): int(v)
                for k, v in sorted(part["num_diagnostic_labels"].value_counts().to_dict().items())
            },
            "total_bytes": int(part["file_size_bytes"].sum()) if not part.empty else 0,
        }
    total_bytes = int(records_df["file_size_bytes"].sum()) if not records_df.empty else 0
    clipped_records = (
        int((records_df["clipped_sample_count"] > 0).sum()) if not records_df.empty else 0
    )
    clipping_by_class: dict[str, dict[str, Any]] = {}
    for cls in DIAGNOSTIC_CLASSES:
        if records_df.empty:
            clipping_by_class[cls] = {"positive_records": 0, "clipped_records": 0, "clipping_rate": 0.0}
            continue
        pos = records_df.loc[records_df[cls] == 1]
        pos_clipped = int((pos["clipped_sample_count"] > 0).sum())
        clipping_by_class[cls] = {
            "positive_records": int(len(pos)),
            "clipped_records": pos_clipped,
            "clipping_rate": round(pos_clipped / len(pos), 6) if len(pos) else 0.0,
        }
    skipped_by_reason = (
        {str(k): int(v) for k, v in sorted(skipped_df["reason"].value_counts().to_dict().items())}
        if not skipped_df.empty
        else {}
    )
    return {
        "dataset_name": "PTB-XL Rendered 12-Lead ECG Graph Image Dataset (M7)",
        "source_type": SOURCE_TYPE,
        "not_clinical_photographs": True,
        "split_protocol": {
            "train_folds": list(TRAIN_FOLDS),
            "validation_fold": VAL_FOLD,
            "test_fold": TEST_FOLD,
        },
        "total_images": int(len(records_df)),
        "total_unique_patients": int(records_df["patient_id"].nunique()) if not records_df.empty else 0,
        "total_skipped_records": int(len(skipped_df)),
        "skipped_by_reason": skipped_by_reason,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "records_with_clipped_samples": clipped_records,
        "clipping_rate": round(clipped_records / len(records_df), 6) if not records_df.empty else 0.0,
        "clipping_by_class": clipping_by_class,
        "class_names": list(DIAGNOSTIC_CLASSES),
        "class_counts": {cls: int(records_df[cls].sum()) for cls in DIAGNOSTIC_CLASSES},
        "multilabel_counts": {
            str(k): int(v)
            for k, v in sorted(records_df["num_diagnostic_labels"].value_counts().to_dict().items())
        } if not records_df.empty else {},
        "splits": per_split,
        "patient_leakage_verification": leakage,
        "rendering_config": {**asdict(config), "config_id": config.config_id},
    }


def generate_dataset(
    *,
    dataset_dir: Path = DEFAULT_PTBXL_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config: RenderConfig = RenderConfig(),
    limit_per_split: int | None = None,
    workers: int = 4,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate the full (or limited) M7 PTB-XL ECG image dataset and manifests."""
    started = time.perf_counter()
    metadata_dir = output_dir / "metadata"
    for dir_name in ("train", "validation", "test", "metadata"):
        (output_dir / dir_name).mkdir(parents=True, exist_ok=True)

    raw_meta = load_ptbxl_metadata(dataset_dir)
    scp_path = dataset_dir / "scp_statements.csv"
    labeled_with_all = prepare_multilabel_dataframe(
        raw_meta,
        scp_path,
        min_likelihood=0.0,
        drop_unlabeled=False,
    )
    unlabeled_df = labeled_with_all.loc[labeled_with_all["num_diagnostic_labels"] == 0]
    skipped_rows: list[dict[str, Any]] = [
        {
            "ecg_id": int(r["ecg_id"]),
            "patient_id": r.get("patient_id"),
            "strat_fold": r.get("strat_fold"),
            "split": (
                "train"
                if int(r["strat_fold"]) in TRAIN_FOLDS
                else "validation"
                if int(r["strat_fold"]) == VAL_FOLD
                else "test"
            ),
            "filename_hr": str(r["filename_hr"]),
            "reason": "unlabeled_no_superclass",
            "detail": "No SCP code maps to NORM, MI, STTC, HYP, or CD at min_likelihood=0.0.",
        }
        for _, r in unlabeled_df.iterrows()
    ]

    labeled_df = labeled_with_all.loc[labeled_with_all["num_diagnostic_labels"] > 0].copy()
    splits = split_by_ptbxl_folds(labeled_df)

    work_items: list[dict[str, Any]] = []
    for raw_key, split_df in splits.items():
        split_name = SPLIT_DIR_MAP[raw_key]
        part = split_df.sort_values("ecg_id").reset_index(drop=True)
        if limit_per_split is not None:
            part = part.head(int(limit_per_split))
        part = part.assign(split=split_name)
        work_items.extend(part.to_dict(orient="records"))

    template = build_ecg_template(config)
    records: list[dict[str, Any]] = []

    def _run(item: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        return _process_one_row(
            item,
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            config=config,
            template=template,
            overwrite=overwrite,
        )

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for meta_row, skip_row in pool.map(_run, work_items, chunksize=32):
                if meta_row is not None:
                    records.append(meta_row)
                if skip_row is not None:
                    skipped_rows.append(skip_row)
    else:
        for item in work_items:
            meta_row, skip_row = _run(item)
            if meta_row is not None:
                records.append(meta_row)
            if skip_row is not None:
                skipped_rows.append(skip_row)

    records_df = pd.DataFrame(records)
    if not records_df.empty:
        records_df = records_df.sort_values(["split", "ecg_id"]).reset_index(drop=True)
    skipped_df = pd.DataFrame(skipped_rows)
    if not skipped_df.empty:
        skipped_df = skipped_df.sort_values(["reason", "ecg_id"]).reset_index(drop=True)

    # Save CSV manifests.
    records_df.to_csv(metadata_dir / "all_records.csv", index=False)
    for split_name in ("train", "validation", "test"):
        part = records_df.loc[records_df["split"] == split_name] if not records_df.empty else records_df
        part.to_csv(metadata_dir / f"{split_name}.csv", index=False)
    skipped_df.to_csv(metadata_dir / "skipped_records.csv", index=False)

    manifest = compute_dataset_statistics(records_df, skipped_df, config)
    manifest["generation_runtime_seconds"] = round(time.perf_counter() - started, 2)
    manifest["raw_metadata_records"] = int(len(raw_meta))
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M7: Render PTB-XL 500 Hz 12-lead ECG recordings to calibrated PNG graph images."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_PTBXL_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_dataset(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        limit_per_split=args.limit_per_split,
        workers=max(1, int(args.workers)),
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
