"""Presentation components for the quality-aware ECG research dashboard."""

from __future__ import annotations

from io import BytesIO
from datetime import datetime
import hashlib
import json
import logging
import math
import pickle
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from xgboost.core import XGBoostError

from deployment.inference_pipeline import (
    ECGAnalysis,
    MODEL_LEADS,
    analyze_ecg_signal,
    load_uploaded_ecg,
)
from deployment.predict import ECGModelBundle
from src.ecg_loader import (
    DEFAULT_PTBXL_DATASET_DIR,
    load_ptbxl_metadata,
    load_ptbxl_record,
    search_ptbxl_metadata,
)
from ui.risk_assessment import (
    EMERGENCY_WARNING,
    RELIABILITY_CAUTION_BOUNDARY,
    build_risk_assessment,
)
from ui.report_serialization import serialize_research_report
from ui.ecg_image_loader import (
    ECGImagePage,
    ECGImagePageProcessing,
    crop_ecg_image,
    inspection_as_dict,
    load_ecg_image_document,
    process_ecg_image_page,
)
from ui.ecg_image_processing import LeadRegion, digitize_lead_region
from ui.report_exports import build_pdf_report, build_png_summary, build_waveform_png
from ui.single_lead_image_page import render_single_lead_image_page
from ui.ecg_printed_report import extract_printed_ecg_report, printed_report_as_dict
from ui.package_image_results import (
    matching_package_output,
    render_package_image_results,
    render_printed_ecg_report_sections,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_PATH = PROJECT_ROOT / "deployment" / "model_config.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_ORDER = (
    "xgboost",
    "reliability_guided_xgboost",
    "reliability_guided_xgboost_full",
    "cnn",
)
MODEL_LABELS = {
    "xgboost": "Baseline XGBoost",
    "reliability_guided_xgboost": "Reliability-guided XGBoost",
    "reliability_guided_xgboost_full": "Reliability-guided XGBoost · full",
    "cnn": "1D convolutional neural network",
}
EVALUATION_REPORTS = (
    ("Baseline XGBoost", "xgboost_report.json"),
    ("Reliability-guided XGBoost", "reliability_guided_report.json"),
    ("Reliability-guided XGBoost · full", "reliability_guided_full_report.json"),
    ("1D convolutional neural network", "cnn_training_report.json"),
)
DOCTOR_NAVIGATION = (
    "Dashboard",
    "ECG Analysis",
    "Signal Quality",
    "Clinical Summary",
    "Reports",
    "Lead II image analysis",
)
RESEARCH_NAVIGATION = DOCTOR_NAVIGATION + (
    "Research Tools",
    "Model Evaluation",
)
NAVIGATION = DOCTOR_NAVIGATION
MODEL_STATUS_KEYS = {
    "xgboost": ("Baseline XGBoost", "xgboost"),
    "reliability_guided_xgboost": (
        "Reliability-Guided XGBoost",
        "reliability_xgboost",
    ),
    "reliability_guided_xgboost_full": (
        "Full Reliability-Guided XGBoost",
        "reliability_xgboost_full",
    ),
    "cnn": ("1D CNN", "cnn"),
}
LOGGER = logging.getLogger(__name__)
MODEL_INITIALIZATION_MESSAGE = (
    "The saved ECG models could not be initialized. This recording was not analyzed. "
    "Please contact the system maintainer."
)
MODEL_INFERENCE_MESSAGE = (
    "The saved ECG models could not analyze this recording. Please try again or "
    "contact the system maintainer."
)
_MODEL_OPERATION_ERRORS = (
    AttributeError,
    EOFError,
    ImportError,
    IndexError,
    KeyError,
    OSError,
    pickle.UnpicklingError,
    RuntimeError,
    TypeError,
    ValueError,
    XGBoostError,
)


class ModelInitializationError(RuntimeError):
    """Raised when the cached model bundle could not be initialized."""


class ModelInferenceError(RuntimeError):
    """Raised when the initialized model bundle cannot predict a record."""


def _apply_dashboard_styles() -> None:
    """Apply the neutral visual system used throughout the ECG workspace."""
    st.html(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: var(--background-color);
        }
        [data-testid="stHeader"] { background: rgba(255, 255, 255, 0.94); border-bottom: 1px solid #d8e0e5; }
        [data-testid="stSidebar"] { border-right: 1px solid #d8e0e5; background: #f2f5f7; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius: 8px; padding: 0.38rem 0.5rem; margin: 0.12rem 0; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label::before { display: inline-block; width: 1.55rem; color: #3b6970; font-size: 1rem; font-weight: 650; text-align: center; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(1)::before { content: "⌂"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(2)::before { content: "∿"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(3)::before { content: "✓"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(4)::before { content: "≡"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(5)::before { content: "▤"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(6)::before { content: "⚙"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(7)::before { content: "▥"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: #e4eeee; color: #315d63; font-weight: 650; }
        [data-testid="stMainBlockContainer"] { max-width: 1480px; padding-top: 2rem; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-color: #d8e0e5 !important; background: #ffffff; box-shadow: 0 3px 12px rgba(35, 54, 63, 0.035); }
        [class*="st-key-app_hero"] { border: 1px solid #d8e0e5; border-radius: 14px; box-shadow: 0 5px 16px rgba(35, 54, 63, 0.04); background: #ffffff; }
        [class*="st-key-upload_ecg_hero_card"] { border: 1.5px solid #c9d5da; border-radius: 14px; box-shadow: 0 6px 18px rgba(35, 54, 63, 0.05); background: #ffffff; }
        [class*="st-key-upload_ecg_hero_card"] [data-testid="stFileUploaderDropzone"] { border: 2px dashed #9aadb5; border-radius: 10px; padding: 1.15rem 1.1rem; background: #f7f9fa; }
        [class*="st-key-analysis_card"], [class*="st-key-dashboard_card"], [class*="st-key-output_card"] { border-radius: 12px; }
        div.stButton > button[kind="primary"] { box-shadow: 0 3px 9px rgba(49, 93, 99, 0.14); font-weight: 650; }
        [data-testid="stMetric"] { background: #ffffff; border: 1px solid #e0e6e9; border-radius: 10px; padding: 0.75rem; }
        [data-testid="stMetricLabel"] { color: #586970; }
        [data-testid="stAlert"] { border-radius: 9px; }
        [data-testid="stFileUploaderDropzoneInstructions"] small { color: #586970; }
        @media (max-width: 900px) { [data-testid="stMainBlockContainer"] { padding-top: 1rem; } }
        </style>
        """
    )


def _page_header(title: str, subtitle: str, icon: str) -> None:
    with st.container(border=True, key="app_hero"):
        eyebrow_col, context_col = st.columns([3.2, 1], vertical_alignment="center")
        with eyebrow_col:
            st.title(title, icon=icon, anchor=False)
            st.markdown(subtitle)
        with context_col:
            st.caption(datetime.now().strftime("%A, %d %B %Y"))
            active_name = st.session_state.get("analysis_record_name")
            st.caption(f"Active record\n{active_name}" if active_name else "No active record")


def _navigate_to_page(page: str) -> None:
    st.session_state["dashboard_navigation"] = page


def _navigate_to_analysis() -> None:
    _navigate_to_page("Dashboard")


def _model_readiness_status() -> tuple[dict[str, bool], str | None]:
    bundle, error_type = _model_bundle_state()
    return (
        {
            model_key: bundle is not None
            and getattr(bundle, bundle_attribute, None) is not None
            for model_key, (_, bundle_attribute) in MODEL_STATUS_KEYS.items()
        },
        error_type,
    )


def _render_sidebar() -> tuple[str, bool]:
    dev_mode = bool(st.session_state.get("developer_research_mode", False))
    nav_options = RESEARCH_NAVIGATION if dev_mode else DOCTOR_NAVIGATION
    if (
        "dashboard_navigation" in st.session_state
        and st.session_state["dashboard_navigation"] not in nav_options
    ):
        st.session_state["dashboard_navigation"] = "Dashboard"

    with st.sidebar:
        st.markdown("### ♡ 12-lead ECG")
        st.caption("Review workspace")
        st.space("small")
        page = st.radio(
            "Workspace",
            options=nav_options,
            key="dashboard_navigation",
            label_visibility="collapsed",
        )
        st.space("small")
        active_name = st.session_state.get("analysis_record_name")
        if active_name:
            st.caption(f"**Active record:** {active_name}")
        st.divider()
        dev_mode = st.toggle(
            "Developer / Research Mode",
            value=dev_mode,
            key="developer_research_mode",
            help="Show internal dataset tools, saved model evaluation, and image diagnostics.",
        )
        if dev_mode:
            model_status, model_error = _model_readiness_status()
            dataset_present = (
                (DEFAULT_PTBXL_DATASET_DIR / "ptbxl_database.csv").is_file()
                and (DEFAULT_PTBXL_DATASET_DIR / "records500").is_dir()
            )
            st.badge(
                "PTB-XL available" if dataset_present else "PTB-XL not found",
                icon=":material/database:",
                color="green" if dataset_present else "gray",
            )
            initialized_models = sum(model_status.values())
            st.caption(
                f"{initialized_models} / {len(MODEL_STATUS_KEYS)} models initialized · "
                "500 Hz · 10 s"
            )
            for model_key, (model_label, _) in MODEL_STATUS_KEYS.items():
                ready = model_status[model_key]
                st.badge(
                    f"{model_label}: {'Ready' if ready else 'Unavailable'}",
                    icon=":material/check_circle:" if ready else ":material/error:",
                    color="green" if ready else "gray",
                )
            if model_error is not None:
                st.caption(
                    "Model initialization failed; diagnostic details were recorded in "
                    "the application log."
                )
    return page, dev_mode


@st.cache_resource
def _model_bundle_state() -> tuple[ECGModelBundle | None, str | None]:
    try:
        return ECGModelBundle(), None
    except _MODEL_OPERATION_ERRORS as exc:
        LOGGER.exception("Could not initialize the ECG model bundle")
        return None, type(exc).__name__


def _model_bundle() -> ECGModelBundle:
    bundle, _ = _model_bundle_state()
    if bundle is None:
        raise ModelInitializationError(MODEL_INITIALIZATION_MESSAGE) from None
    return bundle


def _predict_analysis(analysis: ECGAnalysis) -> dict[str, Any]:
    bundle = _model_bundle()
    try:
        return bundle.predict_all(
            analysis.model_features,
            analysis.raw_signal,
            analysis.sampling_rate,
            reliability_score=analysis.reliability_score,
        )
    except _MODEL_OPERATION_ERRORS:
        LOGGER.exception("ECG model inference failed")
        raise ModelInferenceError(MODEL_INFERENCE_MESSAGE) from None


def _analysis_error_message(error: Exception) -> str:
    if isinstance(error, ModelInitializationError):
        return MODEL_INITIALIZATION_MESSAGE
    if isinstance(error, ModelInferenceError):
        return MODEL_INFERENCE_MESSAGE
    if isinstance(error, ValueError):
        return f"ECG input could not be validated or processed: {error}"
    return (
        "ECG analysis could not be completed. Check the input or contact the "
        "system maintainer."
    )


@st.cache_data(ttl="1h", max_entries=1)
def _ptbxl_metadata(dataset_dir: str) -> pd.DataFrame:
    return load_ptbxl_metadata(dataset_dir)


@st.cache_data(ttl="1h", max_entries=1)
def _saved_evaluation_reports(reports_dir: str) -> tuple[list[dict[str, Any]], list[str]]:
    root = Path(reports_dir)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for model_name, filename in EVALUATION_REPORTS:
        report_path = root / filename
        if not report_path.is_file():
            missing.append(filename)
            continue
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not read saved evaluation report '{report_path}': {exc}"
            ) from exc
        metrics = report.get("test_metrics", {})
        rows.append(
            {
                "Model": model_name,
                "Test samples": metrics.get("num_samples"),
                "Macro F1": metrics.get("macro_f1"),
                "Macro AUROC": metrics.get("macro_auroc"),
                "Sensitivity": metrics.get("macro_sensitivity"),
                "Specificity": metrics.get("macro_specificity"),
            }
        )
    return rows, missing


def _available_local_ecgs() -> list[Path]:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    if not processed_dir.is_dir():
        return []
    return sorted(processed_dir.rglob("*_preprocessed.npz"))


def _valid_interval_values(
    intervals: pd.DataFrame,
    value_column: str,
    status_column: str,
) -> np.ndarray:
    values = pd.to_numeric(intervals[value_column], errors="coerce")
    valid = intervals[status_column].astype(str).str.lower().isin(
        {"valid", "available"}
    )
    return values.loc[valid & np.isfinite(values)].to_numpy(dtype=float)


def _quality_band_label(score: float | None, *, complete: bool = True) -> str:
    if not complete:
        return "Incomplete"
    if score is None or not math.isfinite(score):
        return "Low"
    if score >= 0.75:
        return "High"
    if score >= 0.50:
        return "Moderate"
    return "Low"


def _analysis_time_label() -> str:
    value = st.session_state.get("analysis_completed_at")
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).astimezone().strftime(
                "%d %b %Y, %H:%M %Z"
            )
        except ValueError:
            return value
    return "Not recorded"


def _digital_reliability_explanation(analysis: ECGAnalysis) -> str:
    lead_scores = analysis.lead_reliability
    score_column = "normalized_lead_reliability_score"
    if {"lead", score_column}.issubset(lead_scores.columns):
        low_leads = lead_scores.loc[
            pd.to_numeric(lead_scores[score_column], errors="coerce")
            < RELIABILITY_CAUTION_BOUNDARY,
            "lead",
        ].astype(str).tolist()
        if low_leads:
            reason = "Lower reliability is associated with these leads: " + ", ".join(
                low_leads
            ) + ". Review their signal-quality details."
        elif analysis.reliability_score < 0.75:
            reason = (
                "The record-level score is below the high-reliability band; "
                "review per-lead signal quality and feature reliability."
            )
        else:
            reason = "No lead is below the existing caution threshold."
    else:
        reason = "Review per-lead signal quality and feature reliability for context."
    return (
        f"{reason} This score reflects signal and feature reliability, "
        "not diagnostic confidence or cardiac health."
    )


def _image_reliability_label(processing: ECGImagePageProcessing) -> str:
    reconstruction = processing.reconstruction
    if reconstruction.signal is None:
        return "Limited · incomplete reconstruction"
    if not processing.inspection.calibration_confirmed:
        return "Review required · calibration unverified"
    if reconstruction.warnings:
        return "Review recommended · extraction warnings"
    return "Technical extraction complete"


def _image_reliability_reasons(processing: ECGImagePageProcessing) -> str:
    reasons = []
    if not processing.inspection.calibration_confirmed:
        reasons.append("Physical image calibration is unverified.")
    if processing.reconstruction.signal is None:
        reasons.append(
            "A complete 10-second, 12-lead reconstruction was not validated; "
            "automated model analysis is disabled."
        )
    short_leads = [
        lead
        for lead, duration in processing.reconstruction.lead_durations.items()
        if 0 < duration < 10.0
    ]
    if short_leads:
        reasons.append(
            "Short strips (<10 seconds): " + ", ".join(short_leads) + "."
        )
    if not reasons:
        reasons.append(
            "Image-extraction status is qualitative; no numerical confidence "
            "percentage is calculated."
        )
    return " ".join(dict.fromkeys(reasons))


def _estimate_cardiac_axis_deg(analysis: ECGAnalysis) -> tuple[float | None, str]:
    """Estimate mean frontal QRS axis (Leads I & aVF) only when reliably measurable."""
    if not {"I", "AVF"}.issubset(analysis.lead_names):
        return None, "Unavailable (Lead I or aVF missing)"
    lead_rel = analysis.lead_reliability
    rel_map: dict[str, float] = {}
    if {"lead", "normalized_lead_reliability_score"}.issubset(lead_rel.columns):
        rel_map = {
            str(k): float(v)
            for k, v in zip(
                lead_rel["lead"],
                pd.to_numeric(lead_rel["normalized_lead_reliability_score"], errors="coerce"),
            )
            if np.isfinite(v)
        }
    rel_i = rel_map.get("I")
    rel_avf = rel_map.get("AVF")
    if rel_i is None or rel_avf is None or min(rel_i, rel_avf) < 0.50:
        return None, "Unavailable (Lead I or aVF reliability below 0.50)"
    if "r_peak_sample" not in analysis.intervals.columns:
        return None, "Unavailable (no validated R-peaks)"

    r_samples = (
        pd.to_numeric(analysis.intervals["r_peak_sample"], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )
    fs = float(analysis.sampling_rate)
    sig = analysis.filtered_signal
    idx_i = analysis.lead_names.index("I")
    idx_avf = analysis.lead_names.index("AVF")
    n_samples = sig.shape[0]
    base_pre = int(round(0.12 * fs))
    base_end = int(round(0.06 * fs))
    qrs_pre = int(round(0.045 * fs))
    qrs_post = int(round(0.055 * fs))

    beat_angles: list[float] = []
    for r_pos in r_samples:
        if r_pos - base_pre < 0 or r_pos + qrs_post >= n_samples:
            continue
        seg_base_i = sig[r_pos - base_pre : r_pos - base_end, idx_i]
        seg_base_f = sig[r_pos - base_pre : r_pos - base_end, idx_avf]
        if seg_base_i.size == 0 or seg_base_f.size == 0:
            continue
        b_i = float(np.median(seg_base_i))
        b_f = float(np.median(seg_base_f))
        qrs_i = sig[r_pos - qrs_pre : r_pos + qrs_post, idx_i] - b_i
        qrs_f = sig[r_pos - qrs_pre : r_pos + qrs_post, idx_avf] - b_f
        net_i = float(np.max(qrs_i) + np.min(qrs_i))
        net_f = float(np.max(qrs_f) + np.min(qrs_f))
        y_vec = (2.0 / math.sqrt(3.0)) * net_f
        if math.hypot(net_i, y_vec) < 0.12:
            continue
        beat_angles.append(math.atan2(y_vec, net_i))

    if len(beat_angles) < 3:
        return None, "Unavailable (fewer than 3 reliable beats)"
    cos_m = float(np.mean(np.cos(beat_angles)))
    sin_m = float(np.mean(np.sin(beat_angles)))
    resultant = math.hypot(cos_m, sin_m)
    if resultant < 1e-6:
        return None, "Unavailable (indeterminate beat vector)"
    circ_std_deg = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(min(1.0, resultant)))))
    if circ_std_deg > 30.0:
        return None, f"Unavailable (high beat-to-beat axis spread {circ_std_deg:.0f}°)"
    mean_deg = math.degrees(math.atan2(sin_m, cos_m))
    return round(mean_deg, 1), f"Available · {len(beat_angles)} beats · rel {min(rel_i, rel_avf):.2f}"


def _summary_features(analysis: ECGAnalysis) -> dict[str, Any]:
    intervals = analysis.intervals
    valid_rr = _valid_interval_values(intervals, "rr_interval_ms", "rr_status")
    valid_pr = _valid_interval_values(intervals, "pr_interval_ms", "pr_status")
    valid_qrs = _valid_interval_values(intervals, "qrs_duration_ms", "qrs_status")
    valid_qt = _valid_interval_values(intervals, "qt_interval_ms", "qt_status")
    valid_qtc = []
    valid_qtc_fridericia = []
    for _, row in intervals.iterrows():
        try:
            qt_ms = float(row["qt_interval_ms"])
            rr_ms = float(row["rr_interval_ms"])
        except (TypeError, ValueError):
            continue
        if (
            str(row["qt_status"]).lower() in {"valid", "available"}
            and str(row["rr_status"]).lower() in {"valid", "available"}
            and np.isfinite(qt_ms)
            and np.isfinite(rr_ms)
            and rr_ms > 0
        ):
            valid_qtc.append(qt_ms / np.sqrt(rr_ms / 1000.0))
            valid_qtc_fridericia.append(qt_ms / np.cbrt(rr_ms / 1000.0))

    def mean_or_none(values: np.ndarray | list[float]) -> float | None:
        return float(np.mean(values)) if len(values) else None

    axis_deg, axis_note = _estimate_cardiac_axis_deg(analysis)
    total_beats = int(len(intervals))
    hr_val = 60000.0 / float(np.mean(valid_rr)) if len(valid_rr) else None

    availability = {
        "heart_rate_bpm": (
            f"Available · {len(valid_rr)}/{total_beats} valid beats"
            if hr_val is not None
            else "Unavailable · insufficient RR intervals"
        ),
        "rr_interval_ms": (
            f"Available · {len(valid_rr)}/{total_beats} valid beats"
            if len(valid_rr)
            else "Unavailable · no valid RR intervals"
        ),
        "pr_interval_ms": (
            f"Available · {len(valid_pr)}/{total_beats} valid beats"
            if len(valid_pr)
            else "Unavailable · P-wave onset not reliably delineated"
        ),
        "qrs_duration_ms": (
            f"Available · {len(valid_qrs)}/{total_beats} valid beats"
            if len(valid_qrs)
            else "Unavailable · QRS boundaries not reliably delineated"
        ),
        "qt_interval_ms": (
            f"Available · {len(valid_qt)}/{total_beats} valid beats"
            if len(valid_qt)
            else "Unavailable · T-wave offset not reliably delineated"
        ),
        "qtc_bazett_ms": (
            f"Available · {len(valid_qtc)}/{total_beats} paired beats"
            if len(valid_qtc)
            else "Unavailable · requires valid QT and RR pairs"
        ),
        "qtc_fridericia_ms": (
            f"Available: {len(valid_qtc_fridericia)}/{total_beats} paired beats"
            if len(valid_qtc_fridericia)
            else "Unavailable: requires valid QT and RR pairs"
        ),
        "cardiac_axis_deg": axis_note,
    }

    return {
        "heart_rate_bpm": hr_val,
        "pr_interval_ms": mean_or_none(valid_pr),
        "qrs_duration_ms": mean_or_none(valid_qrs),
        "qt_interval_ms": mean_or_none(valid_qt),
        "qtc_bazett_ms": mean_or_none(valid_qtc),
        "qtc_fridericia_ms": mean_or_none(valid_qtc_fridericia),
        "rr_interval_ms": mean_or_none(valid_rr),
        "cardiac_axis_deg": axis_deg,
        "measurement_availability": availability,
        "valid_rr_count": int(len(valid_rr)),
        "detected_r_peaks": int(
            pd.to_numeric(intervals["r_peak_sample"], errors="coerce").notna().sum()
        )
        if "r_peak_sample" in intervals.columns
        else 0,
    }


def _render_metric_cards(
    metrics: dict[str, float | int | None],
    labels: tuple[tuple[str, str, str], ...],
) -> None:
    with st.grid(len(labels), min_column_width=180, gap="small"):
        for label, key, unit in labels:
            value = metrics.get(key)
            display = "Unavailable"
            if value is not None and np.isfinite(value):
                display = f"{value:.1f} {unit}"
            st.metric(label, display, border=True)


def _render_image_processing_results(
    processing: ECGImagePageProcessing,
    *,
    digest: str,
    page_number: int,
    original_image: Any,
) -> tuple[dict[str, Any], bool]:
    inspection = processing.inspection
    reconstruction = processing.reconstruction
    original_col, enhanced_col = st.columns(2, gap="small")
    original_col.image(
        original_image,
        caption=f"Original upload · page {page_number}",
        alt="Original uploaded ECG page",
        width="stretch",
    )
    rotation_label = {
        0: "0°",
        90: "90° clockwise",
        180: "180°",
        270: "90° counter-clockwise",
    }[inspection.orientation_degrees]
    orient_mode = (
        "Manually confirmed" if inspection.orientation_confirmed else "Auto-selected"
    )
    enhanced_col.image(
        processing.enhanced_image,
        caption=f"Enhanced and oriented · {rotation_label} ({orient_mode})",
        alt="Contrast-enhanced ECG page after orientation correction",
        width="stretch",
    )
    with st.container(border=True, key="reconstruction_quality_card"):
        st.subheader("Reconstruction quality", anchor=False)
        status_ready = reconstruction.signal is not None
        st.badge(
            "Validated for model inference"
            if status_ready
            else "Incomplete · model inference disabled",
            icon=":material/verified:" if status_ready else ":material/block:",
            color="green" if status_ready else "orange",
        )
        metrics = st.columns(4)
        metrics[0].metric(
            "Detected layout",
            inspection.detected_layout,
            border=True,
        )
        metrics[1].metric(
            "Grid confidence",
            (
                f"{inspection.grid_confidence:.0%}"
                if inspection.grid_detected
                else f"Not confirmed ({inspection.grid_confidence:.0%})"
            ),
            border=True,
        )
        metrics[2].metric(
            "Physical calibration",
            (
                f"Confirmed ({inspection.calibration_confidence:.0%} text confidence)"
                if inspection.calibration_confirmed
                else (
                    "Text recognized; scale unconfirmed"
                    if inspection.calibration_text_recognized
                    else "Not confirmed"
                )
            ),
            border=True,
        )
        metrics[3].metric(
            "OCR-confirmed leads",
            f"{len(inspection.explicit_leads)} / 12",
            border=True,
        )

        speed_text = (
            f"{inspection.paper_speed_mm_s:g} mm/s"
            if inspection.paper_speed_mm_s
            else "Not confirmed"
        )
        gain_text = (
            f"{inspection.gain_mm_per_mv:g} mm/mV"
            if inspection.gain_mm_per_mv
            else "Not confirmed"
        )
        boundary_note = (
            "4-corner boundary warped"
            if inspection.boundary_corrected
            else (
                f"Fine deskew {inspection.deskew_degrees:+.1f}°"
                if abs(inspection.deskew_degrees) >= 0.45
                else "Original framing retained (no 4-corner warp)"
            )
        )
        st.caption(
            f"Reconstruction status: {'Validated 5000 × 12 @ 500 Hz mV' if status_ready else 'Inference disabled'} · "
            f"Paper speed: {speed_text} · Voltage gain: {gain_text} · "
            f"Calibration pulses: {inspection.calibration_pulse_count} confirmed "
            f"({inspection.candidate_pulse_count} candidate(s)) · "
            f"OCR confidence {inspection.ocr_confidence:.0%} · "
            f"Orientation {rotation_label} ({orient_mode}, score {inspection.orientation_score:.2f}) · "
            f"{boundary_note}"
        )

        explicit_conf_text = (
            ", ".join(
                f"{lead} ({inspection.explicit_lead_confidences[lead]:.0%})"
                if lead in inspection.explicit_lead_confidences
                else lead
                for lead in inspection.explicit_leads
            )
            if inspection.explicit_leads
            else "None"
        )
        inferred_conf_text = (
            ", ".join(
                f"{lead} ({inspection.inferred_lead_confidences[lead]:.0%})"
                if lead in inspection.inferred_lead_confidences
                else lead
                for lead in inspection.inferred_leads
            )
            if inspection.inferred_leads
            else "None"
        )
        st.markdown(f"**OCR-confirmed lead labels:** {explicit_conf_text}")
        st.markdown(
            f"**Layout-inferred lead labels (not OCR-confirmed):** {inferred_conf_text}"
        )

        grid_caption = (
            f"Grid spacing: {inspection.grid_spacing_pixels or 'Not established'} px per small "
            f"square · {f'{inspection.pixels_per_mm:.2f}' if inspection.pixels_per_mm else 'Not established'} px/mm"
        )
        if inspection.grid_distortion_fraction is not None:
            grid_caption += (
                f" · validated grid score {inspection.grid_confidence:.0%} · "
                f"distortion {inspection.grid_distortion_fraction:.1%}"
            )
        if not inspection.grid_detected and inspection.grid_failure_reason:
            grid_caption += f" · validation note: {inspection.grid_failure_reason}"
        st.caption(grid_caption)
        if reconstruction.confidence is not None:
            st.caption(
                "Overall reconstruction evidence score: "
                f"{reconstruction.confidence:.0%} "
                "(minimum OCR, grid, calibration, and trace-coverage evidence; not a probability)."
            )

    diag_expander = st.expander(
        "Diagnostic view (intermediate processing overlays)",
        icon=":material/troubleshoot:",
        on_change="rerun",
        key=f"ecg_diag_view_{digest[:12]}_{page_number}",
    )
    if diag_expander.open:
        overlays = processing.diagnostic_images or {}
        if not overlays:
            st.caption("Diagnostic overlays are not available for this result.")
        else:
            overlay_specs = (
                ("corrected", "1. Corrected image", "Oriented and boundary-adjusted ECG image"),
                ("ocr_preprocessed", "2. OCR preprocessing & spans", "Illumination-normalized image with OCR boxes and metadata bands"),
                ("grid_overlay", "3. Detected grid overlay", "Detected grid periodicity lines overlaid on ECG image"),
                ("calibration_pulses", "4. Calibration pulse regions", "Confirmed green and candidate amber calibration pulse bounding boxes"),
                ("lead_regions", "5. Detected lead regions", "Detected lead strip boundaries and baselines by label source"),
                ("waveform_overlay", "6. Waveform extraction overlay", "Extracted trace centroids in cyan and missing intervals in red"),
            )
            for row_start in range(0, len(overlay_specs), 2):
                diag_cols = st.columns(2, gap="small")
                for col_offset, (ov_key, ov_title, ov_alt) in enumerate(
                    overlay_specs[row_start : row_start + 2]
                ):
                    ov_img = overlays.get(ov_key)
                    if ov_img is not None:
                        diag_cols[col_offset].image(
                            ov_img,
                            caption=ov_title,
                            alt=ov_alt,
                            width="stretch",
                        )

    with st.expander("Extracted text for verification"):
        st.text(inspection.ocr_text or "No text was recognized.")

    st.subheader("Printed values (OCR, unverified)", anchor=False)
    st.caption(
        "Text extracted from the printed report; these values are not waveform-derived "
        "measurements and are not used for model inference."
    )
    if inspection.printed_measurements:
        printed_rows = [
            {
                "Measurement": name,
                "Value": details.get("value"),
                "Unit": details.get("unit"),
                "OCR confidence": details.get("ocr_confidence"),
                "Source text": details.get("source_text"),
                "Status": details.get("status"),
            }
            for name, details in inspection.printed_measurements.items()
        ]
        st.dataframe(
            pd.DataFrame(printed_rows),
            hide_index=True,
            width="stretch",
            alt="Unverified ECG values read by OCR, with confidence and source text",
        )
    else:
        st.caption("No structured printed measurement values matched the OCR text.")

    lead_rows = []
    for lead in MODEL_LEADS:
        duration = reconstruction.lead_durations.get(lead)
        is_explicit = lead in inspection.explicit_leads
        is_inferred = lead in inspection.inferred_leads
        ocr_conf = inspection.explicit_lead_confidences.get(lead)
        inf_conf = inspection.inferred_lead_confidences.get(lead)
        label_conf = ocr_conf if is_explicit else inf_conf
        lead_rows.append(
            {
                "Lead": lead,
                "Label source": (
                    "OCR-confirmed"
                    if is_explicit
                    else "Layout-inferred"
                    if is_inferred
                    else "Not identified"
                ),
                "Label confidence": f"{label_conf:.0%}" if label_conf is not None else "Not available",
                "Duration (s)": (
                    f"{duration:.2f}"
                    if duration is not None and duration > 0.0
                    else "Not confirmed"
                ),
                "Reconstruction confidence": (
                    f"{reconstruction.lead_trace_confidences[lead]:.0%}"
                    if lead in reconstruction.lead_trace_confidences
                    else "Not digitized"
                ),
                "Missing segments (s)": (
                    ", ".join(
                        f"{start:.2f}-{end:.2f}"
                        for start, end in reconstruction.lead_missing_segments[lead]
                    )
                    if reconstruction.lead_missing_segments.get(lead)
                    else "None detected"
                ),
                "Digitization note": reconstruction.lead_digitization_warnings.get(
                    lead, "None"
                ),
                "Waveform available": lead in reconstruction.lead_waveforms,
            }
        )
    st.dataframe(
        pd.DataFrame(lead_rows),
        hide_index=True,
        width="stretch",
        alt="ECG lead label source, confidence, strip duration, missing segments, and reconstruction confidence",
    )
    if inspection.rhythm_strips:
        rhythm_summary = ", ".join(
            f"{name} ({inspection.rhythm_durations[name]:.2f} s)"
            if name in inspection.rhythm_durations
            else name
            for name in inspection.rhythm_strips
        )
        st.caption(f"Detected rhythm strip(s): {rhythm_summary}")
    if reconstruction.lead_waveforms:
        st.subheader("Individually digitized leads", anchor=False)
        st.caption(
            "Each trace is shown independently with measured coverage. Partial leads are not combined or sent to models."
        )
        for lead in MODEL_LEADS:
            waveform = reconstruction.lead_waveforms.get(lead)
            if waveform is None:
                continue
            with st.expander(
                f"Lead {lead} · {reconstruction.lead_trace_confidences.get(lead, 0.0):.0%} trace coverage · "
                f"{reconstruction.lead_durations.get(lead, 0.0):.2f} s",
                expanded=False,
            ):
                region = reconstruction.lead_regions.get(lead)
                oriented_image = processing.diagnostic_images.get("corrected")
                if region is not None and oriented_image is not None:
                    st.image(
                        oriented_image.crop((region.x_start, region.y_start, region.x_end, region.y_end)),
                        caption=f"Detected lead {lead} region · {region.label_source}",
                        width="stretch",
                    )
                waveform_figure = go.Figure(
                    go.Scatter(
                        x=np.arange(len(waveform)) / 500.0,
                        y=waveform,
                        mode="lines",
                        connectgaps=False,
                        line={"color": "#315D63", "width": 1.4},
                    )
                )
                waveform_figure.update_layout(
                    height=250,
                    margin={"l": 8, "r": 8, "t": 8, "b": 8},
                    xaxis_title="Time from extracted segment start (s)",
                    yaxis_title="Voltage (mV)",
                    template="plotly_dark",
                )
                st.plotly_chart(
                    waveform_figure,
                    alt=f"Digitized waveform for lead {lead}; partial values remain missing",
                    width="stretch",
                )

    explicit_region_leads = [lead for lead in MODEL_LEADS if lead in inspection.explicit_leads]
    if explicit_region_leads:
        with st.expander("Correct an individual lead region", expanded=False):
            st.caption(
                "Adjust the crop and baseline for one OCR-confirmed label, then preview its trace. "
                "This review aid cannot complete or authorize 12-lead inference."
            )
            corrected_source = processing.diagnostic_images.get("corrected") or processing.enhanced_image
            image_width, image_height = corrected_source.size
            selected_lead = st.selectbox(
                "OCR-confirmed lead",
                explicit_region_leads,
                key=f"ecg_region_correction_lead_{digest[:12]}_{page_number}",
            )
            automatic = reconstruction.lead_regions.get(selected_lead)
            defaults = automatic or LeadRegion(
                lead=selected_lead,
                label_source="OCR",
                label_confidence=inspection.explicit_lead_confidences.get(selected_lead, 0.0),
                row_index=0,
                x_start=int(image_width * 0.04),
                x_end=int(image_width * 0.96),
                y_start=int(image_height * 0.15),
                y_end=int(image_height * 0.85),
                baseline_y=image_height / 2,
                duration_seconds=0.0,
            )
            with st.form(f"ecg_region_correction_form_{digest[:12]}_{page_number}"):
                correction_cols = st.columns(2)
                x_start = correction_cols[0].number_input("Left (px)", 0, image_width - 2, int(defaults.x_start))
                x_end = correction_cols[1].number_input("Right (px)", 1, image_width, int(defaults.x_end))
                y_start = correction_cols[0].number_input("Top (px)", 0, image_height - 2, int(defaults.y_start))
                y_end = correction_cols[1].number_input("Bottom (px)", 1, image_height, int(defaults.y_end))
                baseline = st.number_input(
                    "Baseline (px)", 0.0, float(image_height), float(defaults.baseline_y), step=1.0
                )
                correction_submitted = st.form_submit_button("Preview corrected lead region")
            if correction_submitted:
                if not inspection.calibration_confirmed or not inspection.pixels_per_mm or not inspection.paper_speed_mm_s or not inspection.gain_mm_per_mv:
                    st.warning("A corrected waveform cannot be calibrated because physical grid, paper speed, gain, and pulse evidence are not all confirmed.")
                elif x_end <= x_start or y_end <= y_start or not y_start <= baseline <= y_end:
                    st.warning("Choose a non-empty crop with the baseline inside its vertical bounds.")
                else:
                    manual_region = LeadRegion(
                        lead=selected_lead,
                        label_source="user-corrected OCR region",
                        label_confidence=inspection.explicit_lead_confidences.get(selected_lead, 0.0),
                        row_index=defaults.row_index,
                        x_start=int(x_start), x_end=int(x_end),
                        y_start=int(y_start), y_end=int(y_end),
                        baseline_y=float(baseline),
                        duration_seconds=(x_end - x_start) / (inspection.pixels_per_mm * inspection.paper_speed_mm_s),
                    )
                    corrected_bgr = np.asarray(corrected_source.convert("RGB"))[:, :, ::-1].copy()
                    corrected_trace = digitize_lead_region(
                        corrected_bgr,
                        manual_region,
                        pixels_per_mm=inspection.pixels_per_mm,
                        paper_speed_mm_s=inspection.paper_speed_mm_s,
                        gain_mm_per_mv=inspection.gain_mm_per_mv,
                        baseline_y=manual_region.baseline_y,
                    )
                    if corrected_trace.signal_mv is None:
                        st.warning(corrected_trace.warning or "No corrected waveform could be digitized.")
                    else:
                        st.metric("Corrected lead trace coverage", f"{corrected_trace.pixel_coverage:.0%}")
                        corrected_figure = go.Figure(go.Scatter(
                            x=np.arange(len(corrected_trace.signal_mv)) / 500.0,
                            y=corrected_trace.signal_mv,
                            mode="lines",
                            connectgaps=False,
                            line={"color": "#147D75", "width": 1.4},
                        ))
                        corrected_figure.update_layout(height=250, xaxis_title="Time from corrected segment start (s)", yaxis_title="Voltage (mV)", template="plotly_dark")
                        st.plotly_chart(corrected_figure, alt=f"User-corrected lead {selected_lead} preview", width="stretch")
                        st.caption("This manually corrected preview is not included in the validated combined signal or model inference.")
    for warning in reconstruction.warnings:
        st.warning(warning)
    if reconstruction.signal is None:
        st.error(
            reconstruction.reason
            or "The reconstructed signal did not meet the model input contract."
        )
    else:
        st.success(
            "All required signal properties were validated; image-based analysis is available."
        )
    inspection_data = inspection_as_dict(inspection)
    inspection_data["reconstruction_confidence"] = reconstruction.confidence
    inspection_data["digitization_method"] = reconstruction.digitization_method
    return inspection_data, reconstruction.signal is not None


def _format_file_size(byte_count: int) -> str:
    if byte_count >= 1024 * 1024:
        return f"{byte_count / (1024 * 1024):.2f} MB"
    return f"{max(1.0, byte_count / 1024.0):.1f} KB"


def _pil_to_png_bytes(image: Any) -> bytes | None:
    if image is None:
        return None
    buf = BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_image_clinical_summary(
    processing: ECGImagePageProcessing,
    printed_report: Any,
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> None:
    record_name = str(st.session_state.get("analysis_record_name", "Uploaded ECG image"))
    st.header("Clinical Review Summary", icon=":material/health_and_safety:")
    with st.container(border=True, key="image_clinical_review_summary"):
        st.subheader(record_name, anchor=False)
        st.caption(
            f"Uploaded ECG image/PDF · Analysis date: {_analysis_time_label()}"
        )
        recon = processing.reconstruction
        summary_cols = st.columns(3)
        summary_cols[0].metric(
            "Image-extraction reliability",
            _image_reliability_label(processing),
            border=True,
        )
        summary_cols[1].metric(
            "Lead reconstruction",
            f"{len(recon.lead_waveforms)} / 12 leads",
            border=True,
        )
        summary_cols[2].metric(
            "Research model pathway",
            "Available" if predictions is not None else "Unavailable",
            border=True,
        )
        st.caption(
            _image_reliability_reasons(processing)
            + " Image-extraction reliability is qualitative; no percentage is reported. "
            "It is not a measure of diagnostic confidence."
        )

    if printed_report is not None:
        metadata_fields = [
            field
            for field in printed_report.patient_metadata
            if field.status == "extracted_unconfirmed"
        ]
        if metadata_fields:
            st.markdown("**Report metadata · OCR-extracted**")
            with st.container(horizontal=True):
                for field in metadata_fields:
                    confidence = (
                        f" · OCR {field.confidence:.0%}"
                        if field.confidence is not None
                        else ""
                    )
                    st.caption(f"{field.label}: {field.value}{confidence}")
        else:
            st.caption("Patient/report metadata: unavailable from printed OCR.")

        st.subheader("Printed report measurements (OCR-extracted)", anchor=False)
        printed_fields = (
            printed_report.printed_hr,
            printed_report.printed_pr,
            printed_report.printed_qrs,
            printed_report.printed_qt_qtc,
            printed_report.printed_axes,
            printed_report.printed_paper_speed,
            printed_report.printed_gain,
        )
        with st.grid("auto", min_column_width=165, gap="small"):
            for field in printed_fields:
                with st.container(border=True):
                    st.metric(field.label, field.value)
                    confidence = (
                        f"OCR confidence {field.confidence:.0%}"
                        if field.confidence is not None
                        else "OCR confidence unavailable"
                    )
                    st.caption(
                        f"OCR-extracted · {confidence}"
                        if field.status == "extracted_unconfirmed"
                        else field.reason or "Unavailable from printed report OCR."
                    )

        interpretation = printed_report.printed_interpretation
        st.markdown("**Printed machine interpretation · OCR-extracted and unverified**")
        if interpretation.status == "extracted_unconfirmed":
            confidence = (
                f" · OCR confidence {interpretation.confidence:.0%}"
                if interpretation.confidence is not None
                else ""
            )
            st.info(
                f"{interpretation.value}{confidence}\n\n"
                "This is text read from the printed report only—not a model prediction "
                "or an independently confirmed diagnosis."
            )
        else:
            st.caption(
                "Unavailable — "
                + (
                    interpretation.reason
                    or "No interpretation text was confidently recognized."
                )
            )

    if analysis is not None:
        waveform_summary = _summary_features(analysis)
        st.subheader(
            "Waveform-derived measurements · calculated independently",
            anchor=False,
        )
        _render_metric_cards(
            waveform_summary,
            (
                ("Heart rate", "heart_rate_bpm", "bpm"),
                ("RR interval", "rr_interval_ms", "ms"),
                ("PR interval", "pr_interval_ms", "ms"),
                ("QRS duration", "qrs_duration_ms", "ms"),
                ("QT interval", "qt_interval_ms", "ms"),
                ("QTc", "qtc_bazett_ms", "ms"),
                ("Cardiac axis", "cardiac_axis_deg", "°"),
            ),
        )
        st.caption(
            "These values are calculated from the extracted signal; they are separate "
            "from measurements printed on the report. ST is unavailable in this workflow."
        )
    else:
        st.subheader("Waveform-derived analysis", anchor=False)
        st.info(
            "Unavailable — complete, validated 10-second 12-lead reconstruction was not achieved. "
            "Short image-derived signals are not sent to the trained models."
        )
        st.caption(
            "Waveform PR, QRS, QT, QTc, and ST measurements remain unavailable; "
            "no waveform measurements are inferred from incomplete image strips."
        )

    nav_cols = st.columns(2, gap="small")
    nav_cols[0].button(
        "Detailed ECG analysis",
        on_click=_navigate_to_page,
        args=("ECG Analysis",),
        width="stretch",
    )
    nav_cols[1].button(
        "Lead quality",
        on_click=_navigate_to_page,
        args=("Signal Quality",),
        width="stretch",
    )

    with st.expander("Technical Extraction Audit", expanded=False):
        if printed_report is not None:
            render_printed_ecg_report_sections(
                printed_report,
                key_prefix="dashboard_image_audit",
            )
        st.markdown("**Image inspection and reconstruction diagnostics**")
        st.json(inspection_as_dict(processing.inspection))
        if processing.reconstruction.reason:
            st.markdown("**Full reconstruction validation reason**")
            st.code(processing.reconstruction.reason)
        if processing.reconstruction.warnings:
            st.markdown("**Reconstruction warnings**")
            st.write(list(processing.reconstruction.warnings))
        if processing.diagnostic_images:
            with st.grid("auto", min_column_width=220, gap="small"):
                for name, image in processing.diagnostic_images.items():
                    st.image(
                        image,
                        caption=name.replace("_", " ").title(),
                        alt=f"ECG image extraction diagnostic: {name}",
                        width="stretch",
                    )


def _render_doctor_dashboard(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> None:
    hour = datetime.now().hour
    greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    _page_header(
        greeting,
        "Review an ECG recording, inspect signal quality, and prepare a clear summary for clinician review.",
        "🫀",
    )

    with st.container(border=True, key="upload_ecg_hero_card"):
        upload_col, guidance_col = st.columns([1.8, 1], gap="large", vertical_alignment="center")
        with upload_col:
            st.subheader("Upload ECG", anchor=False)
            st.markdown("Drop an ECG image, scanned report, or digital recording here to begin.")
            uploaded_file = st.file_uploader(
                "Drop ECG files here",
                type=["png", "jpg", "jpeg", "pdf", "npz", "csv"],
                help=(
                    "Upload an ECG image (PNG, JPG, JPEG) or PDF, or a validated "
                    "500 Hz 12-lead digital recording (NPZ, CSV)."
                ),
                key="ecg_upload",
            )
        with guidance_col:
            st.markdown("#### Accepted formats")
            st.markdown("PNG · JPG · JPEG · PDF  \nNPZ · CSV")
            st.caption("Digital signals require 12 leads, 500 Hz, 10 seconds, canonical lead order, and physical mV units.")
            st.caption("Image calibration is read from the page; missing scale information is never assumed.")

        if uploaded_file is None:
            st.caption("Your upload stays in this workspace session and is not added to a saved patient list.")
        else:
            source_name = uploaded_file.name
            suffix = Path(source_name).suffix.lower()
            file_contents = uploaded_file.getvalue()
            digest = hashlib.sha256(file_contents).hexdigest()
            is_image_or_pdf = suffix in {".png", ".jpg", ".jpeg", ".pdf"}
            csv_sampling_rate = 500.0

            st.caption(
                f"File: {source_name} · Format: {suffix.lstrip('.').upper()} · "
                f"Size: {_format_file_size(len(file_contents))}"
            )

            prepared_page: ECGImagePage | None = None
            cropped_pil = None
            manual_angle: int | None = 0
            rot_choice = "0°"
            crop_tuple = (0, 0, 0, 0)
            image_page = None
            input_valid = suffix in {".npz", ".csv"}

            if suffix == ".csv":
                st.caption("Expected signal: 5,000 samples × 12 leads.")
                csv_sampling_rate = st.number_input(
                    "CSV sampling rate (Hz)",
                    min_value=1.0,
                    value=500.0,
                    step=1.0,
                    key="uploaded_csv_sampling_rate",
                )
            elif suffix == ".npz":
                st.caption("Required fields: raw_signal, sampling rate, lead names, and physical mV units.")
            else:
                try:
                    image_document = load_ecg_image_document(file_contents, source_name)
                except ValueError as exc:
                    st.error(f"Could not read uploaded ECG document: {exc}")
                else:
                    if len(image_document.pages) > 1:
                        selected_page_number = st.selectbox(
                            "Select PDF page",
                            options=[page.page_number for page in image_document.pages],
                            format_func=lambda value: f"Page {value} of {len(image_document.pages)}",
                            key=f"ecg_pdf_page_{digest[:12]}",
                        )
                    else:
                        selected_page_number = image_document.pages[0].page_number
                    image_page = next(
                        page
                        for page in image_document.pages
                        if page.page_number == selected_page_number
                    )
                    st.caption(
                        (
                            f"Pages / resolution: {len(image_document.pages)} page(s) · "
                            f"{image_page.image.width} × {image_page.image.height} px"
                            if suffix == ".pdf"
                            else f"Resolution: {image_page.image.width} × {image_page.image.height} px"
                        )
                    )

                    rot_map = {"0°": 0, "90°": 90, "180°": 180, "270°": 270, "Auto": None}
                    rot_choice = st.segmented_control(
                        "Image orientation (clockwise rotation)",
                        options=("0°", "90°", "180°", "270°", "Auto"),
                        default="0°",
                        key=f"ecg_rot_{digest[:12]}_{image_page.page_number}",
                        help="Rotate sideways ECG photographs so lead labels appear upright, or choose Auto.",
                    )
                    if rot_choice is None:
                        rot_choice = "0°"
                    manual_angle = rot_map[rot_choice]

                    with st.expander(
                        "Optional crop margins before analysis (%)",
                        key=f"ecg_crop_exp_{digest[:12]}_{image_page.page_number}",
                    ):
                        crop_cols = st.columns(4)
                        top_pct = int(
                            crop_cols[0].number_input(
                                "Top %",
                                min_value=0,
                                max_value=40,
                                value=0,
                                step=2,
                                key=f"ecg_crop_top_{digest[:12]}_{image_page.page_number}",
                                persist_state="page",
                            )
                        )
                        bottom_pct = int(
                            crop_cols[1].number_input(
                                "Bottom %",
                                min_value=0,
                                max_value=40,
                                value=0,
                                step=2,
                                key=f"ecg_crop_bot_{digest[:12]}_{image_page.page_number}",
                                persist_state="page",
                            )
                        )
                        left_pct = int(
                            crop_cols[2].number_input(
                                "Left %",
                                min_value=0,
                                max_value=40,
                                value=0,
                                step=2,
                                key=f"ecg_crop_left_{digest[:12]}_{image_page.page_number}",
                                persist_state="page",
                            )
                        )
                        right_pct = int(
                            crop_cols[3].number_input(
                                "Right %",
                                min_value=0,
                                max_value=40,
                                value=0,
                                step=2,
                                key=f"ecg_crop_right_{digest[:12]}_{image_page.page_number}",
                                persist_state="page",
                            )
                        )

                    try:
                        cropped_pil = crop_ecg_image(
                            image_page.image,
                            left_pct=left_pct,
                            top_pct=top_pct,
                            right_pct=right_pct,
                            bottom_pct=bottom_pct,
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                        cropped_pil = image_page.image
                    crop_tuple = (left_pct, top_pct, right_pct, bottom_pct)
                    preview_pil = (
                        cropped_pil.rotate(-manual_angle, expand=True)
                        if manual_angle in (90, 180, 270)
                        else cropped_pil
                    )
                    st.image(
                        preview_pil,
                        caption=(
                            f"Uploaded ECG preview · page {image_page.page_number} · "
                            f"orientation {rot_choice}"
                        ),
                        alt="Original uploaded ECG preview",
                        width="stretch",
                    )
                    prepared_page = ECGImagePage(
                        image=cropped_pil,
                        page_number=image_page.page_number,
                        embedded_text=image_page.embedded_text,
                    )
                    input_valid = True

            if input_valid and st.button(
                "Analyze ECG",
                type="primary",
                icon=":material/monitor_heart:",
                width="stretch",
                key="run_ecg_analysis",
            ):
                source_key = (
                    f"upload:{source_name}:{digest}:page-{image_page.page_number}:rot={rot_choice}:crop={crop_tuple}"
                    if is_image_or_pdf and image_page is not None
                    else f"upload:{source_name}:{digest}:{csv_sampling_rate}"
                )
                record_id = Path(source_name).stem
                with st.status("Analyzing ECG…", expanded=True) as status:
                    progress = st.progress(10, text="Preparing uploaded ECG…")
                    try:
                        if is_image_or_pdf:
                            if prepared_page is None or cropped_pil is None:
                                raise ValueError("Could not read the selected ECG image page.")
                            progress.progress(
                                35,
                                text="Detecting grid spacing, calibration marks, lead labels, and waveforms…",
                            )
                            processing = process_ecg_image_page(
                                prepared_page,
                                manual_rotation_degrees=manual_angle,
                            )
                            printed_report = extract_printed_ecg_report(
                                prepared_page.image,
                                ocr_spans=processing.inspection.ocr_spans,
                                ocr_text=processing.inspection.ocr_text,
                                embedded_text=prepared_page.embedded_text,
                                rotation_degrees=processing.inspection.orientation_degrees,
                                run_targeted_ocr=True,
                            )
                            st.session_state["ecg_image_processing"] = processing
                            st.session_state["ecg_printed_report"] = printed_report
                            st.session_state["ecg_image_processing_key"] = source_key
                            st.session_state["ecg_package_source_sha256"] = digest
                            st.session_state["ecg_source_original_image"] = image_page.image.copy()
                            st.session_state["ecg_source_preview_image"] = preview_pil
                            st.session_state["ecg_source_preview_png"] = _pil_to_png_bytes(preview_pil)
                            st.session_state["analysis_record_name"] = source_name
                            st.session_state["analysis_record_id"] = record_id
                            st.session_state["analysis_source_key"] = source_key
                            st.session_state["analysis_completed_at"] = (
                                datetime.now().astimezone().isoformat(timespec="seconds")
                            )

                            if processing.reconstruction.signal is None:
                                st.session_state["ecg_analysis"] = None
                                st.session_state["ecg_predictions"] = None
                                st.session_state["analysis_record_metadata"] = {
                                    "source": "Uploaded ECG image/PDF",
                                    "filename": source_name,
                                    "image_reconstruction": inspection_as_dict(processing.inspection),
                                    "printed_ocr_report": printed_report_as_dict(printed_report),
                                }
                                progress.progress(
                                    100,
                                    text="Image digitization incomplete — automated model inference disabled.",
                                )
                                status.update(
                                    label="Incomplete image reconstruction — model inference disabled",
                                    state="error",
                                )
                            else:
                                progress.progress(65, text="Extracting ECG intervals and lead quality…")
                                new_analysis = analyze_ecg_signal(
                                    processing.reconstruction.signal,
                                    500.0,
                                    MODEL_LEADS,
                                    record_id=record_id,
                                )
                                progress.progress(85, text="Running reliability-guided models…")
                                new_preds = _predict_analysis(new_analysis)
                                ins_dict = inspection_as_dict(processing.inspection)
                                ins_dict["reconstruction_confidence"] = processing.reconstruction.confidence
                                ins_dict["digitization_method"] = processing.reconstruction.digitization_method
                                st.session_state["ecg_analysis"] = new_analysis
                                st.session_state["ecg_predictions"] = new_preds
                                st.session_state["analysis_record_metadata"] = {
                                    "source": "Uploaded ECG image/PDF",
                                    "filename": source_name,
                                    "image_reconstruction": ins_dict,
                                    "printed_ocr_report": printed_report_as_dict(printed_report),
                                }
                                progress.progress(100, text="Analysis complete.")
                                status.update(label="ECG analysis complete", state="complete")
                        else:
                            progress.progress(30, text="Validating digital waveform contract…")
                            signal, sampling_rate, lead_names = load_uploaded_ecg(
                                file_contents,
                                source_name,
                                sampling_rate_hz=(
                                    csv_sampling_rate if suffix == ".csv" else None
                                ),
                            )
                            progress.progress(65, text="Extracting intervals and signal reliability…")
                            new_analysis = analyze_ecg_signal(
                                signal,
                                sampling_rate,
                                lead_names,
                                record_id=record_id,
                            )
                            progress.progress(85, text="Running reliability-guided models…")
                            new_preds = _predict_analysis(new_analysis)
                            st.session_state["ecg_image_processing"] = None
                            st.session_state["ecg_printed_report"] = None
                            st.session_state["ecg_package_source_sha256"] = None
                            st.session_state["ecg_source_original_image"] = None
                            st.session_state["ecg_source_preview_image"] = None
                            st.session_state["ecg_source_preview_png"] = None
                            st.session_state["ecg_analysis"] = new_analysis
                            st.session_state["ecg_predictions"] = new_preds
                            st.session_state["analysis_record_name"] = source_name
                            st.session_state["analysis_record_id"] = record_id
                            st.session_state["analysis_source_key"] = source_key
                            st.session_state["analysis_record_metadata"] = {
                                "source": "Uploaded digital ECG",
                                "filename": source_name,
                            }
                            st.session_state["analysis_completed_at"] = (
                                datetime.now().astimezone().isoformat(timespec="seconds")
                            )
                            progress.progress(100, text="Analysis complete.")
                            status.update(label="ECG analysis complete", state="complete")
                    except ModelInitializationError as exc:
                        progress.progress(100, text="Model initialization failed.")
                        status.update(label="Model unavailable — ECG was not analyzed", state="error")
                        st.error(_analysis_error_message(exc))
                    except ModelInferenceError as exc:
                        progress.progress(100, text="Model inference failed.")
                        status.update(label="Model inference failed", state="error")
                        st.error(_analysis_error_message(exc))
                    except (
                        ImportError,
                        FileNotFoundError,
                        KeyError,
                        OSError,
                        RuntimeError,
                        ValueError,
                    ) as exc:
                        progress.progress(100, text="ECG validation or processing failed.")
                        status.update(
                            label="ECG input validation or processing failed",
                            state="error",
                        )
                        st.error(_analysis_error_message(exc))

    # Show outcome / validation alerts cleanly below the upload card
    img_proc: ECGImagePageProcessing | None = st.session_state.get("ecg_image_processing")
    active_analysis: ECGAnalysis | None = st.session_state.get("ecg_analysis")
    active_preds: dict[str, Any] | None = st.session_state.get("ecg_predictions")

    if img_proc is not None:
        if img_proc.reconstruction.signal is None:
            st.error(
                img_proc.reconstruction.reason
                or "Image digitization did not meet the validated 12-lead model input contract."
            )
        printed_report = st.session_state.get("ecg_printed_report")
        pkg_rendered = render_package_image_results(
            st.session_state.get("ecg_package_source_sha256"),
            st.session_state.get("ecg_source_original_image")
            or st.session_state.get("ecg_source_preview_image"),
            processing=img_proc,
            printed_report=printed_report,
            source_name=str(st.session_state.get("analysis_record_name", "")),
            key_prefix="dash",
            analysis_time=str(st.session_state.get("analysis_completed_at", "")),
        )
        if not pkg_rendered:
            _render_image_clinical_summary(
                img_proc,
                printed_report,
                active_analysis,
                active_preds,
            )
        short_durations = [
            f"{lead}: {dur:.2f} s"
            for lead, dur in img_proc.inspection.lead_durations.items()
            if 0 < dur < 10.0
        ]
        if short_durations and img_proc.reconstruction.signal is None:
            st.warning(
                "Detected lead strip durations are shorter than the 10-second recording "
                "required by the saved models. Short strips are never repeated or artificially extended.",
                title="Insufficient strip duration",
            )
    elif active_analysis is not None and active_preds is not None:
        summary = _summary_features(active_analysis)
        assessment = _assessment_for_analysis(active_analysis, active_preds)
        quality_label = _quality_band_label(active_analysis.reliability_score, complete=True)
        with st.container(border=True, key="dashboard_clinical_summary"):
            st.header("Clinical Review Summary", icon=":material/health_and_safety:")
            st.subheader(
                st.session_state.get("analysis_record_name", "ECG record"),
                anchor=False,
            )
            st.caption(
                "Digital ECG recording"
                + f" · Analysis date: {_analysis_time_label()}"
            )
            with st.container(horizontal=True):
                st.metric(
                    "Heart rate",
                    f"{summary['heart_rate_bpm']:.1f} bpm"
                    if summary["heart_rate_bpm"] is not None
                    else "Unavailable",
                    border=True,
                )
                st.metric(
                    "QTc (Bazett)",
                    f"{summary['qtc_bazett_ms']:.1f} ms"
                    if summary["qtc_bazett_ms"] is not None
                    else "Unavailable",
                    border=True,
                )
                st.metric(
                    "Signal and feature reliability",
                    f"{quality_label} · {active_analysis.reliability_score:.2f} / 1.00",
                    border=True,
                )
                st.metric(
                    "Research model screen",
                    "Inconclusive"
                    if assessment["category"] == "Inconclusive"
                    else "Review flag"
                    if assessment["detected_patterns"]
                    else "No flag",
                    border=True,
                )
            st.caption(_digital_reliability_explanation(active_analysis))
            st.caption(
                "The model screen is a research output, not a diagnosis or clinical risk estimate."
            )
            btn_cols = st.columns(4, gap="small")
            btn_cols[0].button("ECG Analysis", on_click=_navigate_to_page, args=("ECG Analysis",), width="stretch")
            btn_cols[1].button("Signal Quality", on_click=_navigate_to_page, args=("Signal Quality",), width="stretch")
            btn_cols[2].button("Clinical Summary", on_click=_navigate_to_page, args=("Clinical Summary",), width="stretch")
            btn_cols[3].button("Reports", on_click=_navigate_to_page, args=("Reports",), width="stretch")
        with st.container(border=True):
            st.subheader("Recent ECG records", anchor=False)
            st.write(st.session_state.get("analysis_record_name", "ECG record"))
            st.caption("No earlier records are stored in this session.")
    else:
        with st.container(border=True, key="dashboard_card"):
            st.header("Clinical Review Summary", icon=":material/health_and_safety:")
            st.info("No ECG has been analyzed in this session yet. Upload a recording above to begin.")
        with st.container(border=True):
            st.subheader("Recent ECG records", anchor=False)
            st.caption("No earlier records are available in this session.")


def _render_research_tools_page(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> None:
    """Developer / internal research tools: PTB-XL loader, local NPZ, deep features & image overlays."""
    _page_header(
        "Developer & research tools",
        "Internal PTB-XL dataset browser, local processed NPZ loader, model-feature tables, "
        "and image digitization diagnostics.",
        ":material/biotech:",
    )
    tool_tab = st.segmented_control(
        "Research tool",
        options=("PTB-XL & Local NPZ", "Detailed Features", "4-Model Scores", "Image Diagnostics"),
        default="PTB-XL & Local NPZ",
        key="dev_research_tool_tab",
        width="stretch",
    )
    if tool_tab == "PTB-XL & Local NPZ" or tool_tab is None:
        source_mode = st.segmented_control(
            "Internal dataset source",
            options=("PTB-XL record", "Local processed NPZ"),
            default="PTB-XL record",
            key="dev_internal_source_mode",
            width="stretch",
        )
        if source_mode == "Local processed NPZ":
            local_paths = _available_local_ecgs()
            if not local_paths:
                st.info("No processed NPZ records are available in `data/processed/`.")
            else:
                selected_path = st.selectbox(
                    "Available processed ECG",
                    options=local_paths,
                    format_func=lambda path: str(path.relative_to(PROJECT_ROOT)),
                    key="local_processed_record",
                )
                if st.button("Run analysis on local NPZ", type="primary", key="run_local_npz"):
                    try:
                        signal, fs, lead_names = load_uploaded_ecg(
                            selected_path.read_bytes(), selected_path.name
                        )
                        new_analysis = analyze_ecg_signal(
                            signal, fs, lead_names, record_id=selected_path.stem
                        )
                        new_preds = _predict_analysis(new_analysis)
                    except ModelInitializationError as exc:
                        st.error(_analysis_error_message(exc))
                    except ModelInferenceError as exc:
                        st.error(_analysis_error_message(exc))
                    except (OSError, RuntimeError, ValueError) as exc:
                        st.error(_analysis_error_message(exc))
                    else:
                        st.session_state["ecg_image_processing"] = None
                        st.session_state["ecg_printed_report"] = None
                        st.session_state["ecg_package_source_sha256"] = None
                        st.session_state["ecg_source_original_image"] = None
                        st.session_state["ecg_source_preview_image"] = None
                        st.session_state["ecg_source_preview_png"] = None
                        st.session_state["ecg_analysis"] = new_analysis
                        st.session_state["ecg_predictions"] = new_preds
                        st.session_state["analysis_record_name"] = selected_path.name
                        st.session_state["analysis_record_id"] = selected_path.stem
                        st.session_state["analysis_record_metadata"] = {
                            "source": "Local processed NPZ",
                            "filename": selected_path.name,
                        }
                        st.session_state["analysis_completed_at"] = (
                            datetime.now().astimezone().isoformat(timespec="seconds")
                        )
                        st.success("Local NPZ analysis complete.")
        else:
            try:
                metadata = _ptbxl_metadata(str(DEFAULT_PTBXL_DATASET_DIR))
            except (FileNotFoundError, OSError, ValueError) as exc:
                st.error(f"PTB-XL metadata is unavailable: {type(exc).__name__}: {exc}")
            else:
                search = st.text_input(
                    "Search by ECG ID, patient ID, filename or SCP code",
                    type="search",
                    max_chars=64,
                    key="ptbxl_record_search",
                )
                matches = search_ptbxl_metadata(metadata, search)
                if matches.empty:
                    st.caption("Enter a search term to find up to 50 matching records.")
                else:
                    ecg_ids = matches["ecg_id"].astype(int).tolist()
                    selected_ecg_id = st.selectbox(
                        "Matching PTB-XL records",
                        options=ecg_ids,
                        format_func=lambda ecg_id: (
                            f"ECG {ecg_id:05d} · "
                            f"{matches.loc[matches['ecg_id'].eq(ecg_id), 'filename_hr'].iloc[0]}"
                        ),
                        key="ptbxl_record_selector",
                    )
                    selected_ptbxl_row = matches.loc[matches["ecg_id"].eq(selected_ecg_id)].iloc[0]
                    loaded = st.session_state.get("ptbxl_loaded_record")
                    if loaded is not None and loaded["filename_hr"] != str(selected_ptbxl_row["filename_hr"]):
                        st.session_state.pop("ptbxl_loaded_record", None)
                        loaded = None
                    if loaded is None:
                        if st.button("Load selected waveform", key="load_selected_ptbxl_record", width="stretch"):
                            try:
                                signal, fs, lead_names, units = load_ptbxl_record(
                                    str(selected_ptbxl_row["filename_hr"]),
                                    dataset_dir=DEFAULT_PTBXL_DATASET_DIR,
                                )
                            except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                                st.error(f"Could not load ECG: {exc}")
                            else:
                                loaded = {
                                    "ecg_id": int(selected_ecg_id),
                                    "filename_hr": str(selected_ptbxl_row["filename_hr"]),
                                    "signal": signal,
                                    "sampling_rate": fs,
                                    "lead_names": lead_names,
                                    "units": units,
                                }
                                st.session_state["ptbxl_loaded_record"] = loaded
                    if loaded is not None:
                        st.success(
                            f"Loaded ECG {loaded['ecg_id']:05d} · "
                            f"{loaded['signal'].shape[0]}×{loaded['signal'].shape[1]} · {loaded['sampling_rate']:g} Hz"
                        )
                        if st.button("Run analysis on PTB-XL record", type="primary", key="run_ptbxl_analysis", width="stretch"):
                            try:
                                non_mv = [u for u in loaded["units"] if u.strip().lower() not in {"mv", "millivolt", "millivolts"}]
                                if non_mv:
                                    raise ValueError(f"WFDB reported non-mV units: {sorted(set(non_mv))}")
                                new_analysis = analyze_ecg_signal(
                                    loaded["signal"],
                                    float(loaded["sampling_rate"]),
                                    loaded["lead_names"],
                                    record_id=str(loaded["ecg_id"]),
                                )
                                new_preds = _predict_analysis(new_analysis)
                            except ModelInitializationError as exc:
                                st.error(_analysis_error_message(exc))
                            except ModelInferenceError as exc:
                                st.error(_analysis_error_message(exc))
                            except (OSError, RuntimeError, ValueError) as exc:
                                st.error(_analysis_error_message(exc))
                            else:
                                st.session_state["ecg_image_processing"] = None
                                st.session_state["ecg_printed_report"] = None
                                st.session_state["ecg_package_source_sha256"] = None
                                st.session_state["ecg_source_original_image"] = None
                                st.session_state["ecg_source_preview_image"] = None
                                st.session_state["ecg_source_preview_png"] = None
                                st.session_state["ecg_analysis"] = new_analysis
                                st.session_state["ecg_predictions"] = new_preds
                                st.session_state["analysis_record_name"] = f"PTB-XL ECG {loaded['ecg_id']:05d}"
                                st.session_state["analysis_record_id"] = str(loaded["ecg_id"])
                                st.session_state["analysis_record_metadata"] = {
                                    **selected_ptbxl_row.to_dict(),
                                    "source": "PTB-XL record",
                                }
                                st.session_state["analysis_completed_at"] = (
                                    datetime.now().astimezone().isoformat(timespec="seconds")
                                )
                                st.success("PTB-XL analysis complete.")
    elif tool_tab == "Detailed Features":
        _render_feature_analysis(analysis)
    elif tool_tab == "4-Model Scores":
        _render_model_results(analysis, predictions)
    else:
        img_proc = st.session_state.get("ecg_image_processing")
        src_img = st.session_state.get("ecg_source_preview_image")
        if img_proc is None:
            st.info("No image upload has been processed in this session.")
        else:
            _render_image_processing_results(
                img_proc,
                digest=str(st.session_state.get("ecg_image_processing_key", "img"))[:16],
                page_number=1,
                original_image=src_img or img_proc.enhanced_image,
            )


def _render_ecg_analysis_page(analysis: ECGAnalysis | None) -> None:
    _page_header(
        "ECG analysis",
        "Inspect the original ECG, reconstructed 12-lead waveforms, and measured cardiac intervals.",
        ":material/monitor_heart:",
    )
    img_proc: ECGImagePageProcessing | None = st.session_state.get("ecg_image_processing")
    src_img = st.session_state.get("ecg_source_preview_image")
    original_upload = st.session_state.get("ecg_source_original_image") or src_img
    package_sha = st.session_state.get("ecg_package_source_sha256")
    printed_report = st.session_state.get("ecg_printed_report")

    if analysis is None and img_proc is None:
        _render_empty_analysis_state()
        return

    if analysis is None and img_proc is not None:
        if matching_package_output(package_sha):
            render_package_image_results(
                package_sha,
                original_upload,
                processing=img_proc,
                printed_report=printed_report,
                source_name=str(st.session_state.get("analysis_record_name", "")),
                key_prefix="analysis",
            )
            with st.expander("10-second model pipeline validation log", expanded=False):
                st.warning(
                    img_proc.reconstruction.reason or "10-second 12-lead model validation failed.",
                    title="Model pipeline status",
                )
            return

        inspection = img_proc.inspection
        reconstruction = img_proc.reconstruction
        original_image = src_img or img_proc.enhanced_image

        preview_col, validation_col = st.columns([1.1, 1], gap="large")
        with preview_col:
            with st.container(border=True):
                st.subheader("Uploaded ECG", anchor=False)
                st.image(
                    original_image,
                    caption="Source image retained for review",
                    alt="Uploaded ECG image",
                    width="stretch",
                )
        with validation_col:
            with st.container(border=True):
                st.subheader("Image validation", anchor=False)
                st.warning(
                    reconstruction.reason or "Image digitization is incomplete.",
                    title="Digitization incomplete",
                )
                speed_text = (
                    f"{inspection.paper_speed_mm_s:g} mm/s"
                    if inspection.paper_speed_mm_s is not None
                    else "N/A"
                )
                gain_text = (
                    f"{inspection.gain_mm_per_mv:g} mm/mV"
                    if inspection.gain_mm_per_mv is not None
                    else "N/A"
                )
                validation_metrics = st.columns(4)
                validation_metrics[0].metric(
                    "OCR-confirmed leads",
                    f"{len(inspection.explicit_leads)} / 12",
                )
                validation_metrics[1].metric(
                    "Digitized leads",
                    f"{len(reconstruction.lead_waveforms)} / 12",
                )
                validation_metrics[2].metric("Paper speed", speed_text)
                validation_metrics[3].metric("Gain", gain_text)
                st.caption(
                    "Physical calibration: "
                    + ("verified" if inspection.calibration_confirmed else "not verified")
                    + f" · Calibration pulses: {inspection.calibration_pulse_count} confirmed"
                )
                st.caption(
                    "OCR leads: "
                    + (", ".join(inspection.explicit_leads) or "None")
                    + " · Digitized leads: "
                    + (", ".join(reconstruction.lead_waveforms) or "None")
                )

        st.subheader("ECG measurements", anchor=False)
        measurement_rows = [
            {"Measurement": label, "Value": "N/A", "Status": explanation}
            for label, explanation in (
                ("Heart rate (HR)", "Requires validated R–R intervals"),
                ("PR interval", "Not reliably extracted from this image"),
                ("QRS duration", "Not reliably extracted from this image"),
                ("QT interval", "Not reliably extracted from this image"),
                ("QTc", "Requires valid QT and R–R measurements"),
                ("ST-T", "No validated ST-T measurement available"),
            )
        ]
        st.dataframe(
            pd.DataFrame(measurement_rows),
            hide_index=True,
            width="stretch",
            alt="ECG measurements unavailable from incomplete image digitization",
        )
        st.info("Automated 12-lead model inference unavailable for this image.")
        if printed_report is not None:
            render_printed_ecg_report_sections(printed_report, key_prefix="analysis_nonpkg")
        return

    assert analysis is not None
    summary = _summary_features(analysis)
    availability = summary["measurement_availability"]

    st.subheader("12-lead waveform", anchor=False)
    st.caption("Choose raw or filtered signal, select leads, and adjust the visible time window.")
    _render_waveform_plot(analysis)

    if src_img is not None:
        with st.expander("View original ECG image", expanded=False):
            st.image(
                src_img,
                caption=f"Original upload · {st.session_state.get('analysis_record_name', '')}",
                alt="Original uploaded ECG image",
                width="stretch",
            )

    st.subheader("Measured intervals", anchor=False)
    measurement_specs = (
        ("Heart rate", "heart_rate_bpm", "bpm"),
        ("RR interval", "rr_interval_ms", "ms"),
        ("PR interval", "pr_interval_ms", "ms"),
        ("QRS duration", "qrs_duration_ms", "ms"),
        ("QT interval", "qt_interval_ms", "ms"),
        ("QTc · Bazett", "qtc_bazett_ms", "ms"),
        ("QTc (Fridericia)", "qtc_fridericia_ms", "ms"),
        ("Cardiac axis", "cardiac_axis_deg", "°"),
    )
    with st.grid(4, min_column_width=190, gap="small"):
        for label, key, unit in measurement_specs:
            val = summary.get(key)
            display = f"{val:.1f} {unit}" if val is not None and np.isfinite(val) else "Unavailable"
            with st.container(border=True):
                st.metric(label, display)
                st.caption(availability.get(key, "Unavailable"))

    if printed_report is not None:
        render_printed_ecg_report_sections(printed_report, key_prefix="analysis_full_ocr")

def _render_waveform_plot(analysis: ECGAnalysis) -> None:
    mode = st.segmented_control(
        "Signal view",
        ("Filtered", "Raw"),
        default="Filtered",
        key="viewer_signal_mode",
    )
    if mode is None:
        mode = "Filtered"
    ctrl_cols = st.columns([2, 1], vertical_alignment="bottom")
    visible_leads = ctrl_cols[0].multiselect(
        "Visible leads",
        options=list(analysis.lead_names),
        default=list(analysis.lead_names),
        key="viewer_visible_leads",
    )
    window_seconds = ctrl_cols[1].select_slider(
        "Window (seconds)",
        options=(2, 4, 6, 8, 10),
        value=10,
        format_func=lambda value: f"{value} s",
        key="viewer_time_window",
    )
    data = analysis.raw_signal if mode == "Raw" else analysis.filtered_signal
    time_axis = np.arange(data.shape[0], dtype=np.float64) / analysis.sampling_rate
    figure = make_subplots(
        rows=6,
        cols=2,
        shared_xaxes="columns",
        vertical_spacing=0.075,
        horizontal_spacing=0.10,
        subplot_titles=list(analysis.lead_names),
    )
    for index, lead in enumerate(analysis.lead_names):
        row, column = divmod(index, 2)
        row += 1
        column += 1
        if lead in visible_leads:
            lead_index = analysis.lead_names.index(lead)
            figure.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=data[:, lead_index],
                    mode="lines",
                    name=lead,
                    line={"color": "#b8325a", "width": 1.25},
                    hovertemplate=f"{lead}<br>%{{x:.2f}} s · %{{y:.3f}} mV<extra></extra>",
                ),
                row=row,
                col=column,
            )
        figure.update_xaxes(
            range=[0, min(float(window_seconds), time_axis[-1])],
            title_text="Time (s)" if row == 6 else None,
            dtick=0.2,
            showgrid=True,
            gridcolor="rgba(184, 50, 90, 0.16)",
            minor={"dtick": 0.04, "showgrid": True, "gridcolor": "rgba(184, 50, 90, 0.07)"},
            zeroline=False,
            tickfont={"color": "#756b73", "size": 9},
            row=row,
            col=column,
        )
        figure.update_yaxes(
            title_text="mV",
            dtick=0.5,
            showgrid=True,
            gridcolor="rgba(184, 50, 90, 0.16)",
            minor={"dtick": 0.1, "showgrid": True, "gridcolor": "rgba(184, 50, 90, 0.07)"},
            zeroline=False,
            tickfont={"color": "#756b73", "size": 9},
            row=row,
            col=column,
        )
    figure.update_layout(
        height=860,
        margin={"l": 35, "r": 25, "t": 40, "b": 35},
        showlegend=False,
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="#fffbfc",
        font={"color": "#29232a"},
    )
    st.plotly_chart(
        figure,
        width="stretch",
        theme="streamlit",
        alt=f"{mode} 12-lead ECG waveforms in physical mV",
        config={"displaylogo": False, "scrollZoom": True},
    )
    st.caption(
        f"Displaying {len(visible_leads)} of 12 standard leads · "
        f"{analysis.sampling_rate:g} Hz · physical mV."
    )


def _render_empty_analysis_state() -> None:
    st.info("Upload and analyze an ECG on the Dashboard first. No placeholder outputs are generated.")
    st.button(
        "Go to Dashboard (Upload ECG)",
        type="primary",
        icon=":material/upload_file:",
        on_click=_navigate_to_analysis,
    )


def _lead_feature_frame(analysis: ECGAnalysis) -> pd.DataFrame:
    row = analysis.model_features.iloc[0]
    return pd.DataFrame(
        [
            {
                "Lead": lead,
                "Mean amplitude (mV)": row[f"lead_{lead}_mean_amplitude_mv"],
                "Standard deviation (mV)": row[
                    f"lead_{lead}_standard_deviation_mv"
                ],
                "RMS amplitude (mV)": row[f"lead_{lead}_rms_amplitude_mv"],
                "Dominant frequency (Hz)": row[
                    f"lead_{lead}_dominant_frequency_hz"
                ],
                "Spectral entropy": row[
                    f"lead_{lead}_spectral_entropy_normalized"
                ],
                "Total spectral power (mV²)": row[
                    f"lead_{lead}_total_spectral_power_mv2"
                ],
            }
            for lead in analysis.lead_names
        ]
    )


def _render_feature_analysis(analysis: ECGAnalysis | None) -> None:
    _page_header(
        "Feature analysis",
        "Waveform-derived measurements and lead-level features from the active "
        "analysis pipeline.",
        ":material/analytics:",
    )
    if analysis is None:
        _render_empty_analysis_state()
        return

    _render_metric_cards(
        _summary_features(analysis),
        (
            ("Heart rate", "heart_rate_bpm", "bpm"),
            ("PR interval", "pr_interval_ms", "ms"),
            ("QRS duration", "qrs_duration_ms", "ms"),
            ("QT interval", "qt_interval_ms", "ms"),
            ("QTc · Bazett", "qtc_bazett_ms", "ms"),
            ("QTc (Fridericia)", "qtc_fridericia_ms", "ms"),
        ),
    )
    summary = _summary_features(analysis)
    st.caption(
        f"{summary['valid_rr_count']} validated RR intervals · "
        f"{summary['detected_r_peaks']} detected R peaks. "
        "Intervals are unavailable unless the delineation pipeline validates them."
    )

    features = _lead_feature_frame(analysis)
    feature_columns = {
        "Mean amplitude": ("Mean amplitude (mV)", "mV"),
        "Standard deviation": ("Standard deviation (mV)", "mV"),
        "RMS amplitude": ("RMS amplitude (mV)", "mV"),
        "Dominant frequency": ("Dominant frequency (Hz)", "Hz"),
        "Spectral entropy": ("Spectral entropy", "normalized"),
        "Total spectral power": ("Total spectral power (mV²)", "mV²"),
    }
    selected_feature = st.selectbox(
        "Lead-wise feature",
        options=list(feature_columns),
        key="lead_feature_selection",
    )
    value_column, unit = feature_columns[selected_feature]
    chart = go.Figure(
        go.Bar(
            x=features["Lead"],
            y=pd.to_numeric(features[value_column], errors="coerce"),
            marker_color="#315D63",
            hovertemplate=f"%{{x}}<br>%{{y:.4g}} {unit}<extra></extra>",
        )
    )
    chart.update_layout(
        height=330,
        margin={"l": 20, "r": 20, "t": 15, "b": 35},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"color": "#29232A"},
        xaxis_title="Lead",
        yaxis_title=unit,
        showlegend=False,
    )
    st.plotly_chart(
        chart,
        width="stretch",
        theme="streamlit",
        alt=f"{selected_feature} by ECG lead, measured in {unit}",
    )
    st.dataframe(
        features,
        hide_index=True,
        width="stretch",
        alt="Measured amplitude and spectral features for each ECG lead",
    )
    st.subheader("Beat interval measurements", anchor=False)
    st.dataframe(
        analysis.intervals,
        hide_index=True,
        width="stretch",
        alt="Validated beat-level cardiac interval measurements",
    )
    st.download_button(
        "Download interval measurements",
        data=analysis.intervals.to_csv(index=False).encode("utf-8"),
        file_name="ecg_intervals.csv",
        mime="text/csv",
        icon=":material/download:",
        key="download_interval_measurements",
    )
    st.subheader("Exploratory time-domain HRV", anchor=False)
    st.dataframe(
        pd.DataFrame([analysis.hrv_features]),
        hide_index=True,
        width="stretch",
        alt="Time-domain heart-rate-variability features",
    )


def _render_signal_quality(analysis: ECGAnalysis | None, *, dev_mode: bool = False) -> None:
    _page_header(
        "Signal quality",
        "Recording reliability, noisy leads, and reconstruction completeness across all 12 leads.",
        ":material/verified_user:",
    )
    img_proc: ECGImagePageProcessing | None = st.session_state.get("ecg_image_processing")

    if analysis is None and img_proc is None:
        _render_empty_analysis_state()
        return

    if img_proc is not None:
        recon = img_proc.reconstruction
        st.info(
            "Image-extraction status is qualitative and describes reconstruction limitations only. "
            "No numerical image-confidence percentage is calculated.",
            title="Image extraction reliability",
        )
        image_validated = recon.signal is not None
        summary_cols = st.columns(4)
        summary_cols[0].metric(
            "Image-extraction status",
            _image_reliability_label(img_proc),
            border=True,
        )
        summary_cols[1].metric("Numerical image confidence", "Not reported", border=True)
        summary_cols[2].metric(
            "Reconstruction completeness",
            f"{len(recon.lead_waveforms)} / 12 leads digitized",
            border=True,
        )
        summary_cols[3].metric(
            "Existing model input gate",
            "Passed" if image_validated else "Incomplete",
            border=True,
        )

        st.caption(
            _image_reliability_reasons(img_proc)
            + " Digital record reliability is not reused as an image-extraction score."
        )
        if image_validated:
            st.caption(
                "The reconstructed signal passed the existing digital input gate; "
                "this does not verify the source image's physical calibration."
            )
        else:
            st.warning(
                "A complete 10-second 12-lead recording was not validated. "
                "Automated model analysis remains disabled.",
                title="Image reconstruction incomplete",
            )
        missing_leads = [lead for lead in MODEL_LEADS if lead not in recon.lead_waveforms]
        incomplete_leads = [
            f"{lead} ({recon.lead_durations.get(lead, 0.0):.2f} s)"
            for lead in MODEL_LEADS
            if lead in recon.lead_waveforms
            and (
                recon.lead_durations.get(lead, 0.0) < 10.0
                or recon.lead_missing_segments.get(lead)
            )
        ]
        st.markdown(f"**Missing / unextracted leads:** {', '.join(missing_leads) if missing_leads else 'None'}")
        st.markdown(f"**Short or gap-affected leads:** {', '.join(incomplete_leads) if incomplete_leads else 'None'}")

        lead_rows = []
        for lead in MODEL_LEADS:
            dur = recon.lead_durations.get(lead)
            has_wf = lead in recon.lead_waveforms
            gaps = recon.lead_missing_segments.get(lead)
            lead_rows.append(
                {
                    "Lead": lead,
                    "Status": (
                        "Incomplete (gaps/short)"
                        if has_wf and (gaps or (dur is not None and dur < 10.0))
                        else "Digitized"
                        if has_wf
                        else "Missing"
                    ),
                    "Duration (s)": f"{dur:.2f}" if dur is not None and dur > 0.0 else "Not available",
                    "Missing segments (s)": (
                        ", ".join(f"{a:.2f}-{b:.2f}" for a, b in gaps) if gaps else "None"
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(lead_rows),
            hide_index=True,
            width="stretch",
            alt="Per-lead digitization completeness and missing intervals",
        )
        with st.expander("Technical image validation details", expanded=False):
            if recon.reason:
                st.code(recon.reason)
            if recon.warnings:
                st.write(list(recon.warnings))
            st.json(inspection_as_dict(img_proc.inspection))
        return

    assert analysis is not None
    score = analysis.reliability_score
    quality_label = _quality_band_label(score, complete=True)
    lead_scores = analysis.lead_reliability.copy()
    score_col = "normalized_lead_reliability_score"
    noisy_leads = (
        lead_scores.loc[
            pd.to_numeric(lead_scores[score_col], errors="coerce") < RELIABILITY_CAUTION_BOUNDARY,
            "lead",
        ]
        .astype(str)
        .tolist()
        if {"lead", score_col}.issubset(lead_scores.columns)
        else []
    )
    missing_or_incomplete = [
        lead
        for idx, lead in enumerate(analysis.lead_names)
        if not np.isfinite(analysis.raw_signal[:, idx]).all()
    ]
    suitable = bool(score >= RELIABILITY_CAUTION_BOUNDARY and not noisy_leads and not missing_or_incomplete)

    st.info(
        "Signal quality reflects technical recording readability (noise, baseline drift, and lead completeness). "
        "High / Moderate / Low reliability reflects signal and feature quality, not diagnostic confidence "
        "or cardiac disease risk.",
        title="Signal reliability vs. clinical risk",
    )

    top_cols = st.columns(4)
    top_cols[0].metric("Overall signal quality", quality_label, border=True)
    top_cols[1].metric("Overall reliability score", f"{score:.2f} / 1.00", border=True)
    top_cols[2].metric(
        "Reconstruction completeness",
        f"{len(analysis.lead_names)} / 12 leads · {analysis.raw_signal.shape[0] / analysis.sampling_rate:.1f} s",
        border=True,
    )
    top_cols[3].metric(
        "Automated analysis suitability",
        "Yes" if suitable else "No — Caution",
        border=True,
    )

    if noisy_leads:
        st.warning(
            "Noisy or low-quality leads detected (score < 0.50): " + ", ".join(noisy_leads),
            title="Noisy leads",
        )
    else:
        st.success("All 12 leads meet the ≥ 0.50 recording quality threshold.")

    if missing_or_incomplete:
        st.warning("Incomplete leads: " + ", ".join(missing_or_incomplete))
    else:
        st.caption("Missing or incomplete leads: None (complete 10-second 12-lead recording).")

    lead_scores["Quality"] = pd.to_numeric(lead_scores[score_col], errors="coerce").map(
        lambda val: _quality_band_label(val, complete=True)
    )
    bar_colors = [
        "#3b6970" if q == "High" else "#bd842c" if q == "Moderate" else "#a94b4b"
        for q in lead_scores["Quality"]
    ]
    lead_chart = go.Figure(
        go.Bar(
            x=lead_scores["lead"],
            y=lead_scores[score_col],
            marker_color=bar_colors,
            hovertemplate="%{x}<br>Reliability %{y:.2f}<extra></extra>",
        )
    )
    lead_chart.update_layout(
        height=320,
        margin={"l": 25, "r": 20, "t": 10, "b": 35},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"color": "#29232A"},
        xaxis_title="Lead",
        yaxis_title="Reliability (0–1)",
        yaxis={"range": [0, 1]},
        showlegend=False,
    )
    st.plotly_chart(
        lead_chart,
        width="stretch",
        theme="streamlit",
        alt="Per-lead ECG signal reliability scores",
    )

    doctor_lead_frame = pd.DataFrame(
        {
            "Lead": lead_scores["lead"],
            "Quality": lead_scores["Quality"],
            "Reliability score": pd.to_numeric(lead_scores[score_col], errors="coerce").round(3),
            "Status": [
                "Noisy / low quality" if l in noisy_leads else "Adequate"
                for l in lead_scores["lead"].astype(str)
            ],
        }
    )
    st.dataframe(
        doctor_lead_frame,
        hide_index=True,
        width="stretch",
        alt="Individual lead signal quality and reliability table",
    )

    if dev_mode:
        with st.expander("Developer detail · signal quality indices & feature reliability"):
            st.dataframe(analysis.quality_report, hide_index=True, width="stretch", alt="Raw SQIs")
            st.dataframe(analysis.feature_reliability, hide_index=True, width="stretch", alt="Per-feature reliability")


def _assessment_for_analysis(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> dict[str, Any]:
    if analysis is None:
        return build_risk_assessment(predictions, None, None, None)

    lead_scores: dict[str, Any] = {}
    if {
        "lead",
        "normalized_lead_reliability_score",
    }.issubset(analysis.lead_reliability.columns):
        lead_scores = dict(
            zip(
                analysis.lead_reliability["lead"].astype(str),
                analysis.lead_reliability[
                    "normalized_lead_reliability_score"
                ].to_numpy(),
            )
        )
    return build_risk_assessment(
        predictions,
        analysis.reliability_score,
        lead_scores,
        analysis.lead_names,
    )


def _render_model_results(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> None:
    _page_header(
        "Model results",
        "Review actual saved-model probabilities and threshold decisions for the "
        "currently analyzed ECG.",
        ":material/neurology:",
    )
    if analysis is None or predictions is None:
        _render_empty_analysis_state()
        return

    assessment = _assessment_for_analysis(analysis, predictions)
    st.metric("Research workflow category", assessment["category"], border=True)
    st.caption(assessment["decision_reason"])
    st.caption(assessment["rules_note"])
    img_proc: ECGImagePageProcessing | None = st.session_state.get("ecg_image_processing")
    if img_proc is None:
        st.caption(
            f"Digital signal reliability supplied to the reliability-guided models: "
            f"{analysis.reliability_score:.3f}. This is not diagnostic confidence."
        )
    else:
        st.caption(
            "The extracted signal passed the existing digital input gate before model inference. "
            "No numerical image-extraction confidence is reported here."
        )

    ordered_models = [name for name in MODEL_ORDER if name in predictions]
    ordered_models.extend(
        name
        for name in predictions
        if name not in ordered_models
    )
    for start in range(0, len(ordered_models), 2):
        columns = st.columns(2, gap="medium")
        for column, model_name in zip(columns, ordered_models[start : start + 2]):
            output = predictions[model_name]
            with column:
                with st.container(border=True, key=f"output_card_{model_name}"):
                    st.subheader(
                        MODEL_LABELS.get(model_name, model_name.replace("_", " ").title()),
                        anchor=False,
                    )
                    st.badge(
                        "Uncalibrated model output",
                        icon=":material/info:",
                        color="blue",
                    )
                    prediction_frame = pd.DataFrame(
                        [
                            {
                                "Class": class_name,
                                "Probability": output["probabilities"][0][class_name],
                                "Saved threshold": output["thresholds"][class_name],
                                "Threshold positive": output["predictions"][0][class_name],
                            }
                            for class_name in output["class_names"]
                        ]
                    )
                    st.dataframe(
                        prediction_frame,
                        hide_index=True,
                        width="stretch",
                        alt=f"Actual {MODEL_LABELS.get(model_name, model_name)} class probabilities and thresholds",
                        column_config={
                            "Probability": st.column_config.ProgressColumn(
                                "Probability",
                                min_value=0.0,
                                max_value=1.0,
                                format="%.3f",
                            ),
                            "Saved threshold": st.column_config.NumberColumn(
                                format="%.3f"
                            ),
                        },
                    )
                    if model_name == "cnn":
                        st.caption(
                            "Receives the raw physical ECG; saved preprocessing "
                            "filters and normalizes per lead as trained."
                        )
                    elif "reliability_guided" in model_name:
                        st.caption(
                            "Uses the extracted feature row and measured record "
                            "reliability score."
                        )
                    else:
                        st.caption("Uses the extracted feature row in saved feature order.")

    missing_outputs = [
        MODEL_LABELS[name] for name in MODEL_ORDER if name not in predictions
    ]
    if missing_outputs:
        st.warning("No output was returned for: " + ", ".join(missing_outputs))
    st.caption(
        "Probability values are not calibrated and model classes are research "
        "outputs, not diagnoses."
    )


def _render_clinical_summary(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> None:
    _page_header(
        "Clinical summary",
        "Concise summary of reliability-guided research model outputs and review guidance.",
        ":material/health_and_safety:",
    )
    img_proc: ECGImagePageProcessing | None = st.session_state.get("ecg_image_processing")
    if analysis is None or predictions is None:
        if img_proc is not None and img_proc.reconstruction.signal is None:
            st.metric(
                "Image-extraction status",
                _image_reliability_label(img_proc),
                border=True,
            )
            st.caption(
                _image_reliability_reasons(img_proc)
                + " No numerical image-extraction confidence is reported."
            )
            st.warning(
                "Inconclusive — insufficient signal quality.",
                title="Inconclusive — insufficient signal quality",
            )
            st.markdown(
                img_proc.reconstruction.reason
                or "Automated model screening could not run because complete 10-second 12-lead reconstruction failed."
            )
            st.button(
                "Inspect signal quality & missing leads",
                on_click=_navigate_to_page,
                args=("Signal Quality",),
            )
        else:
            _render_empty_analysis_state()
        return

    assessment = _assessment_for_analysis(analysis, predictions)
    quality_label = _quality_band_label(analysis.reliability_score, complete=True)
    image_path = img_proc is not None
    has_patterns = bool(assessment["detected_patterns"])
    has_disagreement = bool(assessment["conflicting_classes"])

    if assessment["category"] == "Inconclusive":
        status_text = "Inconclusive — insufficient signal quality."
        st.warning(status_text, title="Inconclusive — insufficient signal quality")
    elif has_patterns:
        status_text = "Abnormality-related research flag detected."
        st.warning(status_text, title="Abnormality-related research flag detected")
    elif has_disagreement:
        status_text = "Inconclusive — model disagreement observed."
        st.warning(status_text, title="Model disagreement observed")
    else:
        status_text = "No abnormality-related research flag detected."
        st.success(status_text, title="No abnormality-related research flag detected")

    with st.container(border=True, key="risk_assessment_summary"):
        cols = st.columns(4)
        cols[0].metric(
            "Summary status",
            "Inconclusive"
            if assessment["category"] == "Inconclusive"
            else "Flagged"
            if has_patterns
            else "No flag",
            border=True,
        )
        cols[1].metric(
            "Image-extraction status" if image_path else "Signal and feature reliability",
            _image_reliability_label(img_proc)
            if img_proc is not None
            else f"{quality_label} · {analysis.reliability_score:.2f} / 1.00",
            border=True,
        )
        cols[2].metric(
            "Model agreement",
            "Agreement" if not has_disagreement else "Disagreement",
            border=True,
        )
        cols[3].metric(
            "Clinician review",
            "Recommended" if assessment["medical_review_recommended"] else "Routine",
            border=True,
        )
        st.markdown(assessment["decision_reason"])
        st.markdown(f"**Follow-up guidance:** {assessment['follow_up_guidance']}")
        if image_path:
            st.caption(
                _image_reliability_reasons(img_proc)
                + " Image-extraction status is qualitative and is not diagnostic confidence."
            )
        else:
            st.caption(_digital_reliability_explanation(analysis))

    _render_metric_cards(
        _summary_features(analysis),
        (
            ("Heart rate", "heart_rate_bpm", "bpm"),
            ("RR interval", "rr_interval_ms", "ms"),
            ("PR interval", "pr_interval_ms", "ms"),
            ("QRS duration", "qrs_duration_ms", "ms"),
            ("QT interval", "qt_interval_ms", "ms"),
            ("QTc", "qtc_bazett_ms", "ms"),
            ("Cardiac axis", "cardiac_axis_deg", "°"),
        ),
    )

    st.subheader("Saved-model findings", anchor=False)
    if assessment["detected_patterns"]:
        for pattern in assessment["detected_patterns"]:
            with st.container(border=True, key=f"risk_pattern_{pattern['class_code']}"):
                st.subheader(pattern["title"], anchor=False)
                st.caption(
                    f"Flagged by {pattern['supporting_model_count']} of "
                    f"{pattern['valid_model_count']} available saved models"
                )
                st.write(pattern["may_indicate"])
                st.caption(f"Next step: {pattern['next_step']}")
    else:
        st.info("No PTB-XL abnormality superclass crossed saved thresholds in the active model outputs.")

    st.subheader("Model agreement", anchor=False)
    model_rows = []
    for model_name in MODEL_ORDER:
        out = predictions.get(model_name)
        if not out:
            model_rows.append({"Model": MODEL_LABELS[model_name], "Status": "Unavailable", "Flagged categories": "None", "Highest score": None})
            continue
        probs = out["probabilities"][0]
        decs = out["predictions"][0]
        flagged = [cls for cls in ("MI", "STTC", "HYP", "CD") if decs.get(cls) is True]
        top_cls = max(probs, key=lambda c: probs[c])
        model_rows.append(
            {
                "Model": MODEL_LABELS[model_name],
                "Status": "Available",
                "Categories above saved thresholds": ", ".join(flagged) if flagged else "None",
                "Highest class (uncalibrated)": f"{top_cls} ({probs[top_cls]:.3f})",
            }
        )
    st.dataframe(
        pd.DataFrame(model_rows),
        hide_index=True,
        width="stretch",
        alt="Agreement and top uncalibrated scores across the four saved models",
    )

    st.caption(
        "For research use only. This system has not been clinically validated. Model outputs are "
        "uncalibrated research flags, not diagnoses, clinical risk estimates, or treatment advice."
    )


def _render_model_evaluation() -> list[dict[str, Any]]:
    _page_header(
        "Model evaluation",
        "Compare values directly from the saved held-out evaluation reports. "
        "No metrics are recalculated here.",
        ":material/query_stats:",
    )
    try:
        rows, missing_reports = _saved_evaluation_reports(str(REPORTS_DIR))
    except ValueError as exc:
        st.error(str(exc))
        return []
    if not rows:
        st.warning("No saved evaluation reports are available.")
        return []

    report_frame = pd.DataFrame(rows)
    st.dataframe(
        report_frame,
        hide_index=True,
        width="stretch",
        alt="Saved held-out evaluation metrics and test sample counts by model",
        column_config={
            "Test samples": st.column_config.NumberColumn(format="%d"),
            "Macro F1": st.column_config.NumberColumn(format="%.3f"),
            "Macro AUROC": st.column_config.NumberColumn(format="%.3f"),
            "Sensitivity": st.column_config.NumberColumn(format="%.3f"),
            "Specificity": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption(
        "Test sample counts differ across saved reports. Metrics were computed on "
        "the report-specific held-out samples and should not be interpreted as "
        "paired comparisons."
    )
    selected_metric = st.selectbox(
        "Metric to visualize",
        options=("Macro F1", "Macro AUROC", "Sensitivity", "Specificity"),
        key="evaluation_metric_selection",
    )
    chart_data = report_frame.loc[
        report_frame[selected_metric].notna(), ["Model", selected_metric]
    ]
    if not chart_data.empty:
        chart = go.Figure(
            go.Bar(
                x=chart_data["Model"],
                y=chart_data[selected_metric],
                marker_color="#315D63",
                hovertemplate="%{x}<br>%{y:.4f}<extra></extra>",
            )
        )
        chart.update_layout(
            height=390,
            margin={"l": 20, "r": 20, "t": 15, "b": 80},
            paper_bgcolor="rgba(0, 0, 0, 0)",
            plot_bgcolor="rgba(0, 0, 0, 0)",
            font={"color": "#29232A"},
            yaxis={"range": [0, 1], "title": selected_metric},
            xaxis={"title": "Saved model report"},
            showlegend=False,
        )
        st.plotly_chart(
            chart,
            width="stretch",
            theme="streamlit",
            alt=f"{selected_metric} values copied from saved model evaluation reports",
        )
    if missing_reports:
        st.warning("Evaluation report files not found: " + ", ".join(missing_reports))
    return rows


def _frame_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def _build_research_report_payload(
    analysis: ECGAnalysis,
    predictions: dict[str, Any],
    record_name: str,
    record_metadata: Any,
    evaluation_rows: list[dict[str, Any]],
    missing_reports: list[str],
    record_id: str | None = None,
) -> dict[str, Any]:
    resolved_record_id = record_id or Path(record_name).stem
    metadata = record_metadata if isinstance(record_metadata, dict) else {}
    return {
        "report_type": "12-lead ECG research analysis",
        "research_only": True,
        "record_id": resolved_record_id,
        "record": {
            "id": resolved_record_id,
            "name": record_name,
            "metadata": metadata,
            "input_source": metadata.get(
                "source",
                "PTB-XL record" if metadata.get("filename_hr") else None,
            ),
            "sampling_rate_hz": analysis.sampling_rate,
            "sample_count": int(analysis.raw_signal.shape[0]),
            "duration_seconds": analysis.raw_signal.shape[0] / analysis.sampling_rate,
            "lead_names": list(analysis.lead_names),
            "units": "mV",
        },
        "summary_features": _summary_features(analysis),
        "record_reliability": _frame_records(analysis.record_reliability),
        "interval_measurements": _frame_records(analysis.intervals),
        "model_features": _frame_records(analysis.model_features),
        "quality_by_lead": _frame_records(analysis.quality_report),
        "lead_reliability": _frame_records(analysis.lead_reliability),
        "feature_reliability": _frame_records(analysis.feature_reliability),
        "saved_model_outputs": predictions,
        "risk_assessment": _assessment_for_analysis(analysis, predictions),
        "image_reconstruction": metadata.get("image_reconstruction"),
        "saved_evaluation_metrics": evaluation_rows,
        "unavailable_evaluation_reports": missing_reports,
        "interpretation_note": (
            "Model probabilities are uncalibrated research outputs. Reliability "
            "scores are heuristic engineering estimates, not clinical measures. "
            "Risk categories and follow-up guidance are non-validated research "
            "workflow flags, not clinical triage or diagnoses."
        ),
    }


def _build_research_report(
    analysis: ECGAnalysis,
    predictions: dict[str, Any],
) -> bytes:
    evaluation_rows, missing_reports = _saved_evaluation_reports(str(REPORTS_DIR))
    report = _build_research_report_payload(
        analysis,
        predictions,
        str(st.session_state.get("analysis_record_name", "Unknown")),
        st.session_state.get("analysis_record_metadata", {}),
        evaluation_rows,
        missing_reports,
        str(st.session_state.get("analysis_record_id", Path(
            str(st.session_state.get("analysis_record_name", "ecg_analysis"))
        ).stem)),
    )
    return serialize_research_report(report)


def _render_reports(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
    *,
    dev_mode: bool = False,
) -> None:
    _page_header(
        "Reports",
        "Download structured PDF, PNG summary, and JSON reports for the analyzed ECG.",
        ":material/description:",
    )
    if analysis is None or predictions is None:
        _render_empty_analysis_state()
        return

    raw_record_id = str(
        st.session_state.get(
            "analysis_record_id",
            Path(str(st.session_state.get("analysis_record_name", "ecg_analysis"))).stem,
        )
    )
    report_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_record_id).strip("._-")
    report_name = report_name or "ecg_record"
    report_bytes = _build_research_report(analysis, predictions)
    report_payload = json.loads(report_bytes.decode("utf-8"))
    source_image_png = st.session_state.get("ecg_source_preview_png")
    pdf_bytes = build_pdf_report(
        report_payload,
        waveform_png=build_waveform_png(
            analysis.raw_signal,
            analysis.lead_names,
            analysis.sampling_rate,
        ),
        source_image_png=source_image_png,
    )
    png_bytes = build_png_summary(report_payload)
    actions_col, history_col = st.columns([1.8, 1], gap="large")
    with actions_col:
        with st.container(border=True):
            st.subheader("Available report files", anchor=False)
            st.caption(f"Current ECG · {st.session_state.get('analysis_record_name', 'Unknown')}")
            download_columns = st.columns(3, gap="small")
            download_columns[0].download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name=f"{report_name}_ecg_report.pdf",
                mime="application/pdf",
                type="primary",
                icon=":material/picture_as_pdf:",
                key="download_research_report_pdf",
                width="stretch",
            )
            download_columns[1].download_button(
                "Download PNG summary",
                data=png_bytes,
                file_name=f"{report_name}_ecg_summary.png",
                mime="image/png",
                icon=":material/image:",
                key="download_research_report_png",
                width="stretch",
            )
            download_columns[2].download_button(
                "Download JSON data",
                data=report_bytes,
                file_name=f"{report_name}_ecg_data.json",
                mime="application/json",
                icon=":material/data_object:",
                key="download_research_report",
                width="stretch",
            )
            st.caption(
                "Reports include available measurements, reliability, waveform evidence, "
                "model findings, and limitations. Missing values remain marked unavailable."
            )
    with history_col:
        with st.container(border=True):
            st.subheader("Report history", anchor=False)
            st.markdown(f"**Current session**\n\n{st.session_state.get('analysis_record_name', 'ECG record')}")
            st.caption("Earlier report history is not stored by this workspace.")

    if dev_mode:
        with st.expander("Developer exports · CSV tables & saved evaluation reports"):
            exports = (
                ("Interval measurements", analysis.intervals, "intervals"),
                ("Lead quality", analysis.quality_report, "lead_quality"),
                ("Lead reliability", analysis.lead_reliability, "lead_reliability"),
                ("Feature reliability", analysis.feature_reliability, "feature_reliability"),
                ("Model feature row", analysis.model_features, "model_features"),
            )
            columns = st.columns(2, gap="small")
            for index, (label, frame, filename) in enumerate(exports):
                columns[index % 2].download_button(
                    f"Download {label.lower()}",
                    data=frame.to_csv(index=False).encode("utf-8"),
                    file_name=f"{report_name}_{filename}.csv",
                    mime="text/csv",
                    key=f"download_{filename}",
                    width="stretch",
                )
            evaluation_rows, missing_reports = _saved_evaluation_reports(str(REPORTS_DIR))
            if evaluation_rows:
                st.dataframe(
                    pd.DataFrame(evaluation_rows),
                    hide_index=True,
                    width="stretch",
                    alt="Saved held-out evaluation report metrics",
                )
            if missing_reports:
                st.warning("Evaluation report files not found: " + ", ".join(missing_reports))


def render_dashboard() -> None:
    """Render the doctor-facing ECG workspace and optional developer tools."""
    _apply_dashboard_styles()
    page, dev_mode = _render_sidebar()
    analysis: ECGAnalysis | None = st.session_state.get("ecg_analysis")
    predictions: dict[str, Any] | None = st.session_state.get("ecg_predictions")

    if page == "Dashboard":
        _render_doctor_dashboard(analysis, predictions)
    elif page == "ECG Analysis":
        _render_ecg_analysis_page(analysis)
    elif page == "Signal Quality":
        _render_signal_quality(analysis, dev_mode=dev_mode)
    elif page == "Clinical Summary":
        _render_clinical_summary(analysis, predictions)
    elif page == "Reports":
        _render_reports(analysis, predictions, dev_mode=dev_mode)
    elif page == "Lead II image analysis":
        render_single_lead_image_page()
    elif page == "Research Tools" and dev_mode:
        _render_research_tools_page(analysis, predictions)
    elif page == "Model Evaluation" and dev_mode:
        _render_model_evaluation()
    else:
        _render_doctor_dashboard(analysis, predictions)

    with st.container(border=True, key="clinical_disclaimer"):
        st.markdown("**Clinical use note**")
        st.markdown(
            "For research use only. This system has not been clinically validated. "
            "Measurements and model outputs are not diagnoses, clinical risk estimates, or treatment advice."
        )
        st.caption(EMERGENCY_WARNING)
