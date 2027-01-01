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
from src import interval_extraction, waveform_delineation
from ui.risk_assessment import (
    build_risk_assessment,
    RELIABILITY_CAUTION_BOUNDARY,
)
from ui.clinical_knowledge import (
    ClinicalKnowledgeSummary,
    FRIENDLY_MODEL_NAMES,
    build_clinical_knowledge_summary,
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
from ui.report_exports import (
    build_csv_report,
    build_pdf_report,
    build_png_summary,
    build_waveform_png,
)
from ui.ecg_printed_report import (
    PrintedECGReport,
    PrintedOCRField,
    extract_printed_ecg_report,
    printed_report_as_dict,
)
from ui.hybrid_measurements import (
    build_hybrid_measurements,
    hybrid_measurement_rows,
    hybrid_measurements_have_values,
    printed_values_from_report,
    waveform_entry,
)
from ui.package_image_results import (
    matching_package_output,
    render_package_image_results,
    render_printed_ecg_report_sections,
)
from ui.lead_wise_image_analysis import (
    LEAD_WISE_DISCLAIMER,
    NATIVE_DIGITAL_PROVENANCE,
    analyze_lead_wise_image_processing,
    lead_wise_analysis_as_dict,
    lead_wise_beat_frame,
    lead_wise_table_frame,
    m4_delineation_beat_frame,
    m4_delineation_table_frame,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_PATH = PROJECT_ROOT / "deployment" / "model_config.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_ORDER = (
    "cnn",
    "random_forest",
    "xgboost",
    "reliability_guided_xgboost_full",
)
EVALUATION_REPORTS = (
    ("Random Forest baseline", "random_forest_baseline_report.json"),
    ("Baseline XGBoost", "xgboost_report.json"),
    ("Reliability-guided XGBoost", "reliability_guided_report.json"),
    ("Reliability-guided XGBoost · full", "reliability_guided_full_report.json"),
    ("1D convolutional neural network", "cnn_training_report.json"),
)
DOCTOR_NAVIGATION = (
    "Dashboard",
    "Clinical Summary",
    "ECG Analysis",
    "Signal Quality",
    "Reports",
)
NAVIGATION = DOCTOR_NAVIGATION
MODEL_STATUS_KEYS = {
    "cnn": ("1D CNN", "cnn"),
    "random_forest": ("Random Forest", "random_forest"),
    "xgboost": ("Baseline XGBoost", "xgboost"),
    "reliability_guided_xgboost_full": (
        "Full Reliability-Guided XGBoost",
        "reliability_xgboost_full",
    ),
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
    """Apply the soft rose visual system used throughout the ECG workspace."""
    st.html(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: var(--background-color);
        }
        [data-testid="stHeader"] { background: rgba(255, 251, 252, 0.96); border-bottom: 1px solid #f0dbe2; }
        [data-testid="stSidebar"] { border-right: 1px solid #f0dbe2; background: #fff5f7; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius: 8px; padding: 0.38rem 0.5rem; margin: 0.12rem 0; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label::before { display: inline-block; width: 1.55rem; color: #b8325a; font-size: 1rem; font-weight: 650; text-align: center; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(1)::before { content: "⌂"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(2)::before { content: "✓"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(3)::before { content: "∿"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(4)::before { content: "✓"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(5)::before { content: "▤"; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: #fce8ef; color: #9b294a; font-weight: 650; }
        [data-testid="stMainBlockContainer"] { max-width: 1480px; padding-top: 2rem; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-color: #f0dbe2 !important; background: #fffbfc; box-shadow: 0 3px 12px rgba(95, 31, 55, 0.035); }
        [class*="st-key-app_hero"] { border: 1px solid #f0dbe2; border-radius: 14px; box-shadow: 0 5px 16px rgba(95, 31, 55, 0.04); background: #fffbfc; }
        [class*="st-key-upload_ecg_hero_card"] { border: 1.5px solid #e6b7c6; border-radius: 14px; box-shadow: 0 6px 18px rgba(95, 31, 55, 0.05); background: #fffbfc; }
        [class*="st-key-upload_ecg_hero_card"] [data-testid="stFileUploaderDropzone"] { border: 2px dashed #dba3b5; border-radius: 10px; padding: 1.15rem 1.1rem; background: #fff5f7; }
        [class*="st-key-analysis_card"], [class*="st-key-dashboard_card"], [class*="st-key-output_card"] { border-radius: 12px; }
        div.stButton > button[kind="primary"] { box-shadow: 0 3px 9px rgba(184, 50, 90, 0.14); font-weight: 650; }
        [data-testid="stMetric"] { background: #fffbfc; border: 1px solid #f0dbe2; border-radius: 10px; padding: 0.75rem; }
        [data-testid="stMetricLabel"] { color: #756b73; }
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


def _clear_active_analysis_state() -> None:
    for key in (
        "ecg_analysis",
        "ecg_predictions",
        "ecg_image_processing",
        "ecg_printed_report",
        "ecg_image_processing_key",
        "ecg_package_source_sha256",
        "ecg_source_original_image",
        "ecg_source_preview_image",
        "ecg_source_preview_png",
        "analysis_record_name",
        "analysis_record_id",
        "analysis_record_metadata",
        "analysis_source_key",
        "analysis_completed_at",
    ):
        st.session_state.pop(key, None)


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
    if "dashboard_navigation" in st.session_state and st.session_state[
        "dashboard_navigation"
    ] not in DOCTOR_NAVIGATION:
        st.session_state["dashboard_navigation"] = "Dashboard"

    with st.sidebar:
        st.markdown("### ♡ 12-lead ECG")
        st.caption("Review workspace")
        st.space("small")
        page = st.radio(
            "Workspace",
            options=DOCTOR_NAVIGATION,
            key="dashboard_navigation",
            label_visibility="collapsed",
        )
        st.space("small")
        active_name = st.session_state.get("analysis_record_name")
        if active_name:
            st.caption(f"**Active record:** {active_name}")
    return page, False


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
        outputs = bundle.predict_all(
            analysis.model_features,
            analysis.raw_signal,
            analysis.sampling_rate,
            reliability_score=analysis.reliability_score,
        )
        return {name: outputs[name] for name in MODEL_ORDER if name in outputs}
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


@st.cache_data(ttl="1h", max_entries=4, show_spinner=False)
def _leadwise_mean_heart_rates(
    filtered_signal: np.ndarray,
    sampling_rate: float,
    lead_names: tuple[str, ...],
    reliability_scores: tuple[float, ...],
) -> tuple[tuple[dict[str, Any], ...], float | None]:
    rows: list[dict[str, Any]] = []
    measured_rates: list[float] = []
    for index, lead in enumerate(lead_names):
        score = reliability_scores[index] if index < len(reliability_scores) else np.nan
        if not np.isfinite(score) or score < RELIABILITY_CAUTION_BOUNDARY:
            rows.append(
                {
                    "Lead": lead,
                    "Mean heart rate": "Not available",
                    "Valid RR intervals": 0,
                    "Status": "Lead reliability below the existing caution boundary",
                }
            )
            continue

        lead_signal = np.asarray(filtered_signal[:, index], dtype=np.float64)
        try:
            detected = waveform_delineation.delineate_pqrst(
                lead_signal,
                sampling_rate,
            )
            waveform_table = waveform_delineation.create_waveform_table(
                detected,
                sampling_rate,
                lead_name=lead,
            )
            r_peaks = interval_extraction.extract_r_peaks(
                waveform_table,
                sample_count=lead_signal.size,
            )
            boundaries = {
                name: [None] * len(r_peaks)
                for name in interval_extraction.BOUNDARY_NAMES
            }
            intervals = interval_extraction.calculate_per_beat_intervals(
                r_peaks,
                boundaries,
                sampling_rate,
                lead_name=lead,
            )
        except ValueError as exc:
            LOGGER.warning(
                "Lead-wise RR measurement unavailable for %s: %s",
                lead,
                exc,
            )
            rows.append(
                {
                    "Lead": lead,
                    "Mean heart rate": "Not available",
                    "Valid RR intervals": 0,
                    "Status": "R-R delineation unavailable",
                }
            )
            continue

        valid_rr = _valid_interval_values(
            intervals,
            "rr_interval_ms",
            "rr_status",
        )
        if not len(valid_rr):
            rows.append(
                {
                    "Lead": lead,
                    "Mean heart rate": "Not available",
                    "Valid RR intervals": 0,
                    "Status": "No valid consecutive R-R intervals detected",
                }
            )
            continue

        heart_rate = 60000.0 / float(np.mean(valid_rr))
        measured_rates.append(heart_rate)
        rows.append(
            {
                "Lead": lead,
                "Mean heart rate": f"{heart_rate:.1f} bpm",
                "Valid RR intervals": len(valid_rr),
                "Status": "Available",
            }
        )

    overall_mean = (
        float(np.mean(measured_rates))
        if len(measured_rates) >= 2
        else None
    )
    return tuple(rows), overall_mean


def _render_leadwise_heart_rates(analysis: ECGAnalysis) -> None:
    score_column = "normalized_lead_reliability_score"
    scores_by_lead = (
        dict(
            zip(
                analysis.lead_reliability["lead"].astype(str),
                pd.to_numeric(
                    analysis.lead_reliability[score_column],
                    errors="coerce",
                ),
            )
        )
        if {"lead", score_column}.issubset(analysis.lead_reliability.columns)
        else {}
    )
    reliability_scores = tuple(
        float(scores_by_lead.get(lead, np.nan))
        for lead in analysis.lead_names
    )
    rows, overall_mean = _leadwise_mean_heart_rates(
        analysis.filtered_signal,
        analysis.sampling_rate,
        analysis.lead_names,
        reliability_scores,
    )
    with st.container(border=True, key="leadwise_heart_rates"):
        st.subheader("Lead-wise mean heart rate", anchor=False)
        st.metric(
            "Overall mean across usable leads",
            f"{overall_mean:.1f} bpm" if overall_mean is not None else "Not available",
        )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            alt="Mean heart rate from valid consecutive R-R intervals per lead",
        )
        st.caption(
            "Lead values use only valid consecutive R-R intervals from leads at or "
            "above the existing reliability caution boundary. Overall mean requires "
            "at least two measurable leads."
        )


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


def _validated_reliability_score(
    analysis: ECGAnalysis | None,
    image_processing: ECGImagePageProcessing | None = None,
) -> float | None:
    if analysis is None:
        return None
    if image_processing is not None:
        reconstruction = getattr(image_processing, "reconstruction", None)
        inspection = getattr(image_processing, "inspection", None)
        if (
            getattr(reconstruction, "signal", None) is None
            or not getattr(inspection, "calibration_confirmed", False)
        ):
            return None
    try:
        score = float(analysis.reliability_score)
    except (TypeError, ValueError, OverflowError):
        return None
    return score if np.isfinite(score) and 0.0 <= score <= 1.0 else None


def _image_reliability_unavailable_reason(
    analysis: ECGAnalysis | None,
    image_processing: ECGImagePageProcessing,
) -> str:
    reasons = []
    inspection = getattr(image_processing, "inspection", None)
    if not getattr(inspection, "calibration_confirmed", False):
        reasons.append("image calibration was not confirmed")
    reconstruction = getattr(image_processing, "reconstruction", None)
    if getattr(reconstruction, "signal", None) is None:
        reasons.append("complete waveform validation did not pass")
    if analysis is None:
        reasons.append("validated waveform analysis is unavailable")
    return " and ".join(reasons) or "a valid record reliability score is unavailable"


def _render_overall_reliability(
    analysis: ECGAnalysis | None,
    *,
    image_processing: ECGImagePageProcessing | None = None,
) -> bool:
    score = _validated_reliability_score(analysis, image_processing)
    if score is None:
        if image_processing is not None:
            st.caption(
                "Overall reliability scoring is unavailable because "
                f"{_image_reliability_unavailable_reason(analysis, image_processing)}."
            )
        return False

    with st.container(border=True, key="overall_ecg_reliability"):
        st.subheader("Overall ECG Reliability", anchor=False)
        st.metric("ECG Reliability Score", f"{score:.0%}")
        st.progress(score, text=f"{score:.0%}")
        st.caption(
            "This score reflects reliability of the complete ECG recording and its "
            "measurements—not disease probability or model confidence."
        )
        st.caption(
            "Existing composite: 30% mean lead reliability + 70% feature reliability; "
            "the feature component weights per-lead features 40%, HRV 20%, and "
            "intervals 40%. Unavailable features retain their existing zero contribution."
        )
    return True


def _canonical_lead_label(lead: object) -> str:
    canonical = str(lead).strip().upper()
    return {
        "AVR": "aVR",
        "AVL": "aVL",
        "AVF": "aVF",
    }.get(canonical, canonical)


def _lead_reliability_table(analysis: ECGAnalysis) -> pd.DataFrame:
    score_column = "normalized_lead_reliability_score"
    score_by_lead: dict[str, float | None] = {}
    lead_scores = analysis.lead_reliability
    if {"lead", score_column}.issubset(lead_scores.columns):
        for raw_lead, group in lead_scores.groupby(
            lead_scores["lead"].astype(str).str.strip().str.upper(),
            sort=False,
        ):
            if len(group) != 1:
                score_by_lead[str(raw_lead)] = None
                continue
            score = pd.to_numeric(group[score_column].iloc[0], errors="coerce")
            score_by_lead[str(raw_lead)] = (
                float(score)
                if pd.notna(score) and np.isfinite(float(score))
                else None
            )

    signal_index: dict[str, int | None] = {}
    for index, lead in enumerate(analysis.lead_names):
        key = str(lead).strip().upper()
        signal_index[key] = index if key not in signal_index else None

    quality_by_lead: dict[str, pd.Series | None] = {}
    quality_report = getattr(analysis, "quality_report", pd.DataFrame())
    if "lead" in quality_report.columns:
        for raw_lead, group in quality_report.groupby(
            quality_report["lead"].astype(str).str.strip().str.upper(),
            sort=False,
        ):
            quality_by_lead[str(raw_lead)] = (
                group.iloc[0] if len(group) == 1 else None
            )

    raw_signal = np.asarray(analysis.raw_signal)
    rows: list[dict[str, str]] = []
    for lead in MODEL_LEADS:
        score = score_by_lead.get(lead)
        index = signal_index.get(lead)
        signal_valid = (
            index is not None
            and raw_signal.ndim == 2
            and index < raw_signal.shape[1]
            and raw_signal.shape[0] >= 2
            and np.isfinite(raw_signal[:, index]).all()
        )
        score_valid = (
            signal_valid
            and score is not None
            and np.isfinite(score)
            and 0.0 <= score <= 1.0
        )
        quality_row = quality_by_lead.get(lead)

        def quality_value(
            column: str,
            suffix: str,
            precision: int = 1,
        ) -> str:
            if quality_row is None or column not in quality_row.index:
                return "Unavailable"
            value = pd.to_numeric(quality_row[column], errors="coerce")
            if pd.isna(value) or not np.isfinite(float(value)):
                return "Unavailable"
            return f"{float(value):.{precision}f}{suffix}"

        if not score_valid:
            status = "Insufficient data"
            reason = "No valid per-lead score and finite waveform are available."
            score_text = "Unavailable"
        else:
            score_text = f"{score:.1%}"
            status = (
                "Poor signal quality"
                if score < RELIABILITY_CAUTION_BOUNDARY
                else _quality_band_label(score)
            )
            snr = quality_value("snr_db", "")
            reason = (
                f"Low estimated SNR ({snr} dB)"
                if score < RELIABILITY_CAUTION_BOUNDARY and snr != "Unavailable"
                else (
                    "Low signal-quality score"
                    if score < RELIABILITY_CAUTION_BOUNDARY
                    else "—"
                )
            )

        rows.append(
            {
                "Lead": _canonical_lead_label(lead),
                "Reliability score": score_text,
                "Signal quality": status,
                "Estimated SNR (dB)": quality_value("snr_db", ""),
                "Baseline wander RMS (mV)": quality_value(
                    "baseline_wander_rms_mv",
                    "",
                    precision=3,
                ),
                "High-frequency noise RMS (mV)": quality_value(
                    "high_frequency_noise_rms_mv",
                    "",
                    precision=3,
                ),
                "Reason / status": reason,
            }
        )
    return pd.DataFrame(rows)


def _render_lead_reliability(analysis: ECGAnalysis) -> None:
    scores = _lead_reliability_table(analysis)
    st.subheader("Lead-wise reliability scores", anchor=False)
    st.dataframe(
        scores,
        hide_index=True,
        width="stretch",
        alt="Existing normalized reliability scores and quality indicators for all 12 ECG leads",
    )
    st.caption(
        "Lead scores reuse the existing normalized signal-quality scores. Lower scores "
        "reflect lower estimated SNR; baseline-wander and high-frequency-noise RMS "
        "are shown where available. Missing or invalid leads have no numeric score."
    )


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

    def mean_or_none(values: np.ndarray | list[float]) -> float | None:
        return float(np.mean(values)) if len(values) else None

    axis_deg, axis_note = _estimate_cardiac_axis_deg(analysis)
    total_beats = int(len(intervals))
    hr_val = 60000.0 / float(np.mean(valid_rr)) if len(valid_rr) else None
    hrv_features = analysis.hrv_features

    def finite_hrv_value(name: str) -> float | None:
        try:
            value = float(hrv_features.get(name, np.nan))
        except (TypeError, ValueError, OverflowError):
            return None
        return value if np.isfinite(value) else None

    hrv_values = {
        "hrv_sdnn_ms": finite_hrv_value("sdnn_ms"),
        "hrv_rmssd_ms": finite_hrv_value("rmssd_ms"),
        "hrv_pnn50_percent": finite_hrv_value("pnn50_percent"),
    }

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
        "cardiac_axis_deg": axis_note,
    }
    for key, value in hrv_values.items():
        if key == "hrv_sdnn_ms":
            count = int(hrv_features.get("hrv_valid_rr_count", 0))
            availability[key] = (
                f"Available · {count} valid RR intervals"
                if value is not None
                else "Unavailable · at least 2 valid RR intervals are required"
            )
        else:
            count = int(hrv_features.get("hrv_successive_difference_count", 0))
            availability[key] = (
                f"Available · {count} adjacent RR differences"
                if value is not None
                else "Unavailable · no adjacent valid RR differences"
            )

    return {
        "heart_rate_bpm": hr_val,
        "pr_interval_ms": mean_or_none(valid_pr),
        "qrs_duration_ms": mean_or_none(valid_qrs),
        "qt_interval_ms": mean_or_none(valid_qt),
        "qtc_bazett_ms": mean_or_none(valid_qtc),
        "rr_interval_ms": mean_or_none(valid_rr),
        "cardiac_axis_deg": axis_deg,
        **hrv_values,
        "measurement_availability": availability,
        "valid_rr_count": int(len(valid_rr)),
        "detected_r_peaks": int(
            pd.to_numeric(intervals["r_peak_sample"], errors="coerce").notna().sum()
        )
        if "r_peak_sample" in intervals.columns
        else 0,
    }


def _waveform_measurements_from_analysis(
    analysis: ECGAnalysis | None,
    summary_features: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    if analysis is None:
        return {}
    summary = (
        summary_features
        if summary_features is not None
        else _summary_features(analysis)
    )
    intervals = analysis.intervals

    def valid_count(value_column: str, status_column: str) -> int:
        if not {value_column, status_column}.issubset(intervals.columns):
            return 0
        return int(len(_valid_interval_values(intervals, value_column, status_column)))

    paired_qtc_beats = 0
    if {"qt_interval_ms", "qt_status", "rr_interval_ms", "rr_status"}.issubset(
        intervals.columns
    ):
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
                paired_qtc_beats += 1

    return {
        "HR_bpm": waveform_entry(
            summary.get("heart_rate_bpm"),
            valid_beats=valid_count("rr_interval_ms", "rr_status"),
            lead="II",
        ),
        "PR_ms": waveform_entry(
            summary.get("pr_interval_ms"),
            valid_beats=valid_count("pr_interval_ms", "pr_status"),
            lead="II",
        ),
        "QRS_ms": waveform_entry(
            summary.get("qrs_duration_ms"),
            valid_beats=valid_count("qrs_duration_ms", "qrs_status"),
            lead="II",
        ),
        "QT_ms": waveform_entry(
            summary.get("qt_interval_ms"),
            valid_beats=valid_count("qt_interval_ms", "qt_status"),
            lead="II",
        ),
        "QTc_ms": waveform_entry(
            summary.get("qtc_bazett_ms"),
            valid_beats=paired_qtc_beats,
            lead="II",
        ),
        "Axis_deg": waveform_entry(
            summary.get("cardiac_axis_deg"),
            valid_beats=0,
            lead="I + aVF",
        ),
    }


def _hybrid_measurements_for_analysis(
    analysis: ECGAnalysis | None,
    printed_report: PrintedECGReport | None,
    summary_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return build_hybrid_measurements(
        printed_values_from_report(printed_report),
        _waveform_measurements_from_analysis(analysis, summary_features),
    )


def _render_hybrid_measurements(
    printed_report: PrintedECGReport | None,
    waveform_measurements: dict[str, Any],
) -> None:
    hybrid = build_hybrid_measurements(
        printed_values_from_report(printed_report),
        waveform_measurements,
    )
    if not hybrid_measurements_have_values(hybrid):
        return
    with st.container(border=True, key="hybrid_measurements"):
        st.subheader(
            "Hybrid measurements — printed OCR vs waveform",
            anchor=False,
        )
        st.caption(
            "Printed OCR values are preferred for display when available and remain "
            "unverified printout text; waveform-derived values are used only when no "
            "printed value was extracted. Both values are shown when available, and "
            "large differences are flagged for review."
        )
        st.dataframe(
            pd.DataFrame(hybrid_measurement_rows(hybrid)),
            hide_index=True,
        )
        st.caption(
            "Display-only comparison. Hybrid values are not model features, model "
            "predictions, or reliability inputs. QTc difference is informational "
            "only: waveform QTc uses the Bazett correction, while the printed QTc "
            "correction method is not identified by OCR."
        )


def _render_clinical_summary_metrics(
    analysis: ECGAnalysis | None,
    *,
    title: str | None = None,
    include_reliability_score: bool = True,
) -> bool:
    summary = _summary_features(analysis) if analysis is not None else {}
    metric_specs = [
        ("Heart Rate", "heart_rate_bpm", "bpm"),
        ("RR Interval", "rr_interval_ms", "ms"),
        ("PR Interval", "pr_interval_ms", "ms"),
        ("QRS Duration", "qrs_duration_ms", "ms"),
        ("QT Interval", "qt_interval_ms", "ms"),
        ("QTc Interval", "qtc_bazett_ms", "ms"),
        ("Cardiac Axis", "cardiac_axis_deg", "°"),
        ("HRV · SDNN", "hrv_sdnn_ms", "ms"),
        ("HRV · RMSSD", "hrv_rmssd_ms", "ms"),
        ("HRV · pNN50", "hrv_pnn50_percent", "%"),
    ]
    metric_specs = [
        (label, key, unit, summary[key])
        for label, key, unit in metric_specs
        if summary.get(key) is not None and np.isfinite(summary[key])
    ]
    reliability_score = (
        analysis.reliability_score
        if analysis is not None
        and analysis.reliability_score is not None
        and np.isfinite(analysis.reliability_score)
        else None
    )
    if not metric_specs and reliability_score is None:
        return False

    if title:
        st.subheader(title, anchor=False)
    with st.grid(3, min_column_width=190, gap="small"):
        for label, _, unit, value in metric_specs:
            with st.container(border=True):
                st.metric(label, f"{value:.1f} {unit}")
        if reliability_score is not None:
            quality_label = _quality_band_label(reliability_score, complete=True)
            with st.container(border=True):
                st.metric("Signal Quality", quality_label)
            if include_reliability_score:
                with st.container(border=True):
                    st.metric("ECG Reliability Score", f"{reliability_score:.0%}")
    if analysis is not None and any(key.startswith("hrv_") for _, key, _, _ in metric_specs):
        limitation = analysis.hrv_features.get("hrv_limitation")
        if limitation:
            st.caption(str(limitation))
    if analysis is not None and reliability_score is not None:
        st.caption(_digital_reliability_explanation(analysis))
    return True


def _session_clinical_assessment(
    analysis: ECGAnalysis | None,
) -> dict[str, Any]:
    if analysis is None:
        return build_risk_assessment(None, None, None, ())

    lead_scores: dict[str, float] = {}
    lead_reliability = analysis.lead_reliability
    score_column = "normalized_lead_reliability_score"
    if {"lead", score_column}.issubset(lead_reliability.columns):
        lead_scores = {
            str(lead): float(score)
            for lead, score in zip(
                lead_reliability["lead"],
                pd.to_numeric(
                    lead_reliability[score_column],
                    errors="coerce",
                ),
            )
            if np.isfinite(score)
        }
    return build_risk_assessment(
        st.session_state.get("ecg_predictions"),
        analysis.reliability_score,
        lead_scores,
        analysis.lead_names,
    )


def _assessment_status_text(assessment: dict[str, Any]) -> str:
    category = assessment["category"]
    patterns = assessment["detected_patterns"]
    if category == "High":
        return "Abnormality signal detected"
    if category == "Moderate" and patterns:
        return "Possible abnormality detected"
    if category == "Moderate":
        return "Inconclusive · model disagreement"
    if category == "Inconclusive" and patterns:
        return "Possible abnormality flagged · overall result inconclusive"
    if category == "Low":
        return "No abnormality detected by evaluated models"
    return "Inconclusive · insufficient data"


_FRIENDLY_MODEL_NAMES: dict[str, str] = FRIENDLY_MODEL_NAMES


def _friendly_model_name(model_key: str) -> str:
    return _FRIENDLY_MODEL_NAMES.get(model_key, model_key)


def _model_threshold_results_frame(
    model_evidence: list[dict[str, Any]],
) -> pd.DataFrame:
    classes = ("NORM", "MI", "STTC", "HYP", "CD")
    by_model: dict[str, dict[str, str]] = {}
    for row in model_evidence:
        model_key = str(row.get("model", ""))
        class_code = str(row.get("class_code", ""))
        status = str(row.get("status", "Unavailable"))
        if status not in ("Threshold met", "Below threshold", "Unavailable"):
            status = "Unavailable"
        by_model.setdefault(model_key, {})[class_code] = status

    records = []
    for model_key in MODEL_ORDER:
        decisions = by_model.get(model_key, {})
        record: dict[str, str] = {"Model": _friendly_model_name(model_key)}
        for class_code in classes:
            record[class_code] = decisions.get(class_code, "Unavailable")
        records.append(record)
    return pd.DataFrame(records, columns=["Model", *classes])


def _reported_ecg_interpretation_text(printed_report: Any) -> str | None:
    if printed_report is None:
        return None
    interpretation = getattr(printed_report, "printed_interpretation", None)
    if interpretation is None:
        return None
    if getattr(interpretation, "status", None) != "extracted_unconfirmed":
        return None
    text = str(getattr(interpretation, "value", "") or "").strip()
    return text or None


def _waveform_context_for_knowledge(
    waveform_valid_lead_count: int | None,
) -> tuple[bool, int]:
    if waveform_valid_lead_count is not None:
        count = max(0, int(waveform_valid_lead_count))
        return count > 0, count
    img_proc = st.session_state.get("ecg_image_processing")
    if (
        img_proc is not None
        and hasattr(img_proc, "inspection")
        and hasattr(img_proc, "reconstruction")
    ):
        try:
            lw_summary = analyze_lead_wise_image_processing(img_proc)
            count = max(0, int(lw_summary.valid_lead_count))
            return count > 0, count
        except Exception:
            LOGGER.debug("Lead-wise image summary unavailable for clinical knowledge context.", exc_info=True)
    return False, 0


def _render_clinical_knowledge_section(
    summary: ClinicalKnowledgeSummary,
    *,
    detailed: bool,
) -> None:
    if not detailed:
        st.caption(f"**What this means:** {summary.summary_message}")
        st.caption(f"**Urgency:** {summary.urgency_guidance}")
        st.caption(f"**Emergency signs:** {summary.emergency_warning}")
        return

    with st.container(border=True, key="clinical_knowledge_guidance"):
        st.subheader("What does this mean?", anchor=False)
        st.write(summary.summary_message)
        if summary.waveform_findings_note:
            st.caption(summary.waveform_findings_note)

        if summary.items:
            for item in summary.items:
                st.markdown(f"**{item.title}**")
                st.caption(item.evidence_summary)
                st.write(item.plain_language_explanation)
                st.caption(f"ECG pattern scope: {item.ecg_pattern_overview}")
                st.markdown(
                    f"**Possible clinical significance:** {item.possible_clinical_significance}"
                )
                investigations_md = "\n".join(
                    f"- {step}" for step in item.suggested_investigations
                )
                st.markdown(
                    "**Suggested follow-up investigations (as clinically appropriate):**\n"
                    + investigations_md
                )
                st.markdown(f"**Specialist consultation:** {item.specialist_consultation}")
                st.caption(f"Urgency: {item.urgency_guidance}")
                st.caption(item.non_diagnostic_note)
        else:
            st.markdown(f"**Recommended medical follow-up:** {summary.specialist_summary}")

        st.markdown(f"**Urgency guidance:** {summary.urgency_guidance}")
        st.markdown("**Important precautions and emergency warning signs**")
        st.warning(summary.emergency_warning)
        warning_lines = "\n".join(
            f"- {sign}" for sign in summary.emergency_warning_signs
        )
        st.markdown(warning_lines)
        st.caption(summary.evidence_distinction_note)
        st.caption(summary.non_diagnostic_disclaimer)


def _render_clinical_findings(
    analysis: ECGAnalysis | None,
    *,
    show_detailed_guidance: bool = False,
    waveform_valid_lead_count: int | None = None,
) -> None:
    assessment = _session_clinical_assessment(analysis)
    category = assessment["category"]
    patterns = assessment["detected_patterns"]
    conflicts = assessment.get("conflicting_classes", [])
    low_leads = assessment.get("reliability", {}).get("low_quality_leads", [])
    reported_findings = _reported_ecg_interpretation_text(
        st.session_state.get("ecg_printed_report")
    )
    waveform_available, valid_lead_count = _waveform_context_for_knowledge(
        waveform_valid_lead_count
    )
    knowledge_summary = build_clinical_knowledge_summary(
        assessment,
        waveform_findings_available=waveform_available,
        waveform_valid_lead_count=valid_lead_count,
        printed_report_available=reported_findings is not None,
    )

    with st.container(border=True, key="clinical_findings"):
        st.subheader("Disease / abnormality status", anchor=False)
        st.metric("Assessment", _assessment_status_text(assessment))

        if patterns:
            for pattern in patterns:
                support_count = pattern.get("supporting_model_count", 0)
                valid_count = pattern.get("valid_model_count", len(MODEL_ORDER))
                supporting_names = ", ".join(
                    _friendly_model_name(name)
                    for name in pattern.get("supporting_models", [])
                )
                st.markdown(f"**{pattern['title']}**")
                st.caption(
                    f"Flagged by {support_count}/{valid_count} models"
                    + (f": {supporting_names}" if supporting_names else "")
                )
                st.write(pattern["may_indicate"])
                st.caption(pattern["next_step"])
            if category == "Inconclusive":
                reason = (
                    "Signal reliability is insufficient for an overall interpretation."
                    if assessment["reliability"]["reasons_insufficient"]
                    else "Complete valid model outputs are unavailable; the finding is not conclusive."
                )
                st.info(reason)
        elif category == "Low":
            st.write(
                "No evaluated abnormal ECG pattern was detected. This result "
                "does not rule out disease or replace clinical review."
            )
        elif category == "Moderate":
            st.write(
                "Available model findings disagree; no single abnormal pattern "
                "can be summarized reliably."
            )
        elif analysis is None:
            if st.session_state.get("ecg_image_processing") is None:
                st.write("Analyze a valid ECG before interpreting model findings.")
        elif assessment["reliability"]["reasons_insufficient"]:
            st.write(
                "Signal reliability or complete lead coverage is insufficient "
                "for a research finding."
            )
        else:
            st.write(
                "Required model outputs are unavailable or invalid; no "
                "abnormality status can be assigned."
            )

        if conflicts:
            conflict_lines = []
            for conflict in conflicts:
                class_code = conflict["class_code"]
                pos_names = ", ".join(
                    _friendly_model_name(name)
                    for name in conflict.get("positive_models", [])
                )
                neg_names = ", ".join(
                    _friendly_model_name(name)
                    for name in conflict.get("negative_models", [])
                )
                conflict_lines.append(
                    f"- **{class_code}** — Threshold met: {pos_names or 'None'} · "
                    f"Below threshold: {neg_names or 'None'}"
                )
            st.markdown("**Model disagreement:**\n" + "\n".join(conflict_lines))

        if category == "Inconclusive" and analysis is not None:
            decision_reason = str(assessment.get("decision_reason") or "").strip()
            if decision_reason:
                st.caption(f"Inconclusive reason: {decision_reason}")
            if low_leads:
                st.caption(
                    "Low-reliability lead(s) below the 0.50 caution boundary: "
                    + ", ".join(str(lead) for lead in low_leads)
                )

        if analysis is not None and assessment.get("model_evidence"):
            with st.expander("Per-model threshold results", expanded=False):
                st.dataframe(
                    _model_threshold_results_frame(assessment["model_evidence"]),
                    hide_index=True,
                    width="stretch",
                    alt="Binary threshold-based prediction decisions for each model and class",
                )
                st.caption(
                    "Each model uses its own saved threshold. Raw uncalibrated "
                    "probabilities are not shown."
                )

        if reported_findings is not None:
            st.markdown("**Reported ECG Findings**")
            st.write(reported_findings)
            st.caption("Reported interpretation · Pending verification")

        st.markdown(f"**Recommended next steps:** {assessment['follow_up_guidance']}")
        review_text = (
            "Recommended"
            if assessment["medical_review_recommended"]
            else "Not indicated by this research result"
        )
        st.markdown(f"**Medical review:** {review_text}")
        if not show_detailed_guidance:
            _render_clinical_knowledge_section(knowledge_summary, detailed=False)
        st.caption(
            "Research-only pattern flags, not diagnoses or medical clearance. "
            "Model scores are not calibrated and are not shown."
        )

    if show_detailed_guidance:
        _render_clinical_knowledge_section(knowledge_summary, detailed=True)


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

    m1_diag = getattr(processing, "preprocessing_diagnostics", None)
    if isinstance(m1_diag, dict) and m1_diag:
        m1_images = m1_diag.get("images") or {}
        grid_sum = m1_diag.get("grid_summary") or {}
        with st.expander("Preprocessing & local grid diagnostics (M1/M2)", expanded=False):
            st.caption(
                f"Ink method: `{m1_diag.get('ink_method', 'unknown')}`"
                + (
                    f" (fallback: {m1_diag.get('ink_fallback_reason')})"
                    if m1_diag.get("ink_fallback_reason")
                    else ""
                )
                + f" · Deskew: `{m1_diag.get('deskew_degrees', 0.0):+.2f}°`"
                + f" · Baseline method: `{m1_diag.get('baseline_method', 'unknown')}`"
                + f" (banner rows masked: {m1_diag.get('baseline_banner_rows_masked', 0)})"
                + f" · Grid: `{grid_sum.get('detected', False)}`"
                + f" via `{grid_sum.get('detector_method', 'global')}`"
                + f" (conf {grid_sum.get('confidence', 0.0):.0%}, "
                + f"tiles {grid_sum.get('local_accepted_tiles', 0)}/{grid_sum.get('local_total_tiles', 0)}"
                + (
                    f", CV {grid_sum.get('local_spacing_cv'):.1%}"
                    if grid_sum.get("local_spacing_cv") is not None
                    else ""
                )
                + (", distortion detected" if grid_sum.get("distortion_detected") else "")
                + ")"
            )
            preview_specs = (
                ("Original image", "original_image"),
                ("Preprocessed image", "preprocessed_image"),
                ("Separated waveform ink", "waveform_ink"),
                ("Detected waveform regions", "detected_regions"),
                ("Local tile grid confidence map", "local_grid_map"),
            )
            cols = st.columns(2, gap="small")
            for idx, (label, img_key) in enumerate(preview_specs):
                preview_img = m1_images.get(img_key)
                if preview_img is not None:
                    with cols[idx % 2]:
                        st.image(
                            preview_img,
                            caption=label,
                            alt=label,
                            width="stretch",
                        )

    with st.expander("Extracted text for verification"):
        st.text(inspection.ocr_text or "No text was recognized.")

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


def _printed_report_measurement_values(
    report: PrintedECGReport,
) -> list[tuple[str, str]]:
    measurements: list[tuple[str, str]] = []
    for label, field in (
        ("Heart Rate", report.printed_hr),
        ("PR Interval", report.printed_pr),
        ("QRS Duration", report.printed_qrs),
    ):
        if field.status == "extracted_unconfirmed" and field.value.strip():
            measurements.append((label, field.value))

    qt_qtc = report.printed_qt_qtc
    if qt_qtc.status == "extracted_unconfirmed":
        pair = re.fullmatch(
            r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*ms\s*",
            qt_qtc.value,
            flags=re.IGNORECASE,
        )
        if pair:
            measurements.extend(
                (
                    ("QT Interval", f"{pair.group(1)} ms"),
                    ("QTc Interval", f"{pair.group(2)} ms"),
                )
            )
        else:
            qt_match = re.search(
                r"\bQT\s+(\d+(?:\.\d+)?\s*ms)\b",
                qt_qtc.value,
                flags=re.IGNORECASE,
            )
            qtc_match = re.search(
                r"\bQTc\s+(\d+(?:\.\d+)?\s*ms)\b",
                qt_qtc.value,
                flags=re.IGNORECASE,
            )
            if qt_match:
                measurements.append(("QT Interval", qt_match.group(1)))
            if qtc_match:
                measurements.append(("QTc Interval", qtc_match.group(1)))

    if report.printed_axes.status == "extracted_unconfirmed":
        measurements.append(("Cardiac Axis", report.printed_axes.value))
    return measurements


def _render_lead_wise_image_analysis(
    processing: ECGImagePageProcessing,
    *,
    key_prefix: str = "lead_wise",
) -> None:
    """Render strictly gated per-lead image-derived research measurements."""
    lead_wise = analyze_lead_wise_image_processing(processing)
    with st.container(border=True, key=f"{key_prefix}_lead_wise_section"):
        st.subheader("Image-Derived Lead-Wise Analysis", anchor=False)
        st.caption(LEAD_WISE_DISCLAIMER)
        st.caption(
            f"Provenance: `{lead_wise.provenance}` · "
            f"{lead_wise.digitized_lead_count} / 12 digitized · "
            f"{lead_wise.valid_lead_count} / 12 with validated waveform measurements. "
            "Printed OCR values are displayed separately and are never merged here."
        )
        st.dataframe(
            lead_wise_table_frame(lead_wise),
            hide_index=True,
            width="stretch",
            alt="Image-derived per-lead research measurements across all 12 leads",
        )
        if lead_wise.waveform_delineation is not None:
            st.markdown("**M4 PQRST delineation and interval estimates**")
            st.caption(
                "Image-derived research estimates use each lead's verified calibration. "
                "J+60/J+80 values are ST research estimates; these results are separate "
                "from native model inference and printed OCR values."
            )
            st.dataframe(
                m4_delineation_table_frame(lead_wise.waveform_delineation),
                hide_index=True,
                width="stretch",
                alt="M4 per-lead PQRST, PR, QRS, QT, QTc, and ST estimate summary",
            )
        digitized_leads = [item for item in lead_wise.leads if item.signal_mv is not None]
        if digitized_leads:
            st.markdown("**Per-lead waveform previews and beat-level details**")
            for item in digitized_leads:
                label = (
                    f"{item.display_name} · {item.digitization_status} · "
                    f"{item.measurement_status}"
                )
                with st.expander(label, expanded=False):
                    if item.reason:
                        st.info(item.reason)
                    for warning in item.warnings:
                        st.warning(warning)
                    m4_item = None
                    if lead_wise.waveform_delineation is not None:
                        m4_item = next(
                            (
                                lead_result
                                for lead_result in lead_wise.waveform_delineation.leads
                                if lead_result.lead == item.lead
                            ),
                            None,
                        )
                    lead_sampling_rate_hz = lead_wise.sampling_rate_hz
                    if m4_item is not None:
                        try:
                            candidate_fs = float(m4_item.sampling_rate_hz)
                        except (TypeError, ValueError, OverflowError):
                            candidate_fs = float("nan")
                        if np.isfinite(candidate_fs) and candidate_fs > 0.0:
                            lead_sampling_rate_hz = candidate_fs
                    time_axis = (
                        np.arange(item.signal_mv.size, dtype=np.float64)
                        / lead_sampling_rate_hz
                    )
                    fig = go.Figure(
                        go.Scatter(
                            x=time_axis,
                            y=item.signal_mv,
                            mode="lines",
                            connectgaps=False,
                            line={"color": "#B8325A", "width": 1.4},
                        )
                    )
                    fig.update_layout(
                        height=220,
                        margin={"l": 35, "r": 15, "t": 15, "b": 35},
                        xaxis_title="Time (s)",
                        yaxis_title="Voltage (mV)",
                        showlegend=False,
                    )
                    st.plotly_chart(
                        fig,
                        width="stretch",
                        key=f"{key_prefix}_wf_{item.lead}",
                        alt=f"Digitized waveform preview for lead {item.display_name}",
                    )
                    if item.landmark_statuses:
                        lm_parts = []
                        for wave in ("P", "Q", "R", "S", "T"):
                            counts = item.landmark_statuses.get(wave, {})
                            if counts:
                                summary_txt = ", ".join(
                                    f"{status}: {count}"
                                    for status, count in sorted(counts.items())
                                )
                                lm_parts.append(f"**{wave}:** {summary_txt}")
                        if lm_parts:
                            st.caption("Landmark statuses — " + " · ".join(lm_parts))
                    if item.beat_measurements:
                        st.dataframe(
                            lead_wise_beat_frame(item),
                            hide_index=True,
                            width="stretch",
                            alt=f"Beat-level research measurements for lead {item.display_name}",
                        )
                    if lead_wise.waveform_delineation is not None:
                        if m4_item is not None:
                            def metadata_text(value: Any) -> str:
                                try:
                                    number = float(value)
                                except (TypeError, ValueError, OverflowError):
                                    return "unavailable"
                                return f"{number:g}" if np.isfinite(number) else "unavailable"

                            confidence_label = (
                                f"{float(m4_item.extraction_confidence):.2f}"
                                if metadata_text(m4_item.extraction_confidence) != "unavailable"
                                else "unavailable"
                            )
                            st.caption(
                                "M4 per-lead calibration: "
                                f"{m4_item.calibration_status}; "
                                f"{metadata_text(m4_item.sampling_rate_hz)} Hz; "
                                f"{metadata_text(m4_item.pixels_per_mm)} px/mm; "
                                f"{metadata_text(m4_item.paper_speed_mm_s)} mm/s; "
                                f"{metadata_text(m4_item.gain_mm_per_mv)} mm/mV; "
                                f"M3 trace confidence {confidence_label} "
                                "(not a landmark probability)."
                            )
                            if m4_item.reason:
                                st.info(m4_item.reason)
                            if m4_item.beats:
                                st.dataframe(
                                    m4_delineation_beat_frame(m4_item),
                                    hide_index=True,
                                    width="stretch",
                                    alt=(
                                        "M4 original sample indices, timestamps, landmarks, "
                                        f"and interval statuses for lead {item.display_name}"
                                    ),
                                )
                            for warning in m4_item.warnings:
                                st.warning(warning)
        else:
            st.caption(
                "No digitized lead waveforms are available for preview. "
                "Individual lead traces require confirmed grid spacing, paper speed, and voltage gain."
            )


def _render_image_clinical_summary(
    printed_report: PrintedECGReport | None,
    analysis: ECGAnalysis | None,
) -> int | None:
    record_name = str(st.session_state.get("analysis_record_name", "Uploaded ECG image"))
    valid_lead_count: int | None = None
    st.header("Clinical Review Summary", icon=":material/health_and_safety:")
    with st.container(border=True, key="image_clinical_review_summary"):
        st.subheader(record_name, anchor=False)
        st.caption(
            f"Uploaded ECG image/PDF · Analysis date: {_analysis_time_label()}"
        )
        _render_overall_reliability(
            analysis,
            image_processing=st.session_state.get("ecg_image_processing"),
        )
        if analysis is None:
            img_proc_summary = st.session_state.get("ecg_image_processing")
            if (
                img_proc_summary is not None
                and hasattr(img_proc_summary, "inspection")
                and hasattr(img_proc_summary, "reconstruction")
            ):
                lw_summary = analyze_lead_wise_image_processing(img_proc_summary)
                valid_lead_count = lw_summary.valid_lead_count
                st.caption(
                    f"Image-derived per-lead waveform measurements: "
                    f"{lw_summary.valid_lead_count} / 12 leads available "
                    f"(provenance: `{lw_summary.provenance}`). "
                    "Automated 12-lead model inference remains disabled; "
                    "printed OCR measurements are shown separately below."
                )
            else:
                st.caption(
                    "Waveform-based measurements are unavailable because image validation "
                    "was incomplete. Printed report measurements are shown separately "
                    "where available."
                )
        else:
            _render_clinical_summary_metrics(
                analysis,
                title="Validated waveform measurements",
                include_reliability_score=False,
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

        measurements = _printed_report_measurement_values(printed_report)
        if measurements:
            with st.container(border=True, key="printed_report_measurements"):
                st.subheader(
                    "Extracted from printed ECG report (OCR)",
                    anchor=False,
                )
                with st.grid("auto", min_column_width=165, gap="small"):
                    for label, value in measurements:
                        with st.container(border=True):
                            st.metric(label, value)
                            st.caption("OCR-extracted · unverified printout value")

    if analysis is not None:
        _render_hybrid_measurements(
            printed_report,
            _waveform_measurements_from_analysis(analysis),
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
    return valid_lead_count

def _render_doctor_dashboard(
    analysis: ECGAnalysis | None,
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
            previous_analysis_source = st.session_state.get("analysis_source_key")
            upload_source_prefix = f"upload:{source_name}:{digest}:"
            has_active_result = any(
                st.session_state.get(key) is not None
                for key in (
                    "ecg_analysis",
                    "ecg_predictions",
                    "ecg_image_processing",
                )
            )
            if has_active_result and (
                not isinstance(previous_analysis_source, str)
                or not previous_analysis_source.startswith(upload_source_prefix)
            ):
                _clear_active_analysis_state()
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

            source_key = (
                f"upload:{source_name}:{digest}:page-{image_page.page_number}:rot={rot_choice}:crop={crop_tuple}"
                if is_image_or_pdf and image_page is not None
                else f"upload:{source_name}:{digest}:{csv_sampling_rate}"
            )
            if (
                input_valid
                and st.session_state.get("analysis_source_key") != source_key
            ):
                _clear_active_analysis_state()

            if input_valid and st.button(
                "Analyze ECG",
                type="primary",
                icon=":material/monitor_heart:",
                width="stretch",
                key="run_ecg_analysis",
            ):
                record_id = Path(source_name).stem
                _clear_active_analysis_state()
                st.session_state["analysis_record_name"] = source_name
                st.session_state["analysis_record_id"] = record_id
                st.session_state["analysis_source_key"] = source_key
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
                                lead_wise_dict = lead_wise_analysis_as_dict(
                                    analyze_lead_wise_image_processing(processing)
                                )
                                st.session_state["ecg_analysis"] = None
                                st.session_state["ecg_predictions"] = None
                                st.session_state["analysis_record_metadata"] = {
                                    "source": "Uploaded ECG image/PDF",
                                    "filename": source_name,
                                    "image_reconstruction": inspection_as_dict(processing.inspection),
                                    "lead_wise_image_analysis": lead_wise_dict,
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
                                st.session_state["ecg_analysis"] = new_analysis
                                st.session_state["ecg_predictions"] = None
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
                            st.session_state["ecg_analysis"] = new_analysis
                            st.session_state["ecg_predictions"] = None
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

    if img_proc is not None:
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
            clinical_summary=(
                _summary_features(active_analysis)
                if active_analysis is not None
                else None
            ),
            signal_quality_label=(
                _quality_band_label(active_analysis.reliability_score, complete=True)
                if active_analysis is not None
                and active_analysis.reliability_score is not None
                and np.isfinite(active_analysis.reliability_score)
                else None
            ),
            reliability_score=(
                active_analysis.reliability_score
                if active_analysis is not None
                else None
            ),
        )
        image_valid_lead_count: int | None = None
        if not pkg_rendered:
            if img_proc.reconstruction.signal is None:
                st.error(
                    img_proc.reconstruction.reason
                    or "The reconstructed signal did not meet the model input contract."
                )
            image_valid_lead_count = _render_image_clinical_summary(
                printed_report,
                active_analysis,
            )
        _render_clinical_findings(
            active_analysis,
            waveform_valid_lead_count=image_valid_lead_count,
        )
    elif active_analysis is not None:
        _render_overall_reliability(active_analysis)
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
            _render_clinical_summary_metrics(
                active_analysis,
                include_reliability_score=False,
            )
            _render_clinical_findings(active_analysis)
            btn_cols = st.columns(4, gap="small")
            btn_cols[0].button("ECG Analysis", on_click=_navigate_to_page, args=("ECG Analysis",), width="stretch")
            btn_cols[1].button("Signal Quality", on_click=_navigate_to_page, args=("Signal Quality",), width="stretch")
            btn_cols[2].button("Clinical Summary", on_click=_navigate_to_page, args=("Clinical Summary",), width="stretch")
            btn_cols[3].button("Reports", on_click=_navigate_to_page, args=("Reports",), width="stretch")
        with st.container(border=True):
            st.subheader("12-lead ECG visualization", anchor=False)
            _render_waveform_plot(active_analysis)
    else:
        with st.container(border=True, key="dashboard_card"):
            st.header("Clinical Review Summary", icon=":material/health_and_safety:")
            st.info("No ECG has been analyzed in this session yet. Upload a recording above to begin.")
            _render_clinical_summary_metrics(None)
        _render_clinical_findings(None)


def _render_research_tools_page(
    analysis: ECGAnalysis | None,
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
        options=("PTB-XL & Local NPZ", "Detailed Features", "Image Diagnostics"),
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
                st.info("A complete validated waveform is not available.")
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
                    f"{len(reconstruction.lead_waveforms)} of 12 lead strips reconstructed."
                )

        _render_lead_wise_image_analysis(img_proc, key_prefix="ecg_analysis")
        st.caption("Model inference was not run because the image did not meet input validation.")
        if printed_report is not None:
            render_printed_ecg_report_sections(printed_report, key_prefix="analysis_nonpkg")
        return

    assert analysis is not None
    summary = _summary_features(analysis)
    availability = summary["measurement_availability"]

    st.subheader("12-lead waveform", anchor=False)
    st.caption("Choose raw or filtered signal, select leads, and adjust the visible time window.")
    _render_waveform_plot(analysis)
    if img_proc is None or (
        img_proc.reconstruction.signal is not None
        and img_proc.inspection.calibration_confirmed
    ):
        _render_lead_reliability(analysis)
    else:
        st.caption(
            "Lead reliability scores are unavailable because "
            f"{_image_reliability_unavailable_reason(analysis, img_proc)}."
        )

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
        ("Cardiac axis", "cardiac_axis_deg", "°"),
        ("HRV · SDNN", "hrv_sdnn_ms", "ms"),
        ("HRV · RMSSD", "hrv_rmssd_ms", "ms"),
        ("HRV · pNN50", "hrv_pnn50_percent", "%"),
    )
    with st.grid(4, min_column_width=190, gap="small"):
        for label, key, unit in measurement_specs:
            val = summary.get(key)
            display = f"{val:.1f} {unit}" if val is not None and np.isfinite(val) else "Unavailable"
            with st.container(border=True):
                st.metric(label, display)
                st.caption(availability.get(key, "Unavailable"))

    _render_leadwise_heart_rates(analysis)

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
    annotate_landmarks = (
        st.checkbox(
            "Annotate detected Lead II intervals",
            value=False,
            key="viewer_annotate_lead_ii",
        )
        if "II" in visible_leads
        else False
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
            if lead == "II" and annotate_landmarks:
                marker_styles = {
                    "R peak": (
                        "r_peak_sample",
                        None,
                        set(),
                        "#7042a6",
                        "star",
                    ),
                    "P onset": (
                        "p_onset_sample",
                        "pr_status",
                        {"valid"},
                        "#2f7e79",
                        "circle",
                    ),
                    "QRS onset": (
                        "qrs_onset_sample",
                        "qrs_status",
                        {"valid"},
                        "#b8325a",
                        "triangle-up",
                    ),
                    "QRS offset": (
                        "qrs_offset_sample",
                        "qrs_status",
                        {"valid"},
                        "#dc8b37",
                        "triangle-down",
                    ),
                    "T offset": (
                        "t_offset_sample",
                        "qt_status",
                        {"valid"},
                        "#3974a5",
                        "square",
                    ),
                }
                for label, (
                    sample_column,
                    status_column,
                    statuses,
                    color,
                    symbol,
                ) in marker_styles.items():
                    samples = _valid_interval_landmark_samples(
                        analysis.intervals,
                        sample_column,
                        status_column,
                        statuses,
                        data.shape[0],
                    )
                    if samples.size:
                        figure.add_trace(
                            go.Scatter(
                                x=time_axis[samples],
                                y=data[samples, lead_index],
                                mode="markers",
                                name=label,
                                marker={"color": color, "symbol": symbol, "size": 7},
                                hovertemplate=(
                                    f"{label}<br>%{{x:.3f}} s · "
                                    "%{y:.3f} mV<extra></extra>"
                                ),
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
        margin={"l": 35, "r": 25, "t": 60 if annotate_landmarks else 40, "b": 35},
        showlegend=annotate_landmarks,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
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
    if annotate_landmarks:
        st.caption(
            "Lead II markers show detected sample locations only; unsupported or invalid "
            "boundaries are not plotted."
        )


def _valid_interval_landmark_samples(
    intervals: pd.DataFrame,
    sample_column: str,
    status_column: str | None,
    valid_statuses: set[str],
    sample_count: int,
) -> np.ndarray:
    if sample_column not in intervals.columns:
        return np.asarray([], dtype=np.int64)
    rows = intervals
    if status_column is not None:
        if status_column not in rows.columns:
            return np.asarray([], dtype=np.int64)
        rows = rows.loc[rows[status_column].astype(str).str.lower().isin(valid_statuses)]
    samples = pd.to_numeric(rows[sample_column], errors="coerce").dropna().to_numpy()
    if not samples.size:
        return np.asarray([], dtype=np.int64)
    samples = np.asarray(samples, dtype=np.float64)
    samples = samples[np.isfinite(samples) & (samples == np.floor(samples))]
    indices = samples.astype(np.int64)
    return np.unique(indices[(indices >= 0) & (indices < sample_count)])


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


def _render_signal_quality(analysis: ECGAnalysis | None) -> None:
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
        image_validated = (
            recon.signal is not None
            and img_proc.inspection.calibration_confirmed
        )
        summary_cols = st.columns(3)
        summary_cols[0].metric(
            "Image-extraction status",
            _image_reliability_label(img_proc),
            border=True,
        )
        summary_cols[1].metric(
            "Reconstruction completeness",
            f"{len(recon.lead_waveforms)} / 12 leads digitized",
            border=True,
        )
        summary_cols[2].metric(
            "Model input validation",
            "Passed" if image_validated else "Not passed",
            border=True,
        )

        st.caption("Image-extraction status is qualitative and separate from digital record reliability.")
        _render_overall_reliability(analysis, image_processing=img_proc)
        if image_validated and analysis is not None:
            _render_lead_reliability(analysis)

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
        st.caption(
            "Missing leads: " + (", ".join(missing_leads) if missing_leads else "None")
        )
        if incomplete_leads:
            st.caption("Short or incomplete leads: " + ", ".join(incomplete_leads))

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
            alt="Per-lead digitization completeness",
        )
        return

    assert analysis is not None
    score = _validated_reliability_score(analysis)
    quality_label = _quality_band_label(score, complete=score is not None)
    lead_table = _lead_reliability_table(analysis)
    noisy_leads = lead_table.loc[
        lead_table["Signal quality"] == "Poor signal quality",
        "Lead",
    ].tolist()
    missing_or_incomplete = lead_table.loc[
        lead_table["Signal quality"] == "Insufficient data",
        "Lead",
    ].tolist()
    suitable = bool(
        score is not None
        and score >= RELIABILITY_CAUTION_BOUNDARY
        and not noisy_leads
        and not missing_or_incomplete
    )

    st.caption("Record reliability reflects signal and feature quality, not diagnostic confidence.")

    top_cols = st.columns(4)
    top_cols[0].metric("Overall signal quality", quality_label, border=True)
    top_cols[1].metric(
        "Overall reliability score",
        f"{score:.0%}" if score is not None else "Unavailable",
        border=True,
    )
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

    if score is not None:
        st.progress(score, text=f"Overall ECG reliability · {score:.0%}")
    st.caption(
        "The existing record score uses 30% mean lead reliability and 70% feature "
        "reliability. It describes signal/measurement reliability, not diagnostic "
        "confidence or disease probability."
    )

    if noisy_leads:
        st.caption("Leads below the quality threshold: " + ", ".join(noisy_leads))
    else:
        st.caption("No leads are below the quality threshold.")

    if missing_or_incomplete:
        st.caption("Incomplete leads: " + ", ".join(missing_or_incomplete))
    else:
        st.caption("No missing or incomplete leads.")

    plot_scores = pd.to_numeric(
        lead_table["Reliability score"].str.rstrip("%"),
        errors="coerce",
    )
    bar_colors = [
        "#a94b4b"
        if status == "Poor signal quality"
        else "#bd842c"
        if status == "Moderate"
        else "#3b6970"
        for status in lead_table["Signal quality"]
    ]
    lead_chart = go.Figure(
        go.Bar(
            x=lead_table["Lead"],
            y=plot_scores,
            marker_color=bar_colors,
            hovertemplate="%{x}<br>Reliability %{y:.1f}%<extra></extra>",
        )
    )
    lead_chart.update_layout(
        height=320,
        margin={"l": 25, "r": 20, "t": 10, "b": 35},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"color": "#29232A"},
        xaxis_title="Lead",
        yaxis_title="Reliability (%)",
        yaxis={"range": [0, 100]},
        showlegend=False,
    )
    st.plotly_chart(
        lead_chart,
        width="stretch",
        theme="streamlit",
        alt="Per-lead ECG reliability scores from 0 to 100 percent",
    )
    _render_lead_reliability(analysis)

def _render_clinical_summary(
    analysis: ECGAnalysis | None,
) -> None:
    img_proc: ECGImagePageProcessing | None = st.session_state.get("ecg_image_processing")
    if img_proc is not None:
        image_valid_lead_count = _render_image_clinical_summary(
            st.session_state.get("ecg_printed_report"),
            analysis,
        )
        _render_clinical_findings(
            analysis,
            show_detailed_guidance=True,
            waveform_valid_lead_count=image_valid_lead_count,
        )
        return

    _page_header(
        "Clinical summary",
        "Measured ECG values, overall signal quality, and record reliability.",
        ":material/health_and_safety:",
    )
    if analysis is None:
        _render_empty_analysis_state()
        _render_clinical_summary_metrics(None)
        _render_clinical_findings(None, show_detailed_guidance=True)
        return

    with st.container(border=True, key="risk_assessment_summary"):
        st.subheader(st.session_state.get("analysis_record_name", "ECG record"), anchor=False)
        st.caption(f"Analysis date: {_analysis_time_label()}")
        _render_clinical_summary_metrics(analysis)
    _render_clinical_findings(analysis, show_detailed_guidance=True)
    _render_hybrid_measurements(
        st.session_state.get("ecg_printed_report"),
        _waveform_measurements_from_analysis(analysis),
    )


def _frame_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def _build_research_report_payload(
    analysis: ECGAnalysis,
    record_name: str,
    record_metadata: Any,
    record_id: str | None = None,
    printed_report: PrintedECGReport | None = None,
) -> dict[str, Any]:
    resolved_record_id = record_id or Path(record_name).stem
    metadata = record_metadata if isinstance(record_metadata, dict) else {}
    summary_features = _summary_features(analysis)
    return {
        "report_type": "12-lead ECG research analysis",
        "research_only": True,
        "measurement_provenance": NATIVE_DIGITAL_PROVENANCE,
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
        "summary_features": summary_features,
        "hybrid_measurements": _hybrid_measurements_for_analysis(
            analysis,
            printed_report,
            summary_features,
        ),
        "record_reliability": _frame_records(analysis.record_reliability),
        "interval_measurements": _frame_records(analysis.intervals),
        "quality_by_lead": _frame_records(analysis.quality_report),
        "lead_reliability": _frame_records(analysis.lead_reliability),
        "image_reconstruction": metadata.get("image_reconstruction"),
    }


def _build_research_report(analysis: ECGAnalysis) -> bytes:
    report = _build_research_report_payload(
        analysis,
        str(st.session_state.get("analysis_record_name", "Unknown")),
        st.session_state.get("analysis_record_metadata", {}),
        str(st.session_state.get("analysis_record_id", Path(
            str(st.session_state.get("analysis_record_name", "ecg_analysis"))
        ).stem)),
        printed_report=st.session_state.get("ecg_printed_report"),
    )
    return serialize_research_report(report)


def _render_reports(analysis: ECGAnalysis | None) -> None:
    _page_header(
        "Reports",
        "Download PDF, CSV, JSON, or PNG reports for the analyzed ECG.",
        ":material/description:",
    )
    if analysis is None:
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
    report_bytes = _build_research_report(analysis)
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
    csv_bytes = build_csv_report(report_payload)
    actions_col, history_col = st.columns([1.8, 1], gap="large")
    with actions_col:
        with st.container(border=True):
            st.subheader("Available report files", anchor=False)
            st.caption(f"Current ECG · {st.session_state.get('analysis_record_name', 'Unknown')}")
            download_columns = st.columns(4, gap="small")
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
                "Download CSV data",
                data=csv_bytes,
                file_name=f"{report_name}_ecg_data.csv",
                mime="text/csv",
                icon=":material/table_view:",
                key="download_research_report_csv",
                width="stretch",
            )
            download_columns[2].download_button(
                "Download PNG summary",
                data=png_bytes,
                file_name=f"{report_name}_ecg_summary.png",
                mime="image/png",
                icon=":material/image:",
                key="download_research_report_png",
                width="stretch",
            )
            download_columns[3].download_button(
                "Download JSON data",
                data=report_bytes,
                file_name=f"{report_name}_ecg_data.json",
                mime="application/json",
                icon=":material/data_object:",
                key="download_research_report",
                width="stretch",
            )
            st.caption(
                "Reports include available measurements, signal quality, reliability, and "
                "waveform evidence. Missing values remain marked unavailable."
            )
    with history_col:
        with st.container(border=True):
            st.subheader("Report history", anchor=False)
            st.markdown(f"**Current session**\n\n{st.session_state.get('analysis_record_name', 'ECG record')}")
            st.caption("Earlier report history is not stored by this workspace.")

def render_dashboard() -> None:
    """Render the clinician-facing ECG review workspace."""
    _apply_dashboard_styles()
    page, _ = _render_sidebar()
    analysis: ECGAnalysis | None = st.session_state.get("ecg_analysis")

    if page == "Dashboard":
        _render_doctor_dashboard(analysis)
    elif page == "ECG Analysis":
        _render_ecg_analysis_page(analysis)
    elif page == "Signal Quality":
        _render_signal_quality(analysis)
    elif page == "Clinical Summary":
        _render_clinical_summary(analysis)
    elif page == "Reports":
        _render_reports(analysis)
    else:
        _render_doctor_dashboard(analysis)

    st.caption("Research prototype · not clinically validated.")
