"""Presentation components for the quality-aware ECG research dashboard."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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
from ui.risk_assessment import EMERGENCY_WARNING, build_risk_assessment
from ui.report_serialization import serialize_research_report
from ui.ecg_image_loader import (
    ECGImagePageProcessing,
    inspection_as_dict,
    load_ecg_image_document,
    process_ecg_image_page,
)
from ui.report_exports import build_pdf_report, build_png_summary, build_waveform_png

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
    "random_forest": "Random Forest",
}
EVALUATION_REPORTS = (
    ("Baseline XGBoost", "xgboost_report.json"),
    ("Reliability-guided XGBoost", "reliability_guided_report.json"),
    ("Reliability-guided XGBoost · full", "reliability_guided_full_report.json"),
    ("1D convolutional neural network", "cnn_training_report.json"),
)
NAVIGATION = (
    "Overview",
    "ECG Analysis",
    "ECG Viewer",
    "Feature Analysis",
    "Signal Quality",
    "Model Results",
    "Risk Assessment & Clinical Guidance",
    "Model Evaluation",
    "Reports",
)
MODEL_STATUS_KEYS = {
    "xgboost": "xgboost",
    "reliability_guided_xgboost": "reliability_guided_xgboost",
    "reliability_guided_xgboost_full": "reliability_guided_xgboost_full",
    "cnn": "cnn",
}


def _apply_dashboard_styles() -> None:
    """Apply restrained layout polish while leaving colors to Streamlit's theme."""
    st.html(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 86% 0%, rgba(32, 179, 177, 0.08), transparent 34%),
                var(--background-color);
        }
        [data-testid="stHeader"] {
            background: rgba(8, 19, 29, 0.72);
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(115, 163, 180, 0.16);
        }
        [class*="st-key-app_hero"] {
            border: 1px solid rgba(91, 164, 177, 0.28);
            border-radius: 18px;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.16);
            background: linear-gradient(118deg, rgba(17, 43, 55, 0.94), rgba(13, 30, 42, 0.94));
        }
        [class*="st-key-analysis_card"],
        [class*="st-key-dashboard_card"],
        [class*="st-key-output_card"] {
            border-radius: 14px;
        }
        div.stButton > button[kind="primary"] {
            box-shadow: 0 5px 16px rgba(36, 197, 187, 0.16);
            font-weight: 650;
        }
        </style>
        """
    )


def _page_header(title: str, subtitle: str, icon: str) -> None:
    with st.container(border=True, key="app_hero"):
        eyebrow_col, status_col = st.columns([3, 1], vertical_alignment="center")
        with eyebrow_col:
            st.caption("QUALITY-AWARE ECG  /  RESEARCH WORKSPACE")
            st.title(title, icon=icon, anchor=False)
            st.markdown(subtitle)
        with status_col:
            st.badge(
                "Research use only",
                icon=":material/science:",
                color="orange",
            )
            st.caption("Not for diagnosis or treatment")
    st.warning(EMERGENCY_WARNING, title="Emergency warning")


def _navigate_to_analysis() -> None:
    st.session_state["dashboard_navigation"] = "ECG Analysis"


def _model_artifact_status() -> dict[str, bool]:
    try:
        config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read model configuration: {type(exc).__name__}: {exc}")
        return {}

    models = config.get("models", {})
    deployment_dir = MODEL_CONFIG_PATH.parent
    status: dict[str, bool] = {}
    for model_key, config_key in MODEL_STATUS_KEYS.items():
        artifact = models.get(config_key, {}).get("artifact")
        status[model_key] = bool(
            artifact and (deployment_dir / artifact).resolve().is_file()
        )
    return status


def _render_sidebar() -> str:
    artifact_status = _model_artifact_status()
    with st.sidebar:
        st.markdown("## :material/ecg_heart: ECG research")
        st.caption("12-lead analysis · signal quality · saved-model inference")
        st.space("small")
        page = st.radio(
            "Workspace",
            options=NAVIGATION,
            key="dashboard_navigation",
            label_visibility="collapsed",
        )
        st.space("small")
        st.caption("**SYSTEM STATUS**")
        dataset_present = (
            (DEFAULT_PTBXL_DATASET_DIR / "ptbxl_database.csv").is_file()
            and (DEFAULT_PTBXL_DATASET_DIR / "records500").is_dir()
        )
        st.badge(
            "PTB-XL available" if dataset_present else "PTB-XL not found",
            icon=":material/database:",
            color="green" if dataset_present else "gray",
        )
        loaded_models = sum(artifact_status.values())
        st.caption(f"{loaded_models} of {len(MODEL_STATUS_KEYS)} saved model artifacts found")
        st.caption("Input contract · 500 Hz · 10 s · 12 leads · mV")
    return page


@st.cache_resource
def _model_bundle() -> ECGModelBundle:
    return ECGModelBundle()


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


def _summary_features(analysis: ECGAnalysis) -> dict[str, float | int | None]:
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

    return {
        "heart_rate_bpm": (
            60000.0 / float(np.mean(valid_rr)) if len(valid_rr) else None
        ),
        "pr_interval_ms": mean_or_none(valid_pr),
        "qrs_duration_ms": mean_or_none(valid_qrs),
        "qt_interval_ms": mean_or_none(valid_qt),
        "qtc_bazett_ms": mean_or_none(valid_qtc),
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
    enhanced_col.image(
        processing.enhanced_image,
        caption=f"Enhanced and oriented · {rotation_label}",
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
            "Calibration confidence",
            (
                f"{inspection.calibration_confidence:.0%}"
                if inspection.calibration_confirmed
                else "Not confirmed"
            ),
            border=True,
        )
        metrics[3].metric(
            "OCR-confirmed leads",
            f"{len(inspection.explicit_leads)} / 12",
            border=True,
        )

        cal_detail = (
            f"{inspection.paper_speed_mm_s:g} mm/s · {inspection.gain_mm_per_mv:g} mm/mV"
            if inspection.paper_speed_mm_s and inspection.gain_mm_per_mv
            else "Speed/gain not confirmed"
        )
        boundary_note = (
            "4-corner boundary warped"
            if inspection.boundary_corrected
            else "Original framing retained (no 4-corner warp)"
        )
        st.caption(
            f"Reconstruction status: {'Validated 5000 × 12 @ 500 Hz mV' if status_ready else 'Inference disabled'} · "
            f"{cal_detail} · {inspection.calibration_pulse_count} calibration pulse(s) · "
            f"OCR confidence {inspection.ocr_confidence:.0%} · Orientation score {inspection.orientation_score:.2f} · "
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
            f"square · {inspection.pixels_per_mm or 'Not established'} px/mm"
        )
        if inspection.grid_distortion_fraction is not None:
            grid_caption += (
                f" · grid confidence {inspection.grid_confidence:.0%} · "
                f"distortion {inspection.grid_distortion_fraction:.1%}"
            )
        st.caption(grid_caption)
        if reconstruction.confidence is not None:
            st.caption(
                "Overall reconstruction evidence score: "
                f"{reconstruction.confidence:.0%} "
                "(minimum OCR, grid, calibration, and trace-coverage evidence; not a probability)."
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
                "Duration (s)": round(duration, 2) if duration is not None else None,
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
        available_leads = [
            lead for lead in MODEL_LEADS if lead in reconstruction.lead_waveforms
        ]
        selected_lead = st.selectbox(
            "Preview digitized lead",
            available_leads,
            key=f"ecg_image_lead_{digest[:12]}_{page_number}",
        )
        waveform = reconstruction.lead_waveforms[selected_lead]
        waveform_figure = go.Figure(
            go.Scatter(
                x=np.arange(len(waveform)) / 500.0,
                y=waveform,
                mode="lines",
                line={"color": "#2dd4bf", "width": 1.4},
            )
        )
        waveform_figure.update_layout(
            height=280,
            margin={"l": 8, "r": 8, "t": 8, "b": 8},
            xaxis_title="Time (s)",
            yaxis_title="Voltage (mV)",
            template="plotly_dark",
        )
        st.plotly_chart(
            waveform_figure,
            alt=(
                f"Digitized waveform for lead {selected_lead}"
                if reconstruction.signal is not None
                else (
                    f"Partial digitized waveform for lead {selected_lead}; "
                    "not passed to model inference"
                )
            ),
            width="stretch",
        )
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


def _render_analysis_input() -> None:
    st.subheader("Choose an ECG source", anchor=False)
    st.caption(
        "Use an uploaded 10-second ECG, a processed local record, or one "
        "PTB-XL waveform loaded only when selected."
    )
    source_mode = st.segmented_control(
        "Input source",
        options=("Upload ECG", "Local processed NPZ", "PTB-XL record"),
        default="Upload ECG",
        key="ecg_input_source",
        width="stretch",
    )
    if source_mode is None:
        source_mode = "Upload ECG"

    uploaded_file = None
    selected_path: Path | None = None
    selected_ptbxl_row: pd.Series | None = None
    loaded_ptbxl_record: dict[str, Any] | None = None
    csv_sampling_rate = 500.0
    input_ready = False
    source_name = ""
    source_key: str | None = None
    image_inspection_data: dict[str, Any] | None = None
    image_reconstruction = None

    with st.container(border=True, key="analysis_card"):
        if source_mode == "Upload ECG":
            uploaded_file = st.file_uploader(
                "Upload an ECG file or scanned report",
                type=["npz", "csv", "png", "jpg", "jpeg", "pdf"],
                help=(
                    "NPZ files must include raw_signal, fs, lead_names and mV units. "
                    "CSV files need 5000 rows, one column per standard lead, and a "
                    "sampling-rate value. PNG/JPG/JPEG/PDF pages are orientation-corrected, "
                    "inspected for OCR/grid/calibration evidence, and digitized only when "
                    "the full model input contract can be validated."
                ),
                key="ecg_upload",
            )
            if uploaded_file is not None:
                source_name = uploaded_file.name
                suffix = Path(source_name).suffix.lower()
                if suffix == ".csv":
                    csv_sampling_rate = st.number_input(
                        "CSV sampling rate (Hz)",
                        min_value=1.0,
                        value=500.0,
                        step=1.0,
                        key="uploaded_csv_sampling_rate",
                    )
                file_contents = uploaded_file.getvalue()
                digest = hashlib.sha256(file_contents).hexdigest()
                source_key = (
                    f"upload:{source_name}:{digest}:{csv_sampling_rate}"
                )
                if suffix in {".png", ".jpg", ".jpeg", ".pdf"}:
                    try:
                        image_document = load_ecg_image_document(file_contents, source_name)
                    except ValueError as exc:
                        st.error(f"Could not preview ECG document: {exc}")
                    else:
                        if len(image_document.pages) > 1:
                            selected_page_number = st.selectbox(
                                "PDF page",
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
                        source_key = (
                            f"upload:{source_name}:{digest}:page-{image_page.page_number}"
                        )
                        processing_key = f"{digest}:page-{image_page.page_number}"
                        if (
                            st.session_state.get("ecg_image_processing_key")
                            == processing_key
                        ):
                            processing = st.session_state["ecg_image_processing"]
                        else:
                            try:
                                with st.spinner(
                                    "Correcting orientation and checking ECG image evidence…"
                                ):
                                    processing = process_ecg_image_page(image_page)
                            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                                st.error(
                                    "ECG image processing failed: "
                                    f"{type(exc).__name__}: {exc}"
                                )
                                processing = None
                            if processing is not None:
                                st.session_state["ecg_image_processing_key"] = processing_key
                                st.session_state["ecg_image_processing"] = processing

                        if processing is not None:
                            image_reconstruction = processing.reconstruction
                            image_inspection_data, input_ready = (
                                _render_image_processing_results(
                                    processing,
                                    digest=digest,
                                    page_number=image_page.page_number,
                                    original_image=image_page.image,
                                )
                            )
                        else:
                            st.image(
                                image_page.image,
                                caption=f"Original upload · page {image_page.page_number}",
                                alt="Original uploaded ECG page",
                                width="stretch",
                            )
                else:
                    input_ready = suffix in {".npz", ".csv"}
            else:
                st.caption(
                    "Accepted file types: NPZ (digital signal), CSV (labeled samples), "
                    "PNG/JPG/JPEG (ECG image), and PDF (single- or multi-page document). "
                    "Images/PDFs are digitized only when their calibration, leads, duration, "
                    "units, and waveform coverage satisfy the model input contract."
                )

        elif source_mode == "Local processed NPZ":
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
                source_name = selected_path.name
                stat = selected_path.stat()
                source_key = f"local:{selected_path}:{stat.st_size}:{stat.st_mtime_ns}"
                input_ready = True

        else:
            try:
                metadata = _ptbxl_metadata(str(DEFAULT_PTBXL_DATASET_DIR))
            except (FileNotFoundError, OSError, ValueError) as exc:
                st.error(
                    f"PTB-XL metadata is unavailable: {type(exc).__name__}: {exc}"
                )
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
                    selected_ptbxl_row = matches.loc[
                        matches["ecg_id"].eq(selected_ecg_id)
                    ].iloc[0]
                    loaded = st.session_state.get("ptbxl_loaded_record")
                    if (
                        loaded is not None
                        and loaded["filename_hr"] != str(selected_ptbxl_row["filename_hr"])
                    ):
                        st.session_state.pop("ptbxl_loaded_record", None)
                        loaded = None

                    metadata_values = [
                        (key, value)
                        for key, value in selected_ptbxl_row.items()
                        if pd.notna(value)
                    ]
                    summary_fields = [
                        (key, value)
                        for key, value in metadata_values
                        if key
                        in {
                            "ecg_id",
                            "patient_id",
                            "age",
                            "sex",
                            "recording_date",
                            "filename_hr",
                            "strat_fold",
                        }
                    ]
                    st.dataframe(
                        pd.DataFrame(
                            {
                                "Metadata": [key for key, _ in summary_fields],
                                "Value": [str(value) for _, value in summary_fields],
                            }
                        ),
                        hide_index=True,
                        width="stretch",
                        alt="Selected PTB-XL record metadata",
                    )
                    with st.expander("All available record metadata"):
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Metadata": [key for key, _ in metadata_values],
                                    "Value": [str(value) for _, value in metadata_values],
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                            alt="All metadata fields for the selected PTB-XL record",
                        )

                    if loaded is None:
                        if st.button(
                            "Load selected waveform",
                            key="load_selected_ptbxl_record",
                            icon=":material/download:",
                            width="stretch",
                        ):
                            with st.spinner("Reading the selected WFDB record…"):
                                try:
                                    signal, fs, lead_names, units = load_ptbxl_record(
                                        str(selected_ptbxl_row["filename_hr"]),
                                        dataset_dir=DEFAULT_PTBXL_DATASET_DIR,
                                    )
                                except (
                                    FileNotFoundError,
                                    OSError,
                                    RuntimeError,
                                    ValueError,
                                ) as exc:
                                    st.error(
                                        f"Could not load ECG: {type(exc).__name__}: {exc}"
                                    )
                                else:
                                    loaded = {
                                        "ecg_id": int(selected_ecg_id),
                                        "filename_hr": str(
                                            selected_ptbxl_row["filename_hr"]
                                        ),
                                        "signal": signal,
                                        "sampling_rate": fs,
                                        "lead_names": lead_names,
                                        "units": units,
                                    }
                                    st.session_state["ptbxl_loaded_record"] = loaded
                    if loaded is not None:
                        st.success(
                            f"Loaded ECG {loaded['ecg_id']:05d} · "
                            f"{loaded['signal'].shape[0]} samples × "
                            f"{loaded['signal'].shape[1]} leads · "
                            f"{loaded['sampling_rate']:g} Hz"
                        )
                        st.caption(
                            "WFDB channels: "
                            + ", ".join(loaded["lead_names"])
                            + " · units: "
                            + ", ".join(loaded["units"])
                        )
                        loaded_ptbxl_record = loaded
                        source_name = f"PTB-XL ECG {loaded['ecg_id']:05d}"
                        source_key = f"ptbxl:{loaded['filename_hr']}"
                        input_ready = True

        st.caption(
            "Digital model input contract: 5000 samples · 500 Hz · 12 standard leads · "
            "physical mV. No such values are assumed for image uploads."
        )

    if st.button(
        "Analyze ECG",
        type="primary",
        icon=":material/monitor_heart:",
        width="stretch",
        key="run_ecg_analysis",
        disabled=not input_ready,
    ):
        try:
            with st.spinner(
                "Validating waveform, extracting features, scoring signal quality, "
                "and running the saved models…"
            ):
                if source_mode == "PTB-XL record":
                    if loaded_ptbxl_record is None or selected_ptbxl_row is None:
                        raise ValueError("Load a PTB-XL waveform before analysis.")
                    signal = loaded_ptbxl_record["signal"]
                    sampling_rate = float(loaded_ptbxl_record["sampling_rate"])
                    lead_names = loaded_ptbxl_record["lead_names"]
                    units = loaded_ptbxl_record["units"]
                    non_mv_units = [
                        unit
                        for unit in units
                        if unit.strip().lower()
                        not in {"mv", "millivolt", "millivolts"}
                    ]
                    if non_mv_units:
                        raise ValueError(
                            "The analysis input contract requires physical mV; "
                            f"WFDB reported {sorted(set(non_mv_units))}. "
                            "No unit conversion is applied."
                        )
                    record_id = str(loaded_ptbxl_record["ecg_id"])
                    record_metadata = {
                        **selected_ptbxl_row.to_dict(),
                        "source": "PTB-XL record",
                    }
                else:
                    if source_mode == "Upload ECG":
                        if uploaded_file is None:
                            raise ValueError("Choose an ECG file before analysis.")
                        if Path(uploaded_file.name).suffix.lower() in {
                            ".png",
                            ".jpg",
                            ".jpeg",
                            ".pdf",
                        }:
                            if (
                                image_reconstruction is None
                                or image_reconstruction.signal is None
                            ):
                                raise ValueError(
                                    "Image reconstruction did not satisfy the model input contract."
                                )
                            signal = image_reconstruction.signal
                            sampling_rate = 500.0
                            lead_names = MODEL_LEADS
                        else:
                            signal, sampling_rate, lead_names = load_uploaded_ecg(
                                uploaded_file.getvalue(),
                                uploaded_file.name,
                                sampling_rate_hz=(
                                    csv_sampling_rate
                                    if Path(uploaded_file.name).suffix.lower() == ".csv"
                                    else None
                                ),
                            )
                        record_id = Path(uploaded_file.name).stem
                    else:
                        if selected_path is None:
                            raise ValueError("Choose a processed ECG record before analysis.")
                        signal, sampling_rate, lead_names = load_uploaded_ecg(
                            selected_path.read_bytes(),
                            selected_path.name,
                        )
                        record_id = selected_path.stem
                    source_name = (
                        uploaded_file.name
                        if source_mode == "Upload ECG" and uploaded_file is not None
                        else selected_path.name
                        if selected_path is not None
                        else source_name
                    )
                    record_metadata = {"source": source_mode, "filename": source_name}
                    if image_inspection_data is not None:
                        record_metadata["image_reconstruction"] = image_inspection_data

                analysis = analyze_ecg_signal(
                    signal,
                    sampling_rate,
                    lead_names,
                    record_id=record_id,
                )
                predictions = _model_bundle().predict_all(
                    analysis.model_features,
                    analysis.raw_signal,
                    analysis.sampling_rate,
                    reliability_score=analysis.reliability_score,
                )
        except (
            ImportError,
            FileNotFoundError,
            KeyError,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            st.error(f"ECG analysis failed: {type(exc).__name__}: {exc}")
        else:
            st.session_state["ecg_analysis"] = analysis
            st.session_state["ecg_predictions"] = predictions
            st.session_state["analysis_record_name"] = source_name
            st.session_state["analysis_record_id"] = record_id
            st.session_state["analysis_source_key"] = source_key
            st.session_state["analysis_record_metadata"] = record_metadata
            st.success("Analysis complete. Results are available in the workspace pages.")

    analysis = st.session_state.get("ecg_analysis")
    predictions = st.session_state.get("ecg_predictions")
    if analysis is not None and predictions is not None:
        if (
            source_key is not None
            and st.session_state.get("analysis_source_key") != source_key
        ):
            st.info(
                f"Current results are for **{st.session_state.get('analysis_record_name', 'the previous record')}**. "
                "Run analysis above to replace them with the selected input."
            )
        st.subheader("Current analysis", anchor=False)
        st.caption(
            f"Record: `{st.session_state.get('analysis_record_name', 'Unknown')}` · "
            f"{analysis.raw_signal.shape[0]} samples · "
            f"{analysis.sampling_rate:g} Hz · "
            f"{analysis.raw_signal.shape[0] / analysis.sampling_rate:.1f} seconds"
        )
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
        st.metric(
            "Record reliability",
            f"{analysis.reliability_score:.2f} / 1.00",
            border=True,
        )
    else:
        st.info("Select an input above and run analysis to populate this workspace.")


def _render_overview(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> None:
    _page_header(
        "Research overview",
        "A clear workspace for waveform-derived ECG features, measured signal reliability, "
        "and saved-model outputs.",
        ":material/dashboard:",
    )
    artifact_status = _model_artifact_status()
    dataset_present = (
        (DEFAULT_PTBXL_DATASET_DIR / "ptbxl_database.csv").is_file()
        and (DEFAULT_PTBXL_DATASET_DIR / "records500").is_dir()
    )
    available_models = sum(artifact_status.values())
    analyzed_name = st.session_state.get("analysis_record_name")
    st.space("small")
    with st.grid(4, min_column_width=190, gap="small"):
        st.metric(
            "PTB-XL dataset",
            "Available" if dataset_present else "Not found",
            border=True,
        )
        st.metric(
            "Saved model artifacts",
            f"{available_models} / {len(MODEL_STATUS_KEYS)}",
            border=True,
        )
        st.metric(
            "Analysis state",
            "Ready" if analysis is not None and predictions is not None else "Not run",
            border=True,
        )
        st.metric("Current record", analyzed_name or "None", border=True)

    if analysis is None or predictions is None:
        st.info(
            "No ECG has been analyzed in this session. Start with a file upload, "
            "a local processed record, or a selected PTB-XL waveform."
        )
        st.button(
            "Open ECG analysis",
            type="primary",
            icon=":material/arrow_forward:",
            on_click=_navigate_to_analysis,
        )
    else:
        st.subheader("Current record", anchor=False)
        st.caption(
            f"{analysis.raw_signal.shape[0]} samples at "
            f"{analysis.sampling_rate:g} Hz · {len(analysis.lead_names)} leads · "
            f"{analysis.raw_signal.shape[0] / analysis.sampling_rate:.1f} s"
        )
        _render_metric_cards(
            _summary_features(analysis),
            (
                ("Heart rate", "heart_rate_bpm", "bpm"),
                ("PR interval", "pr_interval_ms", "ms"),
                ("QRS duration", "qrs_duration_ms", "ms"),
                ("QTc · Bazett", "qtc_bazett_ms", "ms"),
            ),
        )
        st.metric(
            "Signal reliability",
            f"{analysis.reliability_score:.2f} / 1.00",
            border=True,
        )

    st.subheader("Model and dataset status", anchor=False)
    status_rows = [
        {
            "Model": MODEL_LABELS[name],
            "Saved artifact": "Available" if available else "Unavailable",
            "Current output": (
                "Available"
                if predictions is not None and name in predictions
                else "Not run"
            ),
        }
        for name, available in artifact_status.items()
    ]
    st.dataframe(
        pd.DataFrame(status_rows),
        hide_index=True,
        width="stretch",
        alt="Presence of the four saved model artifacts and current outputs",
    )
    st.caption(
        "Dataset status checks for local PTB-XL metadata and records500 files; "
        "waveforms are read only when requested. All model outputs are research-only."
    )


def _render_ecg_viewer(analysis: ECGAnalysis | None) -> None:
    _page_header(
        "ECG viewer",
        "Inspect every standard lead with synchronized time axes and a restrained "
        "ECG-paper grid.",
        ":material/monitor_heart:",
    )
    if analysis is None:
        _render_empty_analysis_state()
        return

    mode = st.segmented_control(
        "Signal",
        ("Raw", "Filtered"),
        default="Raw",
        key="viewer_signal_mode",
    )
    visible_leads = st.multiselect(
        "Visible leads",
        options=list(analysis.lead_names),
        default=list(analysis.lead_names),
        key="viewer_visible_leads",
    )
    window_seconds = st.select_slider(
        "Displayed time window",
        options=(2, 4, 6, 8, 10),
        value=10,
        format_func=lambda value: f"{value} s",
        key="viewer_time_window",
    )
    data = analysis.raw_signal if mode != "Filtered" else analysis.filtered_signal
    time_axis = np.arange(data.shape[0], dtype=np.float64) / analysis.sampling_rate
    figure = make_subplots(
        rows=6,
        cols=2,
        shared_xaxes="columns",
        vertical_spacing=0.075,
        horizontal_spacing=0.12,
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
                    line={"color": "#45d6ce", "width": 1.1},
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
            gridcolor="rgba(104, 173, 180, 0.22)",
            minor={
                "dtick": 0.04,
                "showgrid": True,
                "gridcolor": "rgba(228, 129, 147, 0.10)",
            },
            zeroline=False,
            tickfont={"color": "#b7cbd2", "size": 9},
            row=row,
            col=column,
        )
        figure.update_yaxes(
            title_text="mV",
            dtick=0.5,
            showgrid=True,
            gridcolor="rgba(104, 173, 180, 0.22)",
            minor={
                "dtick": 0.1,
                "showgrid": True,
                "gridcolor": "rgba(228, 129, 147, 0.10)",
            },
            zeroline=False,
            tickfont={"color": "#b7cbd2", "size": 9},
            row=row,
            col=column,
        )
    figure.update_layout(
        height=900,
        margin={"l": 35, "r": 30, "t": 42, "b": 35},
        showlegend=False,
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(6, 20, 29, 0.45)",
        font={"color": "#e6f0f3"},
    )
    st.plotly_chart(
        figure,
        width="stretch",
        theme="streamlit",
        alt=f"{mode.lower()} ECG waveforms for the selected standard leads",
    )
    st.caption(
        f"Displayed {len(visible_leads)} of 12 standard leads · "
        f"{analysis.sampling_rate:g} samples/s · amplitude in physical mV."
    )


def _render_empty_analysis_state() -> None:
    st.info("Analyze an ECG first. No example waveform or placeholder output is shown.")
    st.button(
        "Go to ECG analysis",
        type="primary",
        icon=":material/arrow_forward:",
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
            marker_color="#43c9c4",
            hovertemplate=f"%{{x}}<br>%{{y:.4g}} {unit}<extra></extra>",
        )
    )
    chart.update_layout(
        height=330,
        margin={"l": 20, "r": 20, "t": 15, "b": 35},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"color": "#e6f0f3"},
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
        "Inspect the measured lead-level quality and feature-level reliability "
        "that accompany this record.",
        ":material/verified_user:",
    )
    if analysis is None:
        _render_empty_analysis_state()
        return

    st.metric(
        "Overall record reliability",
        f"{analysis.reliability_score:.2f} / 1.00",
        border=True,
    )
    st.caption(
        "Heuristic engineering score (not a clinical measure): 0.30 × mean lead "
        "reliability + 0.70 × feature composite. The feature composite weights "
        "per-lead features 0.40, HRV 0.20, and interval features 0.40."
    )
    lead_scores = analysis.lead_reliability
    lead_chart = go.Figure(
        go.Bar(
            x=lead_scores["lead"],
            y=lead_scores["normalized_lead_reliability_score"],
            marker_color="#43c9c4",
            hovertemplate="%{x}<br>Reliability %{y:.3f}<extra></extra>",
        )
    )
    lead_chart.update_layout(
        height=340,
        margin={"l": 25, "r": 20, "t": 10, "b": 35},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"color": "#e6f0f3"},
        xaxis_title="Lead",
        yaxis_title="Normalized reliability",
        yaxis={"range": [0, 1]},
        showlegend=False,
    )
    st.plotly_chart(
        lead_chart,
        width="stretch",
        theme="streamlit",
        alt="Normalized signal reliability by ECG lead",
    )
    st.subheader("Signal quality indices", anchor=False)
    st.dataframe(
        analysis.quality_report,
        hide_index=True,
        width="stretch",
        alt="Signal quality indices measured for each ECG lead",
    )
    st.subheader("Lead reliability", anchor=False)
    st.dataframe(
        lead_scores,
        hide_index=True,
        width="stretch",
        alt="Lead-level signal quality and reliability measurements",
    )
    st.subheader("Feature reliability", anchor=False)
    feature_reliability = analysis.feature_reliability
    if "feature_group" in feature_reliability.columns:
        groups = ["All groups"] + sorted(
            feature_reliability["feature_group"].dropna().astype(str).unique()
        )
        selected_group = st.selectbox(
            "Feature group",
            options=groups,
            key="feature_reliability_group",
        )
        if selected_group != "All groups":
            feature_reliability = feature_reliability.loc[
                feature_reliability["feature_group"].astype(str).eq(selected_group)
            ]
    st.dataframe(
        feature_reliability,
        hide_index=True,
        width="stretch",
        alt="Per-feature reliability values and source availability",
        column_config={
            "feature_reliability_score": st.column_config.ProgressColumn(
                "Feature reliability",
                min_value=0.0,
                max_value=1.0,
                format="%.3f",
            )
        },
    )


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
    st.caption(
        f"Signal-derived reliability supplied to the reliability-guided models: "
        f"{analysis.reliability_score:.3f}."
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


def _render_risk_assessment(
    analysis: ECGAnalysis | None,
    predictions: dict[str, Any] | None,
) -> None:
    _page_header(
        "Risk assessment & clinical guidance",
        "A cautious research workflow summary of the actual saved-model outputs "
        "and measured signal reliability.",
        ":material/health_and_safety:",
    )
    assessment = _assessment_for_analysis(analysis, predictions)
    category_colors = {
        "Low": "blue",
        "Moderate": "orange",
        "High": "red",
        "Inconclusive": "gray",
    }

    with st.container(border=True, key="risk_assessment_summary"):
        status_column, reliability_column, review_column = st.columns(
            3,
            vertical_alignment="center",
        )
        with status_column:
            st.badge(
                f"{assessment['category']} research flag",
                icon=":material/assessment:",
                color=category_colors[assessment["category"]],
            )
            st.metric(
                "Research follow-up category",
                assessment["category"],
                border=True,
            )
        with reliability_column:
            record_score = assessment["reliability"]["record_score"]
            score_display = (
                f"{record_score:.3f}" if record_score is not None else "Unavailable"
            )
            st.metric(
                "Overall signal reliability",
                score_display,
                border=True,
            )
            st.caption(
                "Engineering reliability score (0–1), not clinical risk and not "
                "a patient-risk percentage."
            )
        with review_column:
            st.metric(
                "Further medical review",
                (
                    "Recommended"
                    if assessment["medical_review_recommended"]
                    else "Not flagged"
                ),
                border=True,
            )
        st.markdown(assessment["decision_reason"])
        st.markdown(f"**Follow-up:** {assessment['follow_up_guidance']}")
        st.caption(assessment["rules_note"])

    st.subheader("Research workflow categories", anchor=False)
    st.dataframe(
        pd.DataFrame(
            [
                {"Category": name, "Non-validated research meaning": meaning}
                for name, meaning in assessment["category_definitions"].items()
            ]
        ),
        hide_index=True,
        width="stretch",
        alt="Definitions of the four non-validated research workflow categories",
    )

    if assessment["category"] == "Low":
        st.info(
            "Low means no evaluated abnormal superclass crossed the supplied "
            "model-specific thresholds with complete, agreeing outputs. It does "
            "not rule out disease or override symptoms."
        )
    elif assessment["category"] == "High":
        st.warning(
            "A high research flag is not an emergency determination or a "
            "confirmed condition. Prompt clinical assessment is recommended.",
            title="Prompt clinical assessment",
        )
    elif assessment["category"] == "Moderate":
        st.warning(
            "Possible abnormality or model disagreement: clinician review is "
            "recommended.",
            title="Clinician review recommended",
        )
    else:
        st.warning(
            "This assessment is inconclusive. Do not interpret it as reassurance.",
            title="Inconclusive research result",
        )

    if analysis is None:
        st.info("Analyze an ECG to populate model evidence and lead reliability.")

    reliability = assessment["reliability"]
    st.subheader("Lead-level quality warnings", anchor=False)
    if reliability["lead_scores"]:
        lead_frame = pd.DataFrame(reliability["lead_scores"]).rename(
            columns={
                "score": "Lead reliability score",
                "below_engineering_caution_boundary": "Below 0.50 engineering boundary",
            }
        )
        st.dataframe(
            lead_frame,
            hide_index=True,
            width="stretch",
            alt="Measured reliability scores and engineering caution flags for each lead",
            column_config={
                "Lead reliability score": st.column_config.ProgressColumn(
                    "Lead reliability score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                )
            },
        )
    if reliability["low_quality_leads"]:
        st.warning(
            "Below-boundary lead scores: "
            + ", ".join(reliability["low_quality_leads"])
            + ". The 0.50 boundary is an engineering caution value, not a "
            "clinical signal-quality standard."
        )
    elif reliability["reasons_insufficient"]:
        st.warning(" ".join(reliability["reasons_insufficient"]))
    elif reliability["lead_scores"]:
        st.caption(
            "No lead fell below the existing 0.50 engineering caution boundary. "
            "This boundary is not clinically validated."
        )

    st.subheader("Detected possible ECG patterns", anchor=False)
    if not assessment["detected_patterns"]:
        if assessment["model_outputs_complete"]:
            st.info(
                "No evaluated abnormal PTB-XL diagnostic superclass was "
                "threshold-positive in the complete model outputs."
            )
        elif any(
            status["available"] for status in assessment["model_status"]
        ):
            st.info(
                "No abnormal superclass was flagged by the available outputs. "
                "Other model outputs are missing or invalid, so this is not a "
                "negative or reassuring result."
            )
        else:
            st.info(
                "Pattern assessment is unavailable until an ECG has been analyzed "
                "and model outputs are available."
            )
    for pattern in assessment["detected_patterns"]:
        with st.container(border=True, key=f"risk_pattern_{pattern['class_code']}"):
            st.subheader(pattern["title"], anchor=False)
            st.badge(
                f"{pattern['supporting_model_count']} of "
                f"{pattern['valid_model_count']} available models flagged",
                icon=":material/biotech:",
                color="orange",
            )
            st.markdown("**What this broad ECG pattern may indicate**")
            st.write(pattern["may_indicate"])
            st.markdown("**Why the model flagged it**")
            st.write(
                "One or more actual model class decisions crossed that model's "
                "own saved threshold. The table shows each score and threshold; "
                "scores are uncalibrated model outputs, not patient-risk estimates."
            )
            pattern_evidence = pd.DataFrame(pattern["evidence"]).rename(
                columns={
                    "model": "Model",
                    "score": "Model score",
                    "saved_threshold": "Saved threshold",
                    "status": "Threshold decision",
                }
            )
            pattern_evidence["Model"] = pattern_evidence["Model"].map(
                lambda name: MODEL_LABELS.get(name, name)
            )
            pattern_evidence = pattern_evidence[
                ["Model", "Model score", "Saved threshold", "Threshold decision"]
            ]
            st.dataframe(
                pattern_evidence,
                hide_index=True,
                width="stretch",
                alt=f"Actual saved model scores and thresholds for the {pattern['class_code']} pattern",
                column_config={
                    "Model score": st.column_config.NumberColumn(format="%.3f"),
                    "Saved threshold": st.column_config.NumberColumn(format="%.3f"),
                },
            )
            st.markdown("**What to do next**")
            st.write(pattern["next_step"])
            st.markdown("**Assessments a healthcare professional may consider**")
            st.write(pattern["clinician_assessments"])

    normal_guidance = assessment["normal_class_guidance"]
    if normal_guidance is not None:
        with st.container(border=True, key="risk_normal_pattern"):
            st.subheader(normal_guidance["title"], anchor=False)
            supporting_names = [
                MODEL_LABELS.get(name, name)
                for name in normal_guidance["supporting_models"]
            ]
            st.caption("Positive model outputs: " + ", ".join(supporting_names))
            st.markdown("**What this pattern may indicate**")
            st.write(normal_guidance["may_indicate"])
            st.markdown("**Why the model flagged it**")
            st.write(
                "Each positive NORM decision is based on that model's own saved "
                "threshold. These uncalibrated scores are not patient-risk estimates."
            )
            normal_evidence = pd.DataFrame(normal_guidance["evidence"]).rename(
                columns={
                    "model": "Model",
                    "score": "Model score",
                    "saved_threshold": "Saved threshold",
                    "status": "Threshold decision",
                }
            )
            normal_evidence["Model"] = normal_evidence["Model"].map(
                lambda name: MODEL_LABELS.get(name, name)
            )
            normal_evidence = normal_evidence[
                ["Model", "Model score", "Saved threshold", "Threshold decision"]
            ]
            st.dataframe(
                normal_evidence,
                hide_index=True,
                width="stretch",
                alt="Actual saved model scores and thresholds for the NORM superclass",
                column_config={
                    "Model score": st.column_config.NumberColumn(format="%.3f"),
                    "Saved threshold": st.column_config.NumberColumn(format="%.3f"),
                },
            )
            st.markdown("**What to do next**")
            st.write(normal_guidance["next_step"])
            st.markdown("**Clinical assessment context**")
            st.write(normal_guidance["clinician_assessments"])

    if assessment["missing_models"] or assessment["invalid_models"]:
        st.subheader("Model output availability", anchor=False)
        status_frame = pd.DataFrame(assessment["model_status"])
        status_frame["model"] = status_frame["model"].map(
            lambda name: MODEL_LABELS.get(name, name)
        )
        st.dataframe(
            status_frame.rename(
                columns={
                    "model": "Model",
                    "available": "Output available",
                    "reason": "Status",
                }
            ),
            hide_index=True,
            width="stretch",
            alt="Availability and validation status of the four expected model outputs",
        )

    with st.expander("Full model-by-class evidence"):
        evidence = pd.DataFrame(assessment["model_evidence"]).rename(
            columns={
                "model": "Model",
                "class_code": "PTB-XL superclass",
                "score": "Model score",
                "saved_threshold": "Saved threshold",
                "status": "Threshold decision",
            }
        )
        if not evidence.empty:
            evidence["Model"] = evidence["Model"].map(
                lambda name: MODEL_LABELS.get(name, name)
            )
            st.dataframe(
                evidence,
                hide_index=True,
                width="stretch",
                alt="Actual per-model class scores, saved thresholds, and threshold decisions",
                column_config={
                    "Model score": st.column_config.NumberColumn(format="%.3f"),
                    "Saved threshold": st.column_config.NumberColumn(format="%.3f"),
                },
            )
        st.caption(
            "Only the PTB-XL superclass outputs supported by the saved models are "
            "mapped. Specific SCP-code subtypes and confirmed diagnoses are not available."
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
                marker_color="#43c9c4",
                hovertemplate="%{x}<br>%{y:.4f}<extra></extra>",
            )
        )
        chart.update_layout(
            height=390,
            margin={"l": 20, "r": 20, "t": 15, "b": 80},
            paper_bgcolor="rgba(0, 0, 0, 0)",
            plot_bgcolor="rgba(0, 0, 0, 0)",
            font={"color": "#e6f0f3"},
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
        "report_type": "Quality-Aware ECG research analysis",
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
) -> None:
    _page_header(
        "Research reports",
        "Download the current record’s analysis outputs and the existing saved "
        "evaluation data for audit and further research.",
        ":material/description:",
    )
    if analysis is None or predictions is None:
        _render_empty_analysis_state()
        return

    st.caption(
        f"Report record: `{st.session_state.get('analysis_record_name', 'Unknown')}`"
    )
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
    pdf_bytes = build_pdf_report(
        report_payload,
        waveform_png=build_waveform_png(
            analysis.raw_signal,
            analysis.lead_names,
            analysis.sampling_rate,
        ),
    )
    png_bytes = build_png_summary(report_payload)
    download_columns = st.columns(3, gap="small")
    download_columns[0].download_button(
        "Download PDF report",
        data=pdf_bytes,
        file_name=f"{report_name}_research_report.pdf",
        mime="application/pdf",
        type="primary",
        icon=":material/picture_as_pdf:",
        key="download_research_report_pdf",
        width="stretch",
    )
    download_columns[1].download_button(
        "Download PNG summary",
        data=png_bytes,
        file_name=f"{report_name}_research_summary.png",
        mime="image/png",
        icon=":material/image:",
        key="download_research_report_png",
        width="stretch",
    )
    download_columns[2].download_button(
        "Download JSON research data",
        data=report_bytes,
        file_name=f"{report_name}_research_data.json",
        mime="application/json",
        icon=":material/data_object:",
        key="download_research_report",
        width="stretch",
    )
    st.caption(
        "The report includes the measured analysis tables, actual model outputs, "
        "the research-only assessment, signal waveform (PDF), and saved evaluation "
        "metrics. Missing numerical values are represented as Not available."
    )

    exports = (
        ("Interval measurements", analysis.intervals, "intervals"),
        ("Lead quality", analysis.quality_report, "lead_quality"),
        ("Lead reliability", analysis.lead_reliability, "lead_reliability"),
        ("Feature reliability", analysis.feature_reliability, "feature_reliability"),
        ("Model feature row", analysis.model_features, "model_features"),
    )
    st.subheader("CSV exports", anchor=False)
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

    st.subheader("Saved evaluation report summary", anchor=False)
    evaluation_rows, missing_reports = _saved_evaluation_reports(str(REPORTS_DIR))
    if evaluation_rows:
        st.dataframe(
            pd.DataFrame(evaluation_rows),
            hide_index=True,
            width="stretch",
            alt="Saved test metrics included in the unified research report",
        )
    if missing_reports:
        st.warning("Evaluation report files not found: " + ", ".join(missing_reports))


def render_dashboard() -> None:
    """Render the active application using the existing analysis and model pipeline."""
    _apply_dashboard_styles()
    page = _render_sidebar()
    analysis: ECGAnalysis | None = st.session_state.get("ecg_analysis")
    predictions: dict[str, Any] | None = st.session_state.get("ecg_predictions")

    if page == "Overview":
        _render_overview(analysis, predictions)
    elif page == "ECG Analysis":
        _page_header(
            "ECG analysis",
            "Load a local recording and run the existing validation, feature, "
            "reliability, and model inference pipeline.",
            ":material/monitor_heart:",
        )
        _render_analysis_input()
    elif page == "ECG Viewer":
        _render_ecg_viewer(analysis)
    elif page == "Feature Analysis":
        _render_feature_analysis(analysis)
    elif page == "Signal Quality":
        _render_signal_quality(analysis)
    elif page == "Model Results":
        _render_model_results(analysis, predictions)
    elif page == "Risk Assessment & Clinical Guidance":
        _render_risk_assessment(analysis, predictions)
    elif page == "Model Evaluation":
        _render_model_evaluation()
    else:
        _render_reports(analysis, predictions)
