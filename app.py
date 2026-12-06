"""Streamlit dashboard for the quality-aware ECG research pipeline.

Project: Quality-Aware 12-Lead ECG Feature Extraction and
Reliability-Guided Cardiac Abnormality Detection Using Deep Learning.

Runs the same waveform-derived feature and signal-quality pipeline used during
training, then passes the validated feature row and measured reliability score
to the available saved model artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from deployment.inference_pipeline import (
    ECGAnalysis,
    analyze_ecg_signal,
    load_uploaded_ecg,
)
from deployment.predict import ECGModelBundle
from utils.ecg_demo_data import (
    ALL_12_LEADS,
    ClinicalFeaturesContract,
    ECGRecordingContract,
    LIMB_LEADS,
    ModelResultsContract,
    PRECORDIAL_LEADS,
    ReliabilityAnalysisContract,
    generate_demo_clinical_features,
    generate_demo_model_results,
    generate_demo_reliability_analysis,
    generate_synthetic_12_lead_ecg,
)
from utils.pipeline_adapter import (
    RecordOption,
    discover_available_records,
    load_pipeline_bundle,
)


# ---------------------------------------------------------------------------
# 1. Page Configuration & Subtle Card Shadows
# ---------------------------------------------------------------------------
# Must be the first Streamlit command in the script.
st.set_page_config(
    page_title="Quality-Aware ECG Analysis",
    page_icon=":material/ecg_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_subtle_card_shadows() -> None:
    """Add soft elevation shadows to explicitly keyed card containers."""
    st.html(
        """
        <style>
        [class*="st-key-header_card"],
        [class*="st-key-sidebar_identity_card"],
        [class*="st-key-sidebar_data_card"],
        [class*="st-key-sidebar_status_card"],
        [class*="st-key-overview_welcome_card"],
        [class*="st-key-overview_info_card"],
        [class*="st-key-kpi_card_"],
        [class*="st-key-workflow_step_"],
        [class*="st-key-empty_state_"],
        [class*="st-key-preview_left_"],
        [class*="st-key-preview_right_"],
        [class*="st-key-ecg_controls_card"],
        [class*="st-key-ecg_meta_card_"],
        [class*="st-key-ecg_plot_card"],
        [class*="st-key-feature_kpi_card_"],
        [class*="st-key-feature_global_card"],
        [class*="st-key-feature_chart_card"],
        [class*="st-key-feature_table_card"],
        [class*="st-key-reliability_gauge_card"],
        [class*="st-key-reliability_kpi_card_"],
        [class*="st-key-reliability_breakdown_card"],
        [class*="st-key-reliability_lead_card"],
        [class*="st-key-reliability_feature_card"],
        [class*="st-key-reliability_table_card"],
        [class*="st-key-model_card_"],
        [class*="st-key-model_prob_card"],
        [class*="st-key-model_bench_card"],
        [class*="st-key-model_cm_card"],
        [class*="st-key-model_explain_card_"],
        [class*="st-key-model_table_card"] {
            box-shadow: 0 1px 4px rgba(15, 45, 82, 0.08);
        }
        </style>
        """
    )


# ---------------------------------------------------------------------------
# 2. Navigation & Page Metadata Definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PageConfig:
    """Configuration metadata for a sidebar navigation page."""

    name: str
    slug: str
    icon: str
    subtitle: str
    planned_inputs: tuple[str, ...]
    planned_outputs: tuple[str, ...]
    empty_state_note: str


PAGES: tuple[PageConfig, ...] = (
    PageConfig(
        name="Overview",
        slug="overview",
        icon=":material/dashboard:",
        subtitle="Research summary, pipeline workflow, and placeholder system indicators.",
        planned_inputs=(),
        planned_outputs=(),
        empty_state_note="",
    ),
    PageConfig(
        name="ECG Viewer",
        slug="ecg_viewer",
        icon=":material/monitor_heart:",
        subtitle="Interactive inspection of 12-lead ECG recordings and lead metadata.",
        planned_inputs=(
            "PTB-XL record selector (by ecg_id or metadata filter)",
            "Lead visibility toggles (I, II, III, aVR, aVL, aVF, V1-V6)",
            "Time window zoom and raw vs. filtered comparison toggle",
        ),
        planned_outputs=(
            "Synchronized 12-lead ECG waveform plots (Time in s vs. Voltage in mV)",
            "Recording metadata summary (sampling rate, duration, sample count)",
            "Per-lead signal inspection panel",
        ),
        empty_state_note=(
            "This view will display 12-lead ECG waveforms once the data loader "
            "and preprocessing modules are connected in a later stage."
        ),
    ),
    PageConfig(
        name="Feature Analysis",
        slug="feature_analysis",
        icon=":material/analytics:",
        subtitle="Inspection of extracted morphological intervals and heart rate variability features.",
        planned_inputs=(
            "Selected ECG recording from the waveform pipeline",
            "Lead-group filter (limb leads vs. precordial leads)",
            "Feature category selector (temporal, morphological, HRV)",
        ),
        planned_outputs=(
            "P-QRS-T fiducial interval tables (PR, QRS, QT/QTc, RR intervals)",
            "Lead-wise feature distribution summaries",
            "Exportable feature summary view",
        ),
        empty_state_note=(
            "Extracted ECG features are not computed in Stage 2. Feature tables "
            "and summary visualizations will appear here after feature extraction integration."
        ),
    ),
    PageConfig(
        name="Reliability Analysis",
        slug="reliability_analysis",
        icon=":material/verified_user:",
        subtitle="Assessment of per-lead signal quality indices and feature reliability weights.",
        planned_inputs=(
            "Signal Quality Index (SQI) scores from the quality assessment module",
            "Noise/artifact flags (baseline wander, burst noise, electrode issues)",
            "Feature-level reliability thresholds",
        ),
        planned_outputs=(
            "Per-lead signal quality breakdown across all 12 leads",
            "Feature reliability weighting heatmap or comparison chart",
            "Quality alert indicators for low-confidence leads",
        ),
        empty_state_note=(
            "Quality scoring and reliability weighting are not active yet. "
            "No synthetic quality scores or reliability weights are generated in Stage 2."
        ),
    ),
    PageConfig(
        name="Model Results",
        slug="model_results",
        icon=":material/neurology:",
        subtitle="Reliability-guided cardiac abnormality predictions and interpretability summaries.",
        planned_inputs=(
            "Reliability-weighted ECG features and deep learning representations",
            "Diagnostic label mapping (PTB-XL SCP superclass / subclass)",
            "Explainability attribution settings",
        ),
        planned_outputs=(
            "Predicted cardiac abnormality probabilities with confidence context",
            "Comparison between standard vs. reliability-guided model behavior",
            "Lead and feature attribution explanations",
        ),
        empty_state_note=(
            "Model inference is not connected in Stage 2. No simulated diagnostic "
            "predictions or confidence scores are shown."
        ),
    ),
)

PAGE_LOOKUP: dict[str, PageConfig] = {page.name: page for page in PAGES}

DEMO_BASE_Y_HALF_SPAN_MV = 1.6
AMPLITUDE_GAIN_OPTIONS: dict[str, float] = {
    "0.5x": 0.5,
    "1.0x (Standard 10 mm/mV)": 1.0,
    "1.5x": 1.5,
    "2.0x": 2.0,
}
VIEW_MODE_STANDARD = "Standard 12-Lead Report (2×6 Grid)"
VIEW_MODE_FOCUSED = "Focused Single/Multi-Lead Inspection"


def _init_session_state() -> None:
    """Initialize session state keys cleanly in one place."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"
    if "ecg_view_mode" not in st.session_state:
        st.session_state["ecg_view_mode"] = VIEW_MODE_STANDARD
    if "ecg_focused_leads" not in st.session_state:
        st.session_state["ecg_focused_leads"] = ["Lead II", "V1", "V5"]


def _set_active_page(page_name: str) -> None:
    """Callback to switch the active dashboard section."""
    st.session_state["active_page"] = page_name


# ---------------------------------------------------------------------------
# 3. Synthetic ECG Loader & Plotly Visualization Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def get_demo_ecg_recording() -> ECGRecordingContract:
    """Return cached 10 s, 500 Hz synthetic 12-lead ECG payload."""
    return generate_synthetic_12_lead_ecg(sampling_rate=500, duration_sec=10.0)


@st.cache_data
def get_demo_clinical_features() -> ClinicalFeaturesContract:
    """Return cached Stage 4 placeholder clinical features payload."""
    return generate_demo_clinical_features(st_threshold_mv=0.10)


@st.cache_data
def get_demo_reliability_analysis() -> ReliabilityAnalysisContract:
    """Return cached Stage 5 placeholder signal quality & reliability payload."""
    return generate_demo_reliability_analysis()


@st.cache_data
def get_demo_model_results() -> ModelResultsContract:
    """Return cached Stage 6 placeholder model predictions & benchmarks."""
    return generate_demo_model_results()


@st.cache_data(ttl=60)
def get_available_records_cached() -> tuple[list[RecordOption], dict[str, Any]]:
    """Discover available PTB-XL / processed records and synthetic demo option."""
    return discover_available_records()


@st.cache_data
def get_pipeline_bundle_cached(
    option_id: str,
    label: str,
    source_type: str,
    record_path: str | None,
    dataset_dir: str | None,
) -> dict[str, Any]:
    """Load and cache the full pipeline bundle for the selected record."""
    option = RecordOption(
        option_id=option_id,
        label=label,
        source_type=source_type,  # type: ignore[arg-type]
        record_path=record_path,
        dataset_dir=dataset_dir,
    )
    return load_pipeline_bundle(option)


def _configure_ecg_axes(
    fig: go.Figure,
    row_num: int,
    col_num: int,
    time_window: tuple[float, float],
    y_half_span: float,
    is_bottom: bool,
    show_y_title: bool,
) -> None:
    """Apply dark-mode-compatible ECG graph paper gridlines and axis labels."""
    start_s, end_s = time_window
    major_grid_color = "rgba(244, 63, 94, 0.24)"
    minor_grid_color = "rgba(244, 63, 94, 0.09)"

    fig.update_xaxes(
        range=[start_s, end_s],
        dtick=0.20,
        showgrid=True,
        gridcolor=major_grid_color,
        gridwidth=1,
        minor=dict(
            dtick=0.04,
            showgrid=True,
            gridcolor=minor_grid_color,
            gridwidth=0.6,
        ),
        showticklabels=is_bottom,
        title_text="Time (s)" if is_bottom else None,
        zeroline=False,
        row=row_num,
        col=col_num,
    )
    fig.update_yaxes(
        range=[-y_half_span, y_half_span],
        dtick=0.5,
        showgrid=True,
        gridcolor=major_grid_color,
        gridwidth=1,
        minor=dict(
            dtick=0.1,
            showgrid=True,
            gridcolor=minor_grid_color,
            gridwidth=0.6,
        ),
        title_text="Amplitude (mV)" if show_y_title else None,
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.35)",
        zerolinewidth=1,
        row=row_num,
        col=col_num,
    )


def _add_lead_trace_and_label(
    fig: go.Figure,
    time_sec: np.ndarray,
    recording: ECGRecordingContract,
    lead_name: str,
    row_num: int,
    col_num: int,
    time_window: tuple[float, float],
    y_half_span: float,
    is_bottom: bool,
    show_y_title: bool,
) -> None:
    """Add one lead trace and a top-left corner lead label to a Plotly subplot."""
    lead_values = recording["signals"][lead_name].to_numpy()
    fig.add_trace(
        go.Scatter(
            x=time_sec,
            y=lead_values,
            mode="lines",
            name=lead_name,
            line=dict(color="#2DD4BF", width=1.6),
            hovertemplate=(
                f"<b>{lead_name}</b><br>"
                "Time: %{x:.3f} s<br>"
                "Amplitude: %{y:.3f} mV"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=row_num,
        col=col_num,
    )

    _configure_ecg_axes(
        fig=fig,
        row_num=row_num,
        col_num=col_num,
        time_window=time_window,
        y_half_span=y_half_span,
        is_bottom=is_bottom,
        show_y_title=show_y_title,
    )

    # Clear lead label pinned to the top-left corner inside the subplot.
    fig.add_annotation(
        text=f"<b>{lead_name}</b>",
        x=0.012,
        y=0.95,
        xref="x domain",
        yref="y domain",
        xanchor="left",
        yanchor="top",
        showarrow=False,
        font=dict(size=12, color="#2DD4BF"),
        bgcolor="rgba(15, 23, 42, 0.72)",
        bordercolor="rgba(45, 212, 191, 0.35)",
        borderwidth=1,
        borderpad=3,
        row=row_num,
        col=col_num,
    )


def build_ecg_viewer_figure(
    recording: ECGRecordingContract,
    view_mode: str,
    selected_leads: list[str] | tuple[str, ...],
    time_window: tuple[float, float],
    amplitude_gain: float = 1.0,
) -> go.Figure:
    """Build an interactive Plotly ECG figure from a standardized recording dict.

    Supports both Standard 12-Lead Report (2x6 clinical grid) and Focused
    Single/Multi-Lead Inspection (stacked full-width view). Full 10s data is
    plotted so users can pan and zoom across the entire recording seamlessly.
    """
    signals_df = recording["signals"]
    sampling_rate = float(recording["sampling_rate"])
    time_sec = np.arange(len(signals_df), dtype=np.float64) / sampling_rate
    y_half_span = DEMO_BASE_Y_HALF_SPAN_MV / amplitude_gain

    if view_mode == VIEW_MODE_STANDARD:
        left_leads = list(LIMB_LEADS)
        right_leads = list(PRECORDIAL_LEADS)
        n_rows = 6
        fig = make_subplots(
            rows=n_rows,
            cols=2,
            shared_xaxes=True,
            vertical_spacing=0.045,
            horizontal_spacing=0.07,
        )
        for idx, lead_name in enumerate(left_leads):
            _add_lead_trace_and_label(
                fig=fig,
                time_sec=time_sec,
                recording=recording,
                lead_name=lead_name,
                row_num=idx + 1,
                col_num=1,
                time_window=time_window,
                y_half_span=y_half_span,
                is_bottom=(idx == n_rows - 1),
                show_y_title=True,
            )
        for idx, lead_name in enumerate(right_leads):
            _add_lead_trace_and_label(
                fig=fig,
                time_sec=time_sec,
                recording=recording,
                lead_name=lead_name,
                row_num=idx + 1,
                col_num=2,
                time_window=time_window,
                y_half_span=y_half_span,
                is_bottom=(idx == n_rows - 1),
                show_y_title=True,
            )
        fig_height = 1080
    else:
        ordered_selected = [lead for lead in ALL_12_LEADS if lead in set(selected_leads)]
        n_rows = max(len(ordered_selected), 1)
        fig = make_subplots(
            rows=n_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07 if n_rows > 1 else 0.1,
        )
        for idx, lead_name in enumerate(ordered_selected):
            _add_lead_trace_and_label(
                fig=fig,
                time_sec=time_sec,
                recording=recording,
                lead_name=lead_name,
                row_num=idx + 1,
                col_num=1,
                time_window=time_window,
                y_half_span=y_half_span,
                is_bottom=(idx == n_rows - 1),
                show_y_title=True,
            )
        fig_height = max(320, n_rows * 240)

    fig.update_layout(
        height=fig_height,
        margin=dict(l=60, r=25, t=24, b=45),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        hovermode="x",
        dragmode="pan",
    )
    return fig


def build_feature_comparison_figure(
    features_payload: ClinicalFeaturesContract,
    chart_mode: str,
) -> go.Figure:
    """Build interactive Plotly comparison chart across all 12 leads."""
    lead_df = features_payload["lead_features"]
    leads = lead_df["Lead"].tolist()
    threshold = float(features_payload["st_threshold_mv"])

    fig = go.Figure()
    if chart_mode == "Wave Amplitudes (R, S, T in mV)":
        series_specs = [
            ("R-Peak Amplitude (mV)", "R-Peak", "#2DD4BF"),
            ("S-Wave Amplitude (mV)", "S-Wave", "#60A5FA"),
            ("T-Wave Amplitude (mV)", "T-Wave", "#F59E0B"),
        ]
        for col_name, display_name, color in series_specs:
            fig.add_trace(
                go.Bar(
                    x=leads,
                    y=lead_df[col_name],
                    name=display_name,
                    marker_color=color,
                    hovertemplate=(
                        f"<b>%{{x}}</b> — {display_name}<br>"
                        "Amplitude: %{y:.2f} mV<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            barmode="group",
            yaxis_title="Amplitude (mV)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
    else:
        st_values = lead_df["ST-Segment Deviation (mV)"].to_numpy()
        exceeds = np.abs(st_values) > threshold
        bar_colors = ["#F43F5E" if flag else "#2DD4BF" for flag in exceeds]

        fig.add_trace(
            go.Bar(
                x=leads,
                y=st_values,
                name="ST-Segment Deviation",
                marker_color=bar_colors,
                customdata=np.where(
                    exceeds,
                    f"Exceeds ±{threshold:.2f} mV",
                    f"Within ±{threshold:.2f} mV",
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "ST Deviation: %{y:+.2f} mV<br>"
                    "Status: %{customdata}<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="#F43F5E",
            line_width=1.5,
            annotation_text=f"+{threshold:.2f} mV threshold",
            annotation_position="top right",
        )
        fig.add_hline(
            y=-threshold,
            line_dash="dash",
            line_color="#F43F5E",
            line_width=1.5,
            annotation_text=f"-{threshold:.2f} mV threshold",
            annotation_position="bottom right",
        )
        fig.update_layout(
            yaxis_title="ST-Segment Deviation (mV)",
            yaxis_range=[-0.18, 0.18],
        )

    fig.update_xaxes(title_text="ECG Lead")
    fig.update_yaxes(
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.4)",
        gridcolor="rgba(148, 163, 184, 0.15)",
    )
    fig.update_layout(
        height=400,
        margin=dict(l=55, r=25, t=42, b=50),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        hovermode="x unified",
    )
    return fig


_RELIABILITY_TIER_COLORS: dict[str, str] = {
    "High": "#2DD4BF",
    "Moderate": "#F59E0B",
    "Low": "#F43F5E",
}


def build_overall_sqi_gauge(
    overall_sqi: float,
    high_threshold: float,
    moderate_threshold: float,
) -> go.Figure:
    """Build a dark-mode-compatible Plotly gauge for the overall SQI score."""
    if overall_sqi >= high_threshold:
        bar_color = _RELIABILITY_TIER_COLORS["High"]
    elif overall_sqi >= moderate_threshold:
        bar_color = _RELIABILITY_TIER_COLORS["Moderate"]
    else:
        bar_color = _RELIABILITY_TIER_COLORS["Low"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=overall_sqi,
            number={"valueformat": ".2f", "suffix": " / 1.00", "font": {"size": 26}},
            title={"text": "Overall Signal Quality Index (SQI)", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0.0, 1.0], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(148, 163, 184, 0.08)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0.0, moderate_threshold], "color": "rgba(244, 63, 94, 0.16)"},
                    {
                        "range": [moderate_threshold, high_threshold],
                        "color": "rgba(245, 158, 11, 0.16)",
                    },
                    {"range": [high_threshold, 1.0], "color": "rgba(45, 212, 191, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#2DD4BF", "width": 2.5},
                    "thickness": 0.8,
                    "value": high_threshold,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
    )
    return fig


def build_lead_quality_figure(
    reliability_payload: ReliabilityAnalysisContract,
    chart_mode: str,
) -> go.Figure:
    """Build a 12-lead signal quality bar chart or 2x6 clinical heatmap."""
    lead_df = reliability_payload["lead_quality"]
    high_thr = float(reliability_payload["high_threshold"])
    mod_thr = float(reliability_payload["moderate_threshold"])

    fig = go.Figure()
    if chart_mode == "Bar Chart":
        colors = [
            _RELIABILITY_TIER_COLORS[tier] for tier in lead_df["Reliability Tier"]
        ]
        customdata = np.stack(
            [
                lead_df["Reliability Tier"].to_numpy(),
                lead_df["SNR (dB)"].to_numpy(),
                lead_df["Dominant Artifact"].to_numpy(),
            ],
            axis=-1,
        )
        fig.add_trace(
            go.Bar(
                x=lead_df["Lead"],
                y=lead_df["Quality Score"],
                marker_color=colors,
                customdata=customdata,
                text=[f"{s:.2f}" for s in lead_df["Quality Score"]],
                textposition="outside",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Quality Score: %{y:.2f}<br>"
                    "Tier: %{customdata[0]}<br>"
                    "SNR: %{customdata[1]:.1f} dB<br>"
                    "Artifact: %{customdata[2]}<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig.add_hline(
            y=high_thr,
            line_dash="dash",
            line_color=_RELIABILITY_TIER_COLORS["High"],
            line_width=1.5,
            annotation_text=f"High ≥ {high_thr:.2f}",
            annotation_position="top right",
        )
        fig.add_hline(
            y=mod_thr,
            line_dash="dot",
            line_color=_RELIABILITY_TIER_COLORS["Moderate"],
            line_width=1.5,
            annotation_text=f"Moderate ≥ {mod_thr:.2f}",
            annotation_position="bottom right",
        )
        fig.update_xaxes(title_text="ECG Lead")
        fig.update_yaxes(
            title_text="Quality Score (0.00–1.00)",
            range=[0.0, 1.12],
            gridcolor="rgba(148, 163, 184, 0.15)",
        )
        fig.update_layout(height=360, hovermode="x unified")
    else:
        # 2x6 clinical matrix: top row = limb leads, bottom row = precordial leads.
        score_map = dict(zip(lead_df["Lead"], lead_df["Quality Score"]))
        tier_map = dict(zip(lead_df["Lead"], lead_df["Reliability Tier"]))
        artifact_map = dict(zip(lead_df["Lead"], lead_df["Dominant Artifact"]))

        limb_row = [score_map[lead] for lead in LIMB_LEADS]
        precordial_row = [score_map[lead] for lead in PRECORDIAL_LEADS]
        z_matrix = [precordial_row, limb_row]
        labels_matrix = [list(PRECORDIAL_LEADS), list(LIMB_LEADS)]
        text_matrix = [
            [f"{lead}<br>{score_map[lead]:.2f}" for lead in PRECORDIAL_LEADS],
            [f"{lead}<br>{score_map[lead]:.2f}" for lead in LIMB_LEADS],
        ]
        hover_matrix = [
            [
                f"<b>{lead}</b><br>Score: {score_map[lead]:.2f} ({tier_map[lead]})"
                f"<br>Artifact: {artifact_map[lead]}"
                for lead in PRECORDIAL_LEADS
            ],
            [
                f"<b>{lead}</b><br>Score: {score_map[lead]:.2f} ({tier_map[lead]})"
                f"<br>Artifact: {artifact_map[lead]}"
                for lead in LIMB_LEADS
            ],
        ]
        fig.add_trace(
            go.Heatmap(
                z=z_matrix,
                x=[f"Ch {i}" for i in range(1, 7)],
                y=["Precordial (V1–V6)", "Limb (I–aVF)"],
                text=text_matrix,
                texttemplate="%{text}",
                customdata=hover_matrix,
                hovertemplate="%{customdata}<extra></extra>",
                colorscale=[
                    [0.0, "#F43F5E"],
                    [0.55, "#F59E0B"],
                    [0.80, "#14B8A6"],
                    [1.0, "#2DD4BF"],
                ],
                zmin=0.0,
                zmax=1.0,
                xgap=6,
                ygap=6,
                colorbar={"title": "SQI"},
            )
        )
        fig.update_xaxes(showticklabels=False)
        fig.update_layout(height=300)

    fig.update_layout(
        margin=dict(l=55, r=25, t=30, b=45),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
    )
    return fig


def build_feature_reliability_figure(
    reliability_payload: ReliabilityAnalysisContract,
) -> go.Figure:
    """Build a horizontal bar chart ranking features by reliability score."""
    feat_df = reliability_payload["feature_reliability"].sort_values(
        by="Reliability Score", ascending=True
    )
    high_thr = float(reliability_payload["high_threshold"])
    mod_thr = float(reliability_payload["moderate_threshold"])

    colors = [_RELIABILITY_TIER_COLORS[t] for t in feat_df["Reliability Tier"]]
    customdata = np.stack(
        [
            feat_df["Measured Value"].to_numpy(),
            feat_df["Reliability Tier"].to_numpy(),
            feat_df["Diagnostic / Artifact Notes"].to_numpy(),
        ],
        axis=-1,
    )

    fig = go.Figure(
        go.Bar(
            x=feat_df["Reliability Score"],
            y=feat_df["Feature Name"],
            orientation="h",
            marker_color=colors,
            customdata=customdata,
            text=[f"{s:.2f} ({t})" for s, t in zip(feat_df["Reliability Score"], feat_df["Reliability Tier"])],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Measured: %{customdata[0]}<br>"
                "Reliability Score: %{x:.2f} (%{customdata[1]})<br>"
                "Note: %{customdata[2]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_vline(
        x=high_thr,
        line_dash="dash",
        line_color=_RELIABILITY_TIER_COLORS["High"],
        line_width=1.5,
        annotation_text=f"High ≥ {high_thr:.2f}",
        annotation_position="top right",
    )
    fig.add_vline(
        x=mod_thr,
        line_dash="dot",
        line_color=_RELIABILITY_TIER_COLORS["Moderate"],
        line_width=1.5,
        annotation_text=f"Moderate ≥ {mod_thr:.2f}",
        annotation_position="bottom right",
    )
    fig.update_xaxes(
        title_text="Reliability Score (0.00–1.00)",
        range=[0.0, 1.18],
        gridcolor="rgba(148, 163, 184, 0.15)",
    )
    fig.update_yaxes(title_text=None)
    fig.update_layout(
        height=360,
        margin=dict(l=140, r=30, t=35, b=45),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
    )
    return fig


_MODEL_COLORS: dict[str, str] = {
    "Conventional ML (RF / XGBoost)": "#60A5FA",
    "Standard 1D-CNN (Waveform Only)": "#F59E0B",
    "Reliability-Guided Hybrid (Proposed)": "#2DD4BF",
}


def build_class_probability_figure(results: ModelResultsContract) -> go.Figure:
    """Build grouped bar chart comparing class probabilities across all 3 models."""
    prob_df = results["class_probabilities"]
    classes = prob_df["Class"].tolist()
    descriptions = prob_df["Description"].tolist()

    fig = go.Figure()
    for model_name, color in _MODEL_COLORS.items():
        fig.add_trace(
            go.Bar(
                x=classes,
                y=prob_df[model_name],
                name=model_name,
                marker_color=color,
                customdata=descriptions,
                hovertemplate=(
                    f"<b>{model_name}</b><br>"
                    "Class: %{x} (%{customdata})<br>"
                    "Probability: %{y:.2f}<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title_text="PTB-XL Diagnostic Superclass")
    fig.update_yaxes(
        title_text="Predicted Probability",
        range=[0.0, 1.05],
        gridcolor="rgba(148, 163, 184, 0.15)",
    )
    fig.update_layout(
        barmode="group",
        height=370,
        margin=dict(l=55, r=20, t=45, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        hovermode="x unified",
    )
    return fig


def build_benchmark_performance_figure(results: ModelResultsContract) -> go.Figure:
    """Build grouped bar chart comparing benchmark evaluation metrics."""
    bench_df = results["benchmark_metrics"]
    metric_cols = [
        "Accuracy",
        "Macro F1-Score",
        "AUROC",
        "Sensitivity (Recall)",
        "Specificity",
    ]

    fig = go.Figure()
    for _, row in bench_df.iterrows():
        model_name = str(row["Model"])
        values = [float(row[m]) for m in metric_cols]
        fig.add_trace(
            go.Bar(
                x=metric_cols,
                y=values,
                name=model_name,
                marker_color=_MODEL_COLORS.get(model_name, "#2DD4BF"),
                text=[f"{v:.2f}" for v in values],
                textposition="outside",
                hovertemplate=(
                    f"<b>{model_name}</b><br>"
                    "Metric: %{x}<br>"
                    "Score: %{y:.2f}<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title_text="Evaluation Metric")
    fig.update_yaxes(
        title_text="Score (0.00–1.00)",
        range=[0.65, 1.06],
        gridcolor="rgba(148, 163, 184, 0.15)",
    )
    fig.update_layout(
        barmode="group",
        height=370,
        margin=dict(l=55, r=20, t=45, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        hovermode="x unified",
    )
    return fig


def build_confusion_matrix_figure(results: ModelResultsContract) -> go.Figure:
    """Build interactive 5x5 confusion matrix heatmap for the Proposed Model."""
    classes = results["superclasses"]
    desc_map = results["superclass_descriptions"]
    cm = np.asarray(results["confusion_matrix"], dtype=int)
    row_totals = cm.sum(axis=1, keepdims=True)
    pct_matrix = np.where(row_totals > 0, (cm / row_totals) * 100.0, 0.0)

    text_matrix = [
        [f"{cm[i, j]}<br>({pct_matrix[i, j]:.0f}%)" for j in range(len(classes))]
        for i in range(len(classes))
    ]
    hover_matrix = [
        [
            f"True: <b>{classes[i]}</b> ({desc_map[classes[i]]})<br>"
            f"Predicted: <b>{classes[j]}</b> ({desc_map[classes[j]]})<br>"
            f"Count: {cm[i, j]} ({pct_matrix[i, j]:.1f}%)"
            for j in range(len(classes))
        ]
        for i in range(len(classes))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=pct_matrix,
            x=classes,
            y=classes,
            text=text_matrix,
            texttemplate="%{text}",
            customdata=hover_matrix,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[
                [0.0, "rgba(15, 45, 82, 0.25)"],
                [0.5, "#0D9488"],
                [1.0, "#2DD4BF"],
            ],
            zmin=0.0,
            zmax=100.0,
            xgap=4,
            ygap=4,
            colorbar={"title": "Row %"},
        )
    )
    fig.update_xaxes(title_text="Predicted Superclass", side="bottom")
    fig.update_yaxes(title_text="True Superclass", autorange="reversed")
    fig.update_layout(
        height=380,
        margin=dict(l=70, r=25, t=25, b=55),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
    )
    return fig


def build_feature_attribution_figure(results: ModelResultsContract) -> go.Figure:
    """Build SHAP-style feature attribution chart colored by reliability tier."""
    df = results["feature_attributions"].sort_values(
        by="Attribution Weight", ascending=True
    )
    colors = [_RELIABILITY_TIER_COLORS[t] for t in df["Reliability Tier"]]
    customdata = np.stack(
        [
            df["Reliability Score"].to_numpy(),
            df["Reliability Tier"].to_numpy(),
            df["Gating Status"].to_numpy(),
        ],
        axis=-1,
    )

    fig = go.Figure(
        go.Bar(
            x=df["Attribution Weight"],
            y=df["Feature"],
            orientation="h",
            marker_color=colors,
            customdata=customdata,
            text=[f"{w:.2f}" for w in df["Attribution Weight"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Attribution Weight: %{x:.2f}<br>"
                "Reliability: %{customdata[0]:.2f} (%{customdata[1]})<br>"
                "Status: %{customdata[2]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_xaxes(
        title_text="Normalized Attribution Weight",
        range=[0.0, 0.35],
        gridcolor="rgba(148, 163, 184, 0.15)",
    )
    fig.update_yaxes(title_text=None)
    fig.update_layout(
        height=340,
        margin=dict(l=175, r=30, t=25, b=45),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
    )
    return fig


def build_lead_attribution_figure(results: ModelResultsContract) -> go.Figure:
    """Build Grad-CAM style 12-lead importance chart colored by lead quality."""
    df = results["lead_attributions"]
    colors = [_RELIABILITY_TIER_COLORS[t] for t in df["Reliability Tier"]]
    customdata = np.stack(
        [df["Lead Quality Score"].to_numpy(), df["Reliability Tier"].to_numpy()],
        axis=-1,
    )

    fig = go.Figure(
        go.Bar(
            x=df["Lead"],
            y=df["Attention Weight"],
            marker_color=colors,
            customdata=customdata,
            text=[f"{w:.2f}" for w in df["Attention Weight"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Attention Weight: %{y:.2f}<br>"
                "Lead SQI: %{customdata[0]:.2f} (%{customdata[1]})<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_xaxes(title_text="ECG Lead")
    fig.update_yaxes(
        title_text="Normalized Lead Importance",
        range=[0.0, 0.23],
        gridcolor="rgba(148, 163, 184, 0.15)",
    )
    fig.update_layout(
        height=340,
        margin=dict(l=55, r=20, t=25, b=45),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Reusable UI Components
# ---------------------------------------------------------------------------
def render_app_header() -> None:
    """Render the consistent top header across all dashboard pages."""
    with st.container(border=True, key="header_card"):
        title_col, badge_col = st.columns([3, 1], vertical_alignment="center")
        with title_col:
            st.title("Quality-Aware ECG Analysis", anchor=False)
            st.markdown(
                "A medical research prototype for **12-lead ECG feature analysis** "
                "and **reliability-guided cardiac abnormality detection** using deep learning."
            )
        with badge_col:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("Stage 3 · ECG Viewer", icon=":material/monitor_heart:", color="green")
                st.badge("PTB-XL Framework", icon=":material/ecg_heart:", color="blue")


def render_sidebar(
    record_options: list[RecordOption],
    diagnostics: dict[str, Any],
) -> tuple[str, RecordOption]:
    """Render sidebar with project identity, navigation, and record selector."""
    with st.sidebar:
        # Small project identity card at the top of the sidebar.
        with st.container(border=True, key="sidebar_identity_card"):
            st.markdown("**:material/ecg_heart: Quality-Aware ECG**")
            st.caption(
                "12-Lead Feature Extraction & Reliability-Guided "
                "Cardiac Abnormality Detection"
            )
            st.badge("Member 3 · Dashboard", icon=":material/dashboard:", color="green")

        st.space("small")
        st.caption("NAVIGATION")

        # Navigation buttons with explicit active-page highlighting.
        active_page = st.session_state["active_page"]
        for page in PAGES:
            is_active = page.name == active_page
            st.button(
                page.name,
                key=f"nav_{page.slug}",
                icon=page.icon,
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_set_active_page,
                args=(page.name,),
            )

        st.space("small")

        # Stage 7: Data Source / Record Selector integrated with Member 1's loader.
        with st.container(border=True, key="sidebar_data_card"):
            st.caption("**DATA SOURCE / RECORD SELECTOR**")
            option_labels = [opt.label for opt in record_options]
            selected_label = st.selectbox(
                "Active ECG recording",
                options=option_labels,
                index=0,
                key="sidebar_record_selector",
                help="Choose an available PTB-XL recording or Synthetic Demo ECG.",
            )
            selected_option = next(
                (opt for opt in record_options if opt.label == selected_label),
                record_options[-1],
            )
            if selected_option.source_type == "synthetic":
                st.badge("Synthetic Demo", icon=":material/science:", color="blue")
            else:
                st.badge("Real PTB-XL Source", icon=":material/database:", color="green")

            if diagnostics.get("ptbxl_records_found", 0) == 0:
                st.caption(
                    "No local PTB-XL files found in `data/raw/` or `data/ptb-xl/`. "
                    "Using synthetic demo fallback."
                )
            elif diagnostics.get("loader_error"):
                st.caption(
                    f"Loader note: `{diagnostics['loader_error']}`. "
                    "Fallback active if needed."
                )

        st.space("small")

        # Scope reminder card at the bottom of the sidebar.
        with st.container(border=True, key="sidebar_status_card"):
            st.caption("**Stage 7 Integration**")
            st.caption(
                "Connected to Member 1's `src/ecg_loader.py` and "
                "`src/preprocessing.py` with automatic synthetic fallback."
            )

    return st.session_state["active_page"], selected_option


def render_kpi_row(
    bundle: dict[str, Any],
    diagnostics: dict[str, Any],
) -> None:
    """Render four rounded metric cards dynamically updated from the active bundle."""
    is_synth = bool(bundle["is_synthetic"])
    raw_rec = bundle["raw_recording"]
    features = bundle["features"]
    reliability = bundle["reliability"]
    found_count = int(diagnostics.get("ptbxl_records_found", 0))

    st.subheader("System indicators", anchor=False)
    if is_synth:
        st.caption(
            f"{bundle['status_message']} — Overview shows placeholder/demo indicators "
            "until a real PTB-XL recording is loaded."
        )
    else:
        st.caption(
            f"Live metrics from **{bundle['data_source_label']}** (`{bundle['record_label']}`)."
        )

    if is_synth:
        kpis = [
            (
                "Total ECG Records",
                f"{found_count} PTB-XL" if found_count > 0 else "0 (Demo mode)",
                "Synthetic demo active",
                ":material/database:",
                "Number of local PTB-XL / preprocessed recordings detected on disk.",
            ),
            (
                "Features Extracted",
                "Demo (Placeholder)",
                "Synthetic values only",
                ":material/analytics:",
                "Select a real PTB-XL recording in the sidebar to compute real features.",
            ),
            (
                "Signal Quality",
                "N/A (Demo mode)",
                "Synthetic demo active",
                ":material/verified_user:",
                "Real signal quality index will populate when a PTB-XL record is loaded.",
            ),
            (
                "Model Pipeline Status",
                "Standby",
                "Stage 8 ML pending",
                ":material/neurology:",
                "Trained model inference integration is scheduled for Stage 8.",
            ),
        ]
    else:
        n_features = len(features["global_summary"]) + len(features["lead_features"])
        sqi_val = float(reliability["overall_sqi"])
        sqi_tier = str(reliability["overall_tier"])
        kpis = [
            (
                "Total ECG Records",
                f"{found_count} found",
                f"{raw_rec['sampling_rate']} Hz · {raw_rec['duration_sec']:.1f} s",
                ":material/database:",
                "Local PTB-XL recordings detected via Member 1's loader.",
            ),
            (
                "Features Extracted",
                f"{n_features} metrics",
                f"HR: {features['global_metrics']['heart_rate_bpm']} BPM",
                ":material/analytics:",
                "Global intervals and 12-lead amplitudes from the active PTB-XL record.",
            ),
            (
                "Signal Quality",
                f"{sqi_val:.2f} SQI",
                f"{sqi_tier} Reliability",
                ":material/verified_user:",
                "Signal quality derived from raw vs. preprocessed waveform residuals.",
            ),
            (
                "Model Pipeline Status",
                "Standby",
                "Stage 8 ML pending",
                ":material/neurology:",
                "Trained model inference integration is scheduled for Stage 8.",
            ),
        ]

    cols = st.columns(4, gap="medium")
    for idx, (col, (label, value, delta_text, icon, help_text)) in enumerate(zip(cols, kpis)):
        with col:
            with st.container(border=True, height="stretch", key=f"kpi_card_{idx}"):
                st.metric(
                    label=label,
                    value=value,
                    delta=delta_text,
                    delta_color="off",
                    icon=icon,
                    help=help_text,
                    border=False,
                )


def render_workflow_section() -> None:
    """Render the 5-step research pipeline workflow diagram using cards."""
    st.subheader("Project workflow", anchor=False)
    st.caption(
        "End-to-end architecture: ECG Input → Preprocessing → Feature Extraction → "
        "Reliability Estimation → Model Prediction."
    )

    workflow_steps = [
        (
            "Step 1",
            "ECG Input",
            ":material/upload_file:",
            "Load 12-lead ECG waveforms and recording metadata from PTB-XL.",
        ),
        (
            "Step 2",
            "Preprocessing",
            ":material/tune:",
            "Denoise baseline wander and high-frequency artifacts per lead.",
        ),
        (
            "Step 3",
            "Feature Extraction",
            ":material/analytics:",
            "Extract temporal intervals, wave amplitudes, and HRV descriptors.",
        ),
        (
            "Step 4",
            "Reliability Estimation",
            ":material/verified_user:",
            "Compute lead signal quality and assign feature reliability weights.",
        ),
        (
            "Step 5",
            "Model Prediction",
            ":material/neurology:",
            "Perform reliability-guided cardiac abnormality detection.",
        ),
    ]

    with st.grid(5, min_column_width=175, gap="small"):
        for idx, (step_num, title, icon, summary) in enumerate(workflow_steps):
            with st.container(border=True, height="stretch", key=f"workflow_step_{idx}"):
                badge_label = f"{step_num} →" if idx < len(workflow_steps) - 1 else f"{step_num} ✓"
                st.badge(badge_label, color="green" if idx == 3 else "blue")
                st.markdown(f"**{icon} {title}**")
                st.caption(summary)


# ---------------------------------------------------------------------------
# 4. Page Views
# ---------------------------------------------------------------------------
def render_overview_page(bundle: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    """Render the Overview page dynamically updated from the active bundle."""
    with st.container(border=True, key="overview_welcome_card"):
        st.subheader("Welcome to the research workspace", icon=":material/dashboard:", anchor=False)
        st.write(
            "This dashboard serves as the central interface for inspecting 12-lead ECG "
            "signals, signal quality indices, extracted clinical features, and "
            "reliability-guided abnormality predictions. Use the sidebar to select a "
            "data source and navigate between analysis modules."
        )

    st.space("small")
    render_kpi_row(bundle, diagnostics)
    st.space("small")
    render_workflow_section()
    st.space("small")

    with st.container(border=True, key="overview_info_card"):
        st.subheader("Project information & research objective", icon=":material/info:", anchor=False)
        obj_col, scope_col = st.columns(2, gap="large")

        with obj_col:
            st.markdown("**Research objective**")
            st.write(
                "Clinical ECG recordings are frequently affected by motion artifacts, "
                "baseline drift, and electrode noise, which degrade extracted features. "
                "Conventional classifiers treat all features as equally trustworthy. "
                "This project integrates signal quality assessment and feature reliability "
                "estimation to guide deep learning models toward dependable cardiac "
                "abnormality detection."
            )

        with scope_col:
            st.markdown("**Dashboard role (Member 3)**")
            st.markdown(
                """
                - Provide a unified interface for **12-lead ECG inspection**.
                - Visualize **extracted features** alongside **signal quality**.
                - Present **reliability-guided model outputs** transparently.
                - Keep all modules cleanly separated until integration stages.
                """
            )


def render_ecg_viewer_page(page: PageConfig, bundle: dict[str, Any]) -> None:
    """Render the interactive 12-lead ECG Viewer with Raw vs. Preprocessed toggle."""
    raw_recording = bundle["raw_recording"]
    proc_recording = bundle["preprocessed_recording"]
    is_synth = bool(bundle["is_synthetic"])

    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            badge_text = (
                "Synthetic Demonstration Data"
                if is_synth
                else "Real PTB-XL Recording"
            )
            st.badge(
                badge_text,
                icon=":material/science:" if is_synth else ":material/database:",
                color="blue" if is_synth else "green",
            )

    # Explicit disclaimer when displaying synthetic or fallback demonstration signals.
    if is_synth:
        st.warning(
            f"{bundle['status_message']} It is **NOT** a real patient "
            "recording and does not represent clinical measurements or diagnostic output.",
            title="Synthetic Demonstration Data Only",
            icon=":material/warning:",
        )
    else:
        st.info(
            f"Active recording: **{bundle['record_label']}** — {bundle['status_message']}",
            title="Real PTB-XL Recording Loaded",
            icon=":material/check_circle:",
        )

    # Interactive controls card.
    with st.container(border=True, key="ecg_controls_card"):
        st.markdown("**:material/tune: Viewer controls**")
        mode_col, sig_col, leads_col = st.columns([1.2, 1.1, 1.5], vertical_alignment="top")
        with mode_col:
            view_mode = st.segmented_control(
                "View mode",
                options=[VIEW_MODE_STANDARD, VIEW_MODE_FOCUSED],
                key="ecg_view_mode",
                help="Switch between the full 2×6 clinical 12-lead grid and focused lead inspection.",
            )
            if view_mode is None:
                view_mode = VIEW_MODE_STANDARD
        with sig_col:
            signal_mode = st.segmented_control(
                "Signal mode",
                options=["Raw ECG Signal", "Preprocessed / Filtered"],
                default="Raw ECG Signal",
                key="ecg_signal_mode",
                help="Toggle between raw loaded signal and Member 1's 0.5–40 Hz Butterworth output.",
            )
            if signal_mode is None:
                signal_mode = "Raw ECG Signal"
        with leads_col:
            focused_leads = st.multiselect(
                "Lead selector (Focused mode)",
                options=raw_recording["leads"],
                key="ecg_focused_leads",
                help="Select one or more leads for detailed inspection in Focused mode.",
            )

        recording = raw_recording
        if signal_mode == "Preprocessed / Filtered":
            if proc_recording is not None:
                recording = proc_recording
                st.caption(f"Filter active: **{bundle['preprocessing_note']}**")
            else:
                st.info(
                    f"Showing **Raw ECG Signal** because preprocessing could not run: "
                    f"{bundle['preprocessing_note']}",
                    icon=":material/info:",
                )

        fs = recording["sampling_rate"]
        duration_sec = recording["duration_sec"]
        total_samples = len(recording["signals"])
        all_leads = recording["leads"]

        time_col, gain_col = st.columns([2, 1], vertical_alignment="center")
        with time_col:
            time_window = st.slider(
                "Time window / zoom (seconds)",
                min_value=0.0,
                max_value=duration_sec,
                value=(0.0, min(2.5, duration_sec)),
                step=0.25,
                key="ecg_time_window",
                help="Set the initial visible window; pan or zoom interactively inside the plot.",
            )
        with gain_col:
            gain_label = st.select_slider(
                "Amplitude gain / scaling",
                options=list(AMPLITUDE_GAIN_OPTIONS.keys()),
                value="1.0x (Standard 10 mm/mV)",
                key="ecg_amplitude_gain",
                help="Dynamically scales the y-axis millivolt span while keeping true mV hover values.",
            )

    amplitude_gain = AMPLITUDE_GAIN_OPTIONS[gain_label]
    active_leads = all_leads if view_mode == VIEW_MODE_STANDARD else focused_leads
    start_s, end_s = time_window
    window_span = end_s - start_s

    # Clean recording metadata header.
    meta_items = [
        ("Sampling Frequency", f"{fs} Hz", "500 Hz clinical rate"),
        ("Duration", f"{duration_sec:.1f} s", f"Window: {start_s:.2f}s–{end_s:.2f}s"),
        ("Total Samples", f"{total_samples:,}", "Per lead (12 channels)"),
        (
            "Active Leads",
            f"{len(active_leads)} / {len(all_leads)}",
            "2×6 Grid" if view_mode == VIEW_MODE_STANDARD else "Focused view",
        ),
    ]
    meta_cols = st.columns(4, gap="medium")
    for idx, (col, (label, val, desc)) in enumerate(zip(meta_cols, meta_items)):
        with col:
            with st.container(border=True, height="stretch", key=f"ecg_meta_card_{idx}"):
                st.metric(
                    label=label,
                    value=val,
                    delta=desc,
                    delta_color="off",
                    border=False,
                )

    st.space("small")

    # Main interactive Plotly waveform viewer.
    with st.container(border=True, key="ecg_plot_card"):
        if not active_leads:
            st.info(
                "Select at least one ECG lead in the Lead selector above for Focused Inspection.",
                icon=":material/info:",
            )
            return

        if window_span <= 0:
            st.info(
                "Please choose a time window where the end time is greater than the start time.",
                icon=":material/info:",
            )
            return

        if view_mode == VIEW_MODE_STANDARD:
            col_hdr_left, col_hdr_right = st.columns(2)
            with col_hdr_left:
                st.caption("**Left column:** `Lead I`, `Lead II`, `Lead III`, `aVR`, `aVL`, `aVF`")
            with col_hdr_right:
                st.caption("**Right column:** `V1`, `V2`, `V3`, `V4`, `V5`, `V6`")

        fig = build_ecg_viewer_figure(
            recording=recording,
            view_mode=view_mode,
            selected_leads=active_leads,
            time_window=time_window,
            amplitude_gain=amplitude_gain,
        )
        st.plotly_chart(
            fig,
            width="stretch",
            theme="streamlit",
            key="ecg_12_lead_plotly_chart",
            alt=(
                "Interactive synthetic 12-lead ECG waveform viewer with ECG graph paper "
                "gridlines, time in seconds, and amplitude in millivolts"
            ),
        )
        st.caption(
            "ECG grid: major lines every 0.20 s / 0.5 mV; minor lines every 0.04 s / 0.1 mV. "
            "Drag to pan across the full 10.0 s recording or double-click to reset."
        )


def render_feature_analysis_page(page: PageConfig, bundle: dict[str, Any]) -> None:
    """Render the ECG Feature Analysis page dynamically from the active bundle."""
    features_payload: ClinicalFeaturesContract = bundle["features"]
    gm = features_payload["global_metrics"]
    global_df = features_payload["global_summary"]
    lead_df = features_payload["lead_features"]
    st_threshold = float(features_payload["st_threshold_mv"])
    is_synth = bool(features_payload["is_synthetic"])

    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            badge_label = (
                "Demonstration Data · Synthetic"
                if is_synth
                else "Real PTB-XL Recording"
            )
            st.badge(
                badge_label,
                icon=":material/analytics:" if is_synth else ":material/database:",
                color="blue" if is_synth else "green",
            )

    if is_synth:
        st.warning(
            "All timing intervals, wave amplitudes, and ST deviations below are "
            "**synthetic demonstration placeholder features**. They are NOT extracted "
            "from a real patient recording.",
            title="Demonstration Data Only",
            icon=":material/warning:",
        )
    else:
        st.info(
            f"Showing signal-derived features for **{bundle['record_label']}**.",
            title="Real PTB-XL Feature Analysis",
            icon=":material/check_circle:",
        )

    # Top 4 KPI summary cards with normal physiological reference range subtitles.
    kpi_items = [
        ("Heart Rate", f"{gm['heart_rate_bpm']} BPM", "Normal: 60–100 BPM", ":material/ecg_heart:"),
        ("PR Interval", f"{gm['pr_interval_ms']} ms", "Normal: 120–200 ms", ":material/timeline:"),
        ("QRS Duration", f"{gm['qrs_duration_ms']} ms", "Normal: < 120 ms", ":material/analytics:"),
        (
            "QTc Interval (Bazett)",
            f"{gm['qtc_bazett_ms']} ms",
            "Normal: < 450 ms (Borderline)",
            ":material/monitor_heart:",
        ),
    ]
    kpi_cols = st.columns(4, gap="medium")
    for idx, (col, (label, val, ref_text, icon)) in enumerate(zip(kpi_cols, kpi_items)):
        with col:
            with st.container(border=True, height="stretch", key=f"feature_kpi_card_{idx}"):
                st.metric(
                    label=label,
                    value=val,
                    delta=ref_text,
                    delta_color="off",
                    icon=icon,
                    border=False,
                )

    st.space("small")

    # Compact global intervals card covering all 7 summary rates/intervals.
    with st.container(border=True, key="feature_global_card"):
        st.markdown("**:material/timeline: Global cardiac intervals & timing summary**")
        st.caption(
            f"RR Interval: **{gm['rr_interval_ms']} ms** · "
            f"QT Interval: **{gm['qt_interval_ms']} ms** · "
            f"P-Wave Duration: **{gm['p_wave_duration_ms']} ms**"
        )
        st.dataframe(
            global_df,
            hide_index=True,
            width="stretch",
            alt="Global synthetic ECG interval and heart rate summary table",
        )

    st.space("small")

    # Interactive Lead-Wise Feature Comparison Chart.
    with st.container(border=True, key="feature_chart_card"):
        chart_hdr_col, mode_col = st.columns([1.4, 1.6], vertical_alignment="center")
        with chart_hdr_col:
            st.markdown("**:material/bar_chart: Lead-wise feature comparison**")
            st.caption("Compare morphological wave amplitudes or ST-segment deviation across all 12 leads.")
        with mode_col:
            chart_mode = st.segmented_control(
                "Comparison metric",
                options=["Wave Amplitudes (R, S, T in mV)", "ST-Segment Deviation (mV)"],
                default="Wave Amplitudes (R, S, T in mV)",
                key="feature_chart_mode",
            )
            if chart_mode is None:
                chart_mode = "Wave Amplitudes (R, S, T in mV)"

        fig = build_feature_comparison_figure(features_payload, chart_mode)
        st.plotly_chart(
            fig,
            width="stretch",
            theme="streamlit",
            key="feature_comparison_plotly_chart",
            alt=f"Interactive 12-lead feature comparison chart showing {chart_mode}",
        )

        exceeded_leads = lead_df.loc[
            lead_df["ST-Segment Deviation (mV)"].abs() > st_threshold, "Lead"
        ].tolist()
        if chart_mode == "ST-Segment Deviation (mV)" and exceeded_leads:
            st.caption(
                f"Highlighted in red: {', '.join(exceeded_leads)} exceed the standard "
                f"±{st_threshold:.2f} mV ST-segment deviation threshold (synthetic demo)."
            )

    st.space("small")

    # Detailed 12-lead feature table with CSV download for research export.
    with st.container(border=True, key="feature_table_card"):
        tbl_hdr_col, dl_col = st.columns([3, 1], vertical_alignment="center")
        with tbl_hdr_col:
            st.markdown("**:material/table_chart: Detailed 12-lead feature measurements**")
            st.caption("Per-lead wave amplitudes, ST deviation, physiological reference range, and status.")
        with dl_col:
            csv_data = lead_df.to_csv(index=False).encode("utf-8")
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.download_button(
                    "Export CSV",
                    data=csv_data,
                    file_name="synthetic_12_lead_ecg_features.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="feature_csv_download",
                )

        st.dataframe(
            lead_df,
            hide_index=True,
            width="stretch",
            column_config={
                "R-Peak Amplitude (mV)": st.column_config.NumberColumn(format="%.2f"),
                "S-Wave Amplitude (mV)": st.column_config.NumberColumn(format="%.2f"),
                "T-Wave Amplitude (mV)": st.column_config.NumberColumn(format="%.2f"),
                "ST-Segment Deviation (mV)": st.column_config.NumberColumn(format="%+.2f"),
            },
            alt="Detailed 12-lead ECG feature measurements with units, reference ranges, and status",
        )


def render_reliability_analysis_page(page: PageConfig, bundle: dict[str, Any]) -> None:
    """Render the Signal Quality & Reliability Analysis page from the active bundle."""
    rel: ReliabilityAnalysisContract = bundle["reliability"]
    overall_sqi = float(rel["overall_sqi"])
    overall_tier = str(rel["overall_tier"])
    ind = rel["quality_indicators"]
    feature_df = rel["feature_reliability"]
    lead_df = rel["lead_quality"]
    high_thr = float(rel["high_threshold"])
    mod_thr = float(rel["moderate_threshold"])
    is_synth = bool(rel["is_synthetic"])

    tier_badge_styles = {
        "High": ("green", ":material/check_circle:"),
        "Moderate": ("orange", ":material/warning:"),
        "Low": ("red", ":material/error:"),
    }
    tier_color, tier_icon = tier_badge_styles.get(overall_tier, ("blue", ":material/info:"))

    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.badge(
                f"{overall_tier} Reliability",
                icon=tier_icon,
                color=tier_color,
            )
            st.badge(
                "Demonstration Data" if is_synth else "Real PTB-XL Recording",
                icon=":material/science:" if is_synth else ":material/database:",
                color="blue" if is_synth else "green",
            )

    if is_synth:
        st.warning(
            "Signal quality indices, artifact levels, and feature reliability weights "
            "shown below are **synthetic demonstration placeholders** (`is_synthetic=True`).",
            title="Demonstration Data Only",
            icon=":material/warning:",
        )
    else:
        st.info(
            f"Showing signal quality and reliability estimates derived from **{bundle['record_label']}**.",
            title="Real PTB-XL Signal Quality Analysis",
            icon=":material/check_circle:",
        )

    # Top Summary Row: Overall SQI Gauge + Reliability Tier & Key Signal Health KPIs.
    gauge_col, kpi_grid_col = st.columns([1.3, 2.2], vertical_alignment="top", gap="medium")
    with gauge_col:
        with st.container(border=True, height="stretch", key="reliability_gauge_card"):
            gauge_fig = build_overall_sqi_gauge(overall_sqi, high_thr, mod_thr)
            st.plotly_chart(
                gauge_fig,
                width="stretch",
                theme="streamlit",
                key="reliability_sqi_gauge",
                alt=f"Overall Signal Quality Index gauge showing {overall_sqi:.2f} out of 1.00 ({overall_tier} Reliability)",
            )
            with st.container(horizontal=True, horizontal_alignment="center"):
                st.badge(f"{overall_tier} Reliability (≥ {high_thr:.2f})", icon=tier_icon, color=tier_color)

    with kpi_grid_col:
        summary_kpis = [
            (
                "Estimated SNR",
                f"{ind['snr_db']} dB",
                "High signal clarity",
                ":material/tune:",
            ),
            (
                "R-Peak Detection Confidence",
                f"{ind['r_peak_confidence_pct']}%",
                "QRS detector agreement",
                ":material/monitor_heart:",
            ),
            (
                "Beat Morphology Consistency",
                f"{ind['beat_consistency']:.2f}",
                "Template correlation",
                ":material/ecg_heart:",
            ),
        ]
        kpi_cols = st.columns(3, gap="small")
        for idx, (col, (label, val, desc, icon)) in enumerate(zip(kpi_cols, summary_kpis)):
            with col:
                with st.container(border=True, height="stretch", key=f"reliability_kpi_card_{idx}"):
                    st.metric(
                        label=label,
                        value=val,
                        delta=desc,
                        delta_color="off",
                        icon=icon,
                        border=False,
                    )

        st.space("small")

        # Signal Quality & Artifact Breakdown with progress bars.
        with st.container(border=True, key="reliability_breakdown_card"):
            st.markdown("**:material/analytics: Signal quality & artifact breakdown**")
            b_col1, b_col2 = st.columns(2, gap="medium")

            with b_col1:
                st.markdown(
                    f"**Baseline Wander Index:** `{ind['baseline_wander_mv']} mV` "
                    f"({ind['baseline_wander_label']})"
                )
                # Normalize 0.00–0.50 mV drift to a visual severity bar.
                st.progress(min(float(ind["baseline_wander_mv"]) / 0.50, 1.0))

                st.markdown(
                    f"**High-Frequency / EMG Noise:** `{ind['emg_noise_mv']} mV` "
                    f"({ind['emg_noise_label']})"
                )
                st.progress(min(float(ind["emg_noise_mv"]) / 0.25, 1.0))

            with b_col2:
                st.markdown(
                    f"**Waveform Delineation Confidence:** `{ind['delineation_confidence_pct']}%`"
                )
                st.progress(min(float(ind["delineation_confidence_pct"]) / 100.0, 1.0))

                st.markdown(
                    f"**Beat-to-Beat Consistency:** `{float(ind['beat_consistency']) * 100:.0f}%`"
                )
                st.progress(min(float(ind["beat_consistency"]), 1.0))

    st.space("small")

    # Interactive Plotly Visualizations: 12-Lead Quality & Feature-Level Reliability.
    lead_col, feat_col = st.columns(2, gap="medium")

    with lead_col:
        with st.container(border=True, height="stretch", key="reliability_lead_card"):
            hdr_l, mode_l = st.columns([1.3, 1.0], vertical_alignment="center")
            with hdr_l:
                st.markdown("**:material/grid_view: 12-lead signal quality**")
            with mode_l:
                lead_chart_mode = st.segmented_control(
                    "Lead chart view",
                    options=["Bar Chart", "Heatmap"],
                    default="Bar Chart",
                    label_visibility="collapsed",
                    key="reliability_lead_chart_mode",
                )
                if lead_chart_mode is None:
                    lead_chart_mode = "Bar Chart"

            lead_fig = build_lead_quality_figure(rel, lead_chart_mode)
            st.plotly_chart(
                lead_fig,
                width="stretch",
                theme="streamlit",
                key="reliability_lead_plotly_chart",
                alt=f"12-lead signal quality {lead_chart_mode.lower()} across Lead I to V6",
            )
            st.caption(
                f"Thresholds: High ≥ {high_thr:.2f} (teal), Moderate {mod_thr:.2f}–{high_thr - 0.01:.2f} "
                f"(amber), Low < {mod_thr:.2f} (red)."
            )

    with feat_col:
        with st.container(border=True, height="stretch", key="reliability_feature_card"):
            st.markdown("**:material/bar_chart: Feature-level reliability ranking**")
            st.caption("Extracted cardiac features ranked by signal-derived reliability score.")
            feat_fig = build_feature_reliability_figure(rel)
            st.plotly_chart(
                feat_fig,
                width="stretch",
                theme="streamlit",
                key="reliability_feature_plotly_chart",
                alt="Horizontal bar chart ranking cardiac features by reliability score",
            )
            st.caption(
                "Downstream reliability-guided models down-weight Low/Moderate tier features."
            )

    st.space("small")

    # Detailed Feature Reliability Table.
    with st.container(border=True, key="reliability_table_card"):
        st.markdown("**:material/table_chart: Detailed feature reliability breakdown**")
        st.caption(
            "Per-feature reliability scores, tier assignments, and artifact explanations."
        )
        st.dataframe(
            feature_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Reliability Score": st.column_config.ProgressColumn(
                    "Reliability Score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
            alt="Detailed feature reliability table with scores, tiers, and diagnostic artifact notes",
        )

        with st.expander("View 12-lead quality & artifact details", icon=":material/list:"):
            st.dataframe(
                lead_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Quality Score": st.column_config.NumberColumn(format="%.2f"),
                    "SNR (dB)": st.column_config.NumberColumn(format="%.1f"),
                },
                alt="12-lead signal quality scores, SNR values, and dominant artifacts",
            )


def render_model_results_page(page: PageConfig) -> None:
    """Render the Stage 6 Model Results and Prediction Dashboard page."""
    results = get_demo_model_results()
    pred_df = results["model_predictions"]
    summary_df = results["summary_table"]

    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.badge("Research Prototype (Non-Diagnostic)", icon=":material/science:", color="orange")
            if results["is_synthetic"]:
                st.badge("Demonstration Data", icon=":material/neurology:", color="blue")

    st.warning(
        "**Research Prototype (Non-Diagnostic) & Demonstration Data Only:** All model "
        "predictions, superclass probabilities, benchmark metrics, and attribution weights "
        "below are synthetic placeholders (`is_synthetic=True`). This system is NOT intended "
        "for clinical diagnosis. Member 2's trained pipelines will connect in Stage 8.",
        title="Demonstration Data & Non-Diagnostic Notice",
        icon=":material/warning:",
    )

    # Top 3-Column Model Comparison Cards.
    st.markdown("#### Model prediction comparison")
    card_cols = st.columns(3, gap="medium")
    for idx, (col, (_, row)) in enumerate(zip(card_cols, pred_df.iterrows())):
        model_name = str(row["Model"])
        pred_class = str(row["Predicted Class"])
        pred_desc = str(row["Predicted Description"])
        conf = float(row["Confidence Score"])
        auroc = float(row["AUROC"])
        f1 = float(row["Macro F1-Score"])
        is_proposed = "Proposed" in model_name

        with col:
            with st.container(border=True, height="stretch", key=f"model_card_{idx}"):
                with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                    st.markdown(f"**{model_name}**")
                    st.badge(
                        f"AUROC {auroc:.2f} · F1 {f1:.2f}",
                        color="green" if is_proposed else "blue",
                    )

                st.metric(
                    label="Predicted Superclass",
                    value=f"{pred_class} ({pred_desc})",
                    delta=f"Confidence: {conf * 100:.0f}% · {row['Reliability Gate']}",
                    delta_color="off",
                    border=False,
                )
                st.caption(str(row["Notes"]))

    st.info(
        results["reliability_adjustment_note"],
        title="Reliability-Adjusted Confidence Summary",
        icon=":material/verified_user:",
    )

    st.space("small")

    # Row 1 of Interactive Plotly Charts: Class Probabilities & Benchmark Metrics.
    prob_col, bench_col = st.columns(2, gap="medium")
    with prob_col:
        with st.container(border=True, height="stretch", key="model_prob_card"):
            st.markdown("**:material/bar_chart: Class probability comparison (PTB-XL superclasses)**")
            st.caption("Predicted probability across NORM, MI, STTC, CD, and HYP for all three pipelines.")
            prob_fig = build_class_probability_figure(results)
            st.plotly_chart(
                prob_fig,
                width="stretch",
                theme="streamlit",
                key="model_prob_plotly_chart",
                alt="Grouped bar chart comparing class probabilities across three ECG models",
            )

    with bench_col:
        with st.container(border=True, height="stretch", key="model_bench_card"):
            st.markdown("**:material/analytics: Benchmark evaluation performance**")
            st.caption("Comparison of Accuracy, Macro F1-Score, AUROC, Sensitivity, and Specificity.")
            bench_fig = build_benchmark_performance_figure(results)
            st.plotly_chart(
                bench_fig,
                width="stretch",
                theme="streamlit",
                key="model_bench_plotly_chart",
                alt="Grouped bar chart comparing benchmark evaluation metrics across three ECG models",
            )

    st.space("small")

    # Row 2: Confusion Matrix Heatmap & Explainability / Feature Attribution Panel.
    cm_col, explain_col = st.columns([1.05, 1.35], gap="medium")
    with cm_col:
        with st.container(border=True, height="stretch", key="model_cm_card"):
            st.markdown("**:material/grid_view: Confusion matrix (Reliability-Guided Model)**")
            st.caption("Sample 5×5 evaluation matrix across PTB-XL diagnostic superclasses.")
            cm_fig = build_confusion_matrix_figure(results)
            st.plotly_chart(
                cm_fig,
                width="stretch",
                theme="streamlit",
                key="model_cm_plotly_chart",
                alt="5x5 confusion matrix heatmap for the Reliability-Guided Hybrid ECG model",
            )

    with explain_col:
        with st.container(border=True, height="stretch", key="model_explain_card_main"):
            hdr_exp, mode_exp = st.columns([1.2, 1.2], vertical_alignment="center")
            with hdr_exp:
                st.markdown("**:material/insights: Explainability & attribution**")
            with mode_exp:
                explain_mode = st.segmented_control(
                    "Attribution view",
                    options=["Feature Attributions (SHAP)", "Lead Importance (Grad-CAM)"],
                    default="Feature Attributions (SHAP)",
                    label_visibility="collapsed",
                    key="model_explain_mode",
                )
                if explain_mode is None:
                    explain_mode = "Feature Attributions (SHAP)"

            if explain_mode == "Feature Attributions (SHAP)":
                st.caption(
                    "High-reliability features (teal) drive the prediction while low-reliability "
                    "noisy ST features (red) are attenuated by the reliability gate."
                )
                exp_fig = build_feature_attribution_figure(results)
                alt_text = "Horizontal bar chart of SHAP-style feature attribution weights colored by reliability tier"
            else:
                st.caption(
                    "Lead-level importance weights showing clean leads (Lead II, I, V6) prioritized "
                    "over artifact-affected V2."
                )
                exp_fig = build_lead_attribution_figure(results)
                alt_text = "Bar chart of Grad-CAM style 12-lead importance weights colored by lead quality"

            st.plotly_chart(
                exp_fig,
                width="stretch",
                theme="streamlit",
                key="model_explain_plotly_chart",
                alt=alt_text,
            )

    st.space("small")

    # Summary Comparison Table + CSV Export.
    with st.container(border=True, key="model_table_card"):
        tbl_hdr, dl_col = st.columns([3, 1], vertical_alignment="center")
        with tbl_hdr:
            st.markdown("**:material/table_chart: Model comparison summary table**")
            st.caption("Consolidated per-record predictions, reliability gating status, and benchmark metrics.")
        with dl_col:
            csv_bytes = summary_df.to_csv(index=False).encode("utf-8")
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.download_button(
                    "Export CSV",
                    data=csv_bytes,
                    file_name="synthetic_model_comparison_summary.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="model_csv_download",
                )

        st.dataframe(
            summary_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Confidence Score": st.column_config.NumberColumn(format="%.2f"),
                "Accuracy": st.column_config.NumberColumn(format="%.2f"),
                "Macro F1-Score": st.column_config.NumberColumn(format="%.2f"),
                "AUROC": st.column_config.NumberColumn(format="%.2f"),
                "Sensitivity (Recall)": st.column_config.NumberColumn(format="%.2f"),
                "Specificity": st.column_config.NumberColumn(format="%.2f"),
            },
            alt="Summary comparison table of Conventional ML, Standard 1D-CNN, and Reliability-Guided Hybrid models",
        )


# ---------------------------------------------------------------------------
# 5. Application Entry Point
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model_bundle_cached() -> ECGModelBundle:
    """Load and validate available trained artifacts once per Streamlit process."""
    return ECGModelBundle()


def _available_local_ecgs() -> list[Path]:
    processed = Path(__file__).resolve().parent / "data" / "processed"
    return sorted(processed.rglob("*_preprocessed.npz")) if processed.is_dir() else []


def _valid_interval_values(
    intervals: pd.DataFrame,
    value_column: str,
    status_column: str,
) -> np.ndarray:
    values = pd.to_numeric(intervals[value_column], errors="coerce")
    valid = intervals[status_column].astype(str).str.lower().isin({"valid", "available"})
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
        ) if "r_peak_sample" in intervals.columns else 0,
    }


def _render_integrated_app() -> None:
    """Render the upload-first application using the real inference pipeline."""
    st.title("Quality-Aware 12-Lead ECG Analysis")
    st.caption(
        "Research prototype for waveform-derived features, signal quality, and "
        "reliability-guided cardiac abnormality detection."
    )
    st.warning(
        "Research use only — not for diagnosis or treatment. The classifiers were "
        "evaluated on PTB-XL and have not been externally validated.",
        icon=":material/science:",
    )

    local_paths = _available_local_ecgs()
    with st.sidebar:
        st.subheader("ECG input")
        source_mode = st.radio(
            "Choose input source",
            ["Upload ECG", "Local processed record"],
            index=0,
            disabled=not local_paths,
        )
        upload = None
        selected_path: Path | None = None
        csv_fs = 500.0
        if source_mode == "Upload ECG":
            upload = st.file_uploader(
                "NPZ or CSV, standard 12 leads",
                type=["npz", "csv"],
                help=(
                    "Requires 5000 samples at 500 Hz. CSV columns must be the "
                    "standard 12 leads and contain physical values in mV."
                ),
            )
            if upload is not None and Path(upload.name).suffix.lower() == ".csv":
                csv_fs = st.number_input(
                    "CSV sampling rate (Hz)",
                    min_value=1.0,
                    value=500.0,
                    step=1.0,
                )
        elif local_paths:
            selected_path = st.selectbox(
                "Available processed ECG",
                local_paths,
                format_func=lambda path: str(path.relative_to(Path(__file__).resolve().parent)),
            )
        st.caption("Accepted model input: 10 s · 500 Hz · 12 standard leads · mV.")
        st.caption("The dashboard never downloads PTB-XL.")

    source_bytes: bytes | None = None
    source_name = ""
    if upload is not None:
        source_bytes = upload.getvalue()
        source_name = upload.name
    elif selected_path is not None:
        source_bytes = selected_path.read_bytes()
        source_name = selected_path.name

    source_key = (
        hashlib.sha256(source_bytes).hexdigest() + f":{csv_fs}"
        if source_bytes is not None
        else None
    )
    if st.session_state.get("analysis_source_key") != source_key:
        st.session_state.pop("ecg_analysis", None)
        st.session_state.pop("ecg_predictions", None)
        st.session_state["analysis_source_key"] = source_key

    if st.button(
        "Analyze ECG",
        type="primary",
        width="stretch",
        disabled=source_bytes is None,
    ):
        try:
            signal, fs, leads = load_uploaded_ecg(
                source_bytes or b"",
                source_name,
                sampling_rate_hz=csv_fs if source_name.lower().endswith(".csv") else None,
            )
            analysis = analyze_ecg_signal(
                signal,
                fs,
                leads,
                record_id=Path(source_name).stem,
            )
            models = get_model_bundle_cached()
            predictions = models.predict_all(
                analysis.model_features,
                analysis.raw_signal,
                analysis.sampling_rate,
                reliability_score=analysis.reliability_score,
            )
        except (ImportError, FileNotFoundError, KeyError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"ECG analysis failed: {type(exc).__name__}: {exc}")
        else:
            st.session_state["ecg_analysis"] = analysis
            st.session_state["ecg_predictions"] = predictions
            st.session_state["analysis_record_name"] = source_name

    page = st.sidebar.radio(
        "Dashboard",
        ["Overview", "ECG Viewer", "Features", "Signal Quality", "Model Results", "Evaluation"],
    )
    analysis = st.session_state.get("ecg_analysis")
    predictions = st.session_state.get("ecg_predictions")
    record_name = st.session_state.get("analysis_record_name", source_name)

    if analysis is None or predictions is None:
        st.info(
            "Upload an ECG or choose a local processed record, then select **Analyze ECG**. "
            "No synthetic features, quality scores, or predictions are shown."
        )
        return

    st.caption(f"Analyzed input: `{record_name}`")
    if page == "Overview":
        metrics = _summary_features(analysis)
        reliability_score = analysis.reliability_score
        cols = st.columns(4)
        for col, label, key, unit in zip(
            cols,
            ["Heart rate", "PR interval", "QRS duration", "QTc (Bazett)"],
            ["heart_rate_bpm", "pr_interval_ms", "qrs_duration_ms", "qtc_bazett_ms"],
            ["bpm", "ms", "ms", "ms"],
        ):
            value = metrics[key]
            col.metric(label, "Unavailable" if value is None else f"{value:.1f} {unit}")
        st.metric("Record reliability", f"{reliability_score:.2f} / 1.00")
        st.write(
            "Signal and feature metrics are computed from this waveform. Intervals "
            "are shown only when the delineation pipeline validates them."
        )
        st.markdown("**Pipeline**: input → filtering → delineation/features → "
                    "signal quality/reliability → model inference.")
        st.caption(
            "The feature and reliability-guided XGBoost use serialized trained feature "
            "order and the measured record reliability score. The CNN receives filtered "
            "raw ECG using its saved 500 Hz preprocessing contract."
        )
    elif page == "ECG Viewer":
        st.subheader("12-lead ECG viewer")
        signal_mode = st.radio("Signal", ["Raw", "Filtered"], horizontal=True)
        selected_leads = st.multiselect(
            "Leads", list(analysis.lead_names), default=["II", "V1", "V5"]
        )
        data = analysis.raw_signal if signal_mode == "Raw" else analysis.filtered_signal
        if selected_leads:
            rows = len(selected_leads)
            fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.02)
            time = np.arange(data.shape[0]) / analysis.sampling_rate
            for row, lead in enumerate(selected_leads, start=1):
                col = analysis.lead_names.index(lead)
                fig.add_trace(
                    go.Scatter(x=time, y=data[:, col], mode="lines", name=lead),
                    row=row,
                    col=1,
                )
                fig.update_yaxes(title_text=f"{lead} (mV)", row=row, col=1)
            fig.update_xaxes(title_text="Time (s)", row=rows, col=1)
            fig.update_layout(height=max(260, 190 * rows), showlegend=False, margin=dict(t=25, b=35))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Select one or more leads to display.")
    elif page == "Features":
        st.subheader("Waveform-derived features")
        metrics = _summary_features(analysis)
        cols = st.columns(5)
        for col, label, key, unit in zip(
            cols,
            ["Heart rate", "PR", "QRS", "QT", "QTc (Bazett)"],
            ["heart_rate_bpm", "pr_interval_ms", "qrs_duration_ms", "qt_interval_ms", "qtc_bazett_ms"],
            ["bpm", "ms", "ms", "ms", "ms"],
        ):
            value = metrics[key]
            col.metric(label, "Unavailable" if value is None else f"{value:.1f} {unit}")
        st.caption(f"Valid RR intervals: {metrics['valid_rr_count']}; detected R peaks: {metrics['detected_r_peaks']}.")
        st.dataframe(analysis.intervals, hide_index=True, width="stretch")
        st.markdown("**Lead-wise amplitude and spectral features**")
        model_row = analysis.model_features.iloc[0]
        lead_features = pd.DataFrame(
            [
                {
                    "Lead": lead,
                    "Mean amplitude (mV)": model_row[f"lead_{lead}_mean_amplitude_mv"],
                    "Standard deviation (mV)": model_row[f"lead_{lead}_standard_deviation_mv"],
                    "RMS amplitude (mV)": model_row[f"lead_{lead}_rms_amplitude_mv"],
                    "Dominant frequency (Hz)": model_row[f"lead_{lead}_dominant_frequency_hz"],
                    "Spectral entropy": model_row[f"lead_{lead}_spectral_entropy_normalized"],
                    "Total spectral power (mV²)": model_row[f"lead_{lead}_total_spectral_power_mv2"],
                }
                for lead in analysis.lead_names
            ]
        )
        st.dataframe(lead_features, hide_index=True, width="stretch")
        st.markdown("**Exploratory time-domain HRV**")
        st.dataframe(pd.DataFrame([analysis.hrv_features]), hide_index=True, width="stretch")
        st.download_button(
            "Download interval measurements",
            analysis.intervals.to_csv(index=False).encode("utf-8"),
            file_name="ecg_intervals.csv",
            mime="text/csv",
        )
    elif page == "Signal Quality":
        st.subheader("Signal quality and reliability")
        st.metric("Overall reliability score", f"{analysis.reliability_score:.2f} / 1.00")
        st.caption(
            "Heuristic score: 0.30 × mean lead score + 0.70 × feature composite; "
            "the feature composite weights per-lead features 0.40, HRV 0.20, "
            "and interval features 0.40. Not clinically validated."
        )
        st.dataframe(analysis.quality_report, hide_index=True, width="stretch")
        st.dataframe(analysis.lead_reliability, hide_index=True, width="stretch")
        st.dataframe(analysis.feature_reliability, hide_index=True, width="stretch")
    elif page == "Model Results":
        st.subheader("Research model outputs")
        primary = predictions["reliability_guided_xgboost_full"]
        primary_probabilities = primary["probabilities"][0]
        primary_predictions = primary["predictions"][0]
        abnormal_positive = [
            name for name, positive in primary_predictions.items()
            if name != "NORM" and positive
        ]
        if analysis.reliability_score < 0.50:
            risk = "Moderate"
            reason = "Reliability below 0.50; outputs require caution."
        elif len(abnormal_positive) >= 2:
            risk = "High"
            reason = "At least two non-NORM classes crossed their saved thresholds."
        elif abnormal_positive:
            risk = "Moderate"
            reason = "One non-NORM class crossed its saved threshold."
        else:
            risk = "Low"
            reason = "No non-NORM class crossed its saved threshold."
        st.metric("Research triage category", risk)
        st.caption(
            f"{reason} Thresholds are model-specific and these heuristic bands "
            "are not clinical risk estimates."
        )
        st.caption(
            "Research triage rules: Low = no positive non-NORM class and reliability ≥ 0.50; "
            "Moderate = one positive class or reliability < 0.50; High = at least two "
            "positive non-NORM classes and reliability ≥ 0.50."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": name,
                        "Class": class_name,
                        "Probability (uncalibrated)": output["probabilities"][0][class_name],
                        "Threshold": output["thresholds"][class_name],
                        "Threshold positive": output["predictions"][0][class_name],
                    }
                    for name, output in predictions.items()
                    for class_name in output["class_names"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Models loaded from saved artifacts: " + ", ".join(sorted(predictions))
            + ". Random Forest is omitted because its saved artifact is absent."
        )
    else:
        st.subheader("Held-out evaluation reports")
        reports = [
            ("XGBoost", "xgboost_report.json"),
            ("Reliability-guided XGBoost", "reliability_guided_report.json"),
            ("Reliability-guided XGBoost (full)", "reliability_guided_full_report.json"),
            ("1D CNN", "cnn_training_report.json"),
        ]
        rows = []
        report_dir = Path(__file__).resolve().parent / "reports"
        for model_name, filename in reports:
            path = report_dir / filename
            if not path.is_file():
                continue
            report = json.loads(path.read_text(encoding="utf-8"))
            metrics = report.get("test_metrics", {})
            rows.append(
                {
                    "Model": model_name,
                    "Test records": metrics.get("num_samples"),
                    "Macro F1": metrics.get("macro_f1"),
                    "Macro AUROC": metrics.get("macro_auroc"),
                    "Macro sensitivity": metrics.get("macro_sensitivity"),
                    "Macro specificity": metrics.get("macro_specificity"),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Values are read from saved held-out test reports; they are not computed on this uploaded record.")
        else:
            st.info("No held-out evaluation reports are available.")


def main() -> None:
    """Initialize state, render shared chrome, and route to the active page."""
    _render_integrated_app()


if __name__ == "__main__":
    main()
