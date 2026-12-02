"""Stage 3 Streamlit Dashboard Entry Point.

Project: Quality-Aware 12-Lead ECG Feature Extraction and
Reliability-Guided Cardiac Abnormality Detection Using Deep Learning.

Role: Member 3 — Web Application, Dashboard, and Integration.

Stage 3 adds an interactive 12-lead ECG waveform viewer using Plotly and a
clearly labeled synthetic 500 Hz, 10-second demonstration signal, while
preserving the existing dashboard design, sidebar navigation, and placeholders.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.ecg_demo_data import (
    ALL_12_LEADS,
    ClinicalFeaturesContract,
    ECGRecordingContract,
    LIMB_LEADS,
    PRECORDIAL_LEADS,
    generate_demo_clinical_features,
    generate_synthetic_12_lead_ecg,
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
        [class*="st-key-feature_table_card"] {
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


def render_sidebar() -> str:
    """Render the redesigned sidebar with project identity and navigation."""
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

        # Scope reminder card at the bottom of the sidebar.
        with st.container(border=True, key="sidebar_status_card"):
            st.caption("**Stage 3 Status**")
            st.caption(
                "ECG Viewer active with synthetic 500 Hz demo data. "
                "Preprocessing, feature scoring, and ML models remain disconnected."
            )

    return st.session_state["active_page"]


def render_kpi_row() -> None:
    """Render four rounded placeholder metric cards on the Overview page."""
    st.subheader("System indicators", anchor=False)
    st.caption(
        "Placeholder status only — no PTB-XL recordings, extracted features, "
        "signal quality indices, or model predictions are loaded in Stage 2."
    )

    kpis = [
        (
            "Total ECG Records",
            "0 (Placeholder)",
            "Awaiting dataset",
            ":material/database:",
            "Will show loaded PTB-XL recording count once data loading is integrated.",
        ),
        (
            "Features Extracted",
            "0 (Placeholder)",
            "Not computed",
            ":material/analytics:",
            "Will display extracted morphological and HRV feature count.",
        ),
        (
            "Signal Quality",
            "N/A (Placeholder)",
            "Not evaluated",
            ":material/verified_user:",
            "Will report signal quality index (SQI) summary after quality assessment.",
        ),
        (
            "Model Pipeline Status",
            "Standby",
            "Stage 2 UI only",
            ":material/neurology:",
            "Deep learning inference pipeline is not connected yet.",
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
def render_overview_page() -> None:
    """Render the redesigned Overview page."""
    with st.container(border=True, key="overview_welcome_card"):
        st.subheader("Welcome to the research workspace", icon=":material/dashboard:", anchor=False)
        st.write(
            "This dashboard serves as the central interface for inspecting 12-lead ECG "
            "signals, signal quality indices, extracted clinical features, and "
            "reliability-guided abnormality predictions. Use the sidebar to preview "
            "each planned module layout."
        )

    st.space("small")
    render_kpi_row()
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


def render_ecg_viewer_page(page: PageConfig) -> None:
    """Render the Stage 3 interactive 12-lead synthetic ECG waveform viewer."""
    recording = get_demo_ecg_recording()
    fs = recording["sampling_rate"]
    duration_sec = recording["duration_sec"]
    total_samples = len(recording["signals"])
    all_leads = recording["leads"]

    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            badge_text = "Synthetic Demonstration Data" if recording["is_synthetic"] else "PTB-XL Recording"
            st.badge(badge_text, icon=":material/science:", color="green")

    # Explicit disclaimer when displaying synthetic demonstration signals.
    if recording["is_synthetic"]:
        st.warning(
            "This viewer currently displays **Synthetic Demonstration Data** "
            f"({duration_sec:.1f} s at {fs} Hz). It is **NOT** a real patient "
            "recording and does not represent clinical measurements or diagnostic output.",
            title="Synthetic Demonstration Data Only",
            icon=":material/warning:",
        )

    # Interactive controls card.
    with st.container(border=True, key="ecg_controls_card"):
        st.markdown("**:material/tune: Viewer controls**")
        mode_col, leads_col = st.columns([1.2, 1.8], vertical_alignment="top")
        with mode_col:
            view_mode = st.segmented_control(
                "View mode",
                options=[VIEW_MODE_STANDARD, VIEW_MODE_FOCUSED],
                key="ecg_view_mode",
                help="Switch between the full 2×6 clinical 12-lead grid and focused lead inspection.",
            )
            if view_mode is None:
                view_mode = VIEW_MODE_STANDARD
        with leads_col:
            focused_leads = st.multiselect(
                "Lead selector (used in Focused Inspection mode)",
                options=all_leads,
                key="ecg_focused_leads",
                help="Select one or more leads for detailed inspection in Focused mode.",
            )

        time_col, gain_col = st.columns([2, 1], vertical_alignment="center")
        with time_col:
            time_window = st.slider(
                "Time window / zoom (seconds)",
                min_value=0.0,
                max_value=duration_sec,
                value=(0.0, 2.5),
                step=0.25,
                key="ecg_time_window",
                help="Set the initial visible window; pan or zoom interactively inside the plot up to 10.0 s.",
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


def render_feature_analysis_page(page: PageConfig) -> None:
    """Render the Stage 4 interactive ECG Feature Analysis page."""
    features_payload = get_demo_clinical_features()
    gm = features_payload["global_metrics"]
    global_df = features_payload["global_summary"]
    lead_df = features_payload["lead_features"]
    st_threshold = float(features_payload["st_threshold_mv"])

    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            badge_label = (
                "Demonstration Data · Synthetic"
                if features_payload["is_synthetic"]
                else "Extracted Features"
            )
            st.badge(badge_label, icon=":material/analytics:", color="green")

    if features_payload["is_synthetic"]:
        st.warning(
            "All timing intervals, wave amplitudes, and ST deviations below are "
            "**synthetic demonstration placeholder features**. They are NOT extracted "
            "from a real patient recording. NeuroKit2/SciPy extraction will connect in Stage 7.",
            title="Demonstration Data Only",
            icon=":material/warning:",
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


def render_placeholder_page(page: PageConfig) -> None:
    """Render a consistent, structured empty-state layout for future pages."""
    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.badge("Placeholder · Future Integration", icon=":material/pending:", color="blue")

    with st.container(border=True, key=f"empty_state_{page.slug}"):
        st.markdown(f"**{page.icon} Module status: Awaiting integration**")
        st.write(page.empty_state_note)

    st.space("small")

    left_col, right_col = st.columns(2, gap="medium")
    with left_col:
        with st.container(border=True, height="stretch", key=f"preview_left_{page.slug}"):
            st.markdown("**:material/tune: Planned controls & inputs**")
            for item in page.planned_inputs:
                st.markdown(f"- {item}")

    with right_col:
        with st.container(border=True, height="stretch", key=f"preview_right_{page.slug}"):
            st.markdown("**:material/assessment: Planned visualization panels**")
            for item in page.planned_outputs:
                st.markdown(f"- {item}")


# ---------------------------------------------------------------------------
# 5. Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Initialize state, render shared chrome, and route to the active page."""
    _init_session_state()
    apply_subtle_card_shadows()

    selected_page_name = render_sidebar()
    render_app_header()
    st.space("small")

    active_page = PAGE_LOOKUP[selected_page_name]
    if active_page.name == "Overview":
        render_overview_page()
    elif active_page.name == "ECG Viewer":
        render_ecg_viewer_page(active_page)
    elif active_page.name == "Feature Analysis":
        render_feature_analysis_page(active_page)
    else:
        render_placeholder_page(active_page)


if __name__ == "__main__":
    main()
