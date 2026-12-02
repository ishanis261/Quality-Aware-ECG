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
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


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
        [class*="st-key-ecg_plot_card"] {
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

LIMB_LEADS: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF")
PRECORDIAL_LEADS: tuple[str, ...] = ("V1", "V2", "V3", "V4", "V5", "V6")
ALL_12_LEADS: tuple[str, ...] = LIMB_LEADS + PRECORDIAL_LEADS

DEMO_SAMPLING_FREQUENCY_HZ = 500
DEMO_DURATION_SECONDS = 10.0
DEMO_BASE_Y_HALF_SPAN_MV = 1.6

# Relative P, Q, R, S, T wave amplitudes (in mV) per lead for synthetic demo only.
_SYNTHETIC_LEAD_WEIGHTS: dict[str, tuple[float, float, float, float, float]] = {
    "I": (0.10, -0.06, 0.72, -0.10, 0.22),
    "II": (0.14, -0.08, 1.10, -0.14, 0.30),
    "III": (0.05, -0.04, 0.42, -0.08, 0.12),
    "aVR": (-0.11, 0.06, -0.88, 0.12, -0.24),
    "aVL": (0.06, -0.05, 0.40, -0.09, 0.14),
    "aVF": (0.09, -0.06, 0.76, -0.11, 0.21),
    "V1": (0.04, 0.00, 0.26, -0.95, -0.08),
    "V2": (0.06, 0.00, 0.52, -0.82, 0.24),
    "V3": (0.08, -0.03, 0.85, -0.45, 0.32),
    "V4": (0.10, -0.06, 1.22, -0.22, 0.34),
    "V5": (0.10, -0.07, 1.12, -0.12, 0.28),
    "V6": (0.09, -0.06, 0.90, -0.08, 0.24),
}


def _init_session_state() -> None:
    """Initialize session state keys cleanly in one place."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"
    if "ecg_selected_leads" not in st.session_state:
        st.session_state["ecg_selected_leads"] = list(ALL_12_LEADS)
    if "ecg_lead_preset" not in st.session_state:
        st.session_state["ecg_lead_preset"] = "All 12 leads"


def _set_active_page(page_name: str) -> None:
    """Callback to switch the active dashboard section."""
    st.session_state["active_page"] = page_name


def _apply_lead_preset() -> None:
    """Update selected leads when the quick preset control changes."""
    preset = st.session_state.get("ecg_lead_preset")
    if preset == "All 12 leads":
        st.session_state["ecg_selected_leads"] = list(ALL_12_LEADS)
    elif preset == "Limb (I–aVF)":
        st.session_state["ecg_selected_leads"] = list(LIMB_LEADS)
    elif preset == "Precordial (V1–V6)":
        st.session_state["ecg_selected_leads"] = list(PRECORDIAL_LEADS)


def _sync_preset_from_multiselect() -> None:
    """Keep the preset indicator aligned when leads are toggled manually."""
    selected = tuple(st.session_state.get("ecg_selected_leads", ()))
    if selected == ALL_12_LEADS:
        st.session_state["ecg_lead_preset"] = "All 12 leads"
    elif selected == LIMB_LEADS:
        st.session_state["ecg_lead_preset"] = "Limb (I–aVF)"
    elif selected == PRECORDIAL_LEADS:
        st.session_state["ecg_lead_preset"] = "Precordial (V1–V6)"
    else:
        st.session_state["ecg_lead_preset"] = "Custom"


# ---------------------------------------------------------------------------
# 3. Synthetic ECG Signal Generation & Plotly Visualization Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def generate_synthetic_12_lead_ecg(
    duration_seconds: float = DEMO_DURATION_SECONDS,
    sampling_frequency: int = DEMO_SAMPLING_FREQUENCY_HZ,
    heart_rate_bpm: float = 72.0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate a synthetic 12-lead ECG demonstration recording.

    This produces mathematically synthesized P-QRS-T waveforms for UI testing
    only. It does NOT represent a real patient recording or clinical data.
    """
    num_samples = int(round(duration_seconds * sampling_frequency))
    time_seconds = np.arange(num_samples, dtype=np.float64) / float(sampling_frequency)

    rr_interval = 60.0 / heart_rate_bpm
    beat_centers = np.arange(0.45, duration_seconds + rr_interval, rr_interval)

    # Accumulate normalized P, Q, R, S, and T template waves across cardiac cycles.
    p_wave = np.zeros_like(time_seconds)
    q_wave = np.zeros_like(time_seconds)
    r_wave = np.zeros_like(time_seconds)
    s_wave = np.zeros_like(time_seconds)
    t_wave = np.zeros_like(time_seconds)

    for beat_t in beat_centers:
        dt = time_seconds - beat_t
        p_wave += np.exp(-0.5 * ((dt + 0.16) / 0.026) ** 2)
        q_wave += np.exp(-0.5 * ((dt + 0.030) / 0.009) ** 2)
        r_wave += np.exp(-0.5 * (dt / 0.011) ** 2)
        s_wave += np.exp(-0.5 * ((dt - 0.030) / 0.011) ** 2)
        t_wave += np.exp(-0.5 * ((dt - 0.22) / 0.052) ** 2)

    rng = np.random.default_rng(42)
    lead_series: dict[str, np.ndarray] = {}
    for idx, lead_name in enumerate(ALL_12_LEADS):
        p_amp, q_amp, r_amp, s_amp, t_amp = _SYNTHETIC_LEAD_WEIGHTS[lead_name]
        baseline_drift = 0.015 * np.sin(2.0 * np.pi * 0.22 * time_seconds + idx * 0.4)
        micro_noise = 0.008 * rng.standard_normal(num_samples)
        waveform = (
            p_amp * p_wave
            + q_amp * q_wave
            + r_amp * r_wave
            + s_amp * s_wave
            + t_amp * t_wave
            + baseline_drift
            + micro_noise
        )
        lead_series[lead_name] = waveform

    return time_seconds, pd.DataFrame(lead_series)


def build_12_lead_ecg_figure(
    time_seconds: np.ndarray,
    signals_df: pd.DataFrame,
    selected_leads: list[str] | tuple[str, ...],
    time_window: tuple[float, float],
    amplitude_gain: float = 1.0,
) -> go.Figure:
    """Build an interactive two-column 12-lead Plotly ECG figure.

    Left column displays selected limb/augmented leads (I, II, III, aVR, aVL, aVF).
    Right column displays selected precordial leads (V1, V2, V3, V4, V5, V6).
    """
    selected_set = set(selected_leads)
    left_leads = [lead for lead in LIMB_LEADS if lead in selected_set]
    right_leads = [lead for lead in PRECORDIAL_LEADS if lead in selected_set]

    n_rows = max(len(left_leads), len(right_leads), 1)
    start_s, end_s = time_window
    mask = (time_seconds >= start_s) & (time_seconds <= end_s)
    window_time = time_seconds[mask]

    # Build subplot titles in row-major order (left column, right column).
    subplot_titles: list[str] = []
    for row_idx in range(n_rows):
        left_title = f"Lead {left_leads[row_idx]}" if row_idx < len(left_leads) else ""
        right_title = f"Lead {right_leads[row_idx]}" if row_idx < len(right_leads) else ""
        subplot_titles.extend([left_title, right_title])

    vertical_gap = 0.06 if n_rows > 1 else 0.1
    fig = make_subplots(
        rows=n_rows,
        cols=2,
        shared_xaxes=True,
        vertical_spacing=vertical_gap,
        horizontal_spacing=0.07,
        subplot_titles=subplot_titles,
    )

    y_half_span = DEMO_BASE_Y_HALF_SPAN_MV / amplitude_gain
    window_span = max(end_s - start_s, 0.2)
    major_x_dtick = 0.2 if window_span <= 5.0 else 0.5
    minor_x_dtick = 0.04 if window_span <= 5.0 else 0.1
    major_y_dtick = 0.5 if y_half_span >= 0.9 else 0.25
    minor_y_dtick = 0.1 if y_half_span >= 0.9 else 0.05

    major_grid_color = "rgba(239, 68, 68, 0.24)"
    minor_grid_color = "rgba(239, 68, 68, 0.10)"

    def _add_lead_trace(lead_name: str, row_num: int, col_num: int, is_bottom: bool) -> None:
        lead_values = signals_df[lead_name].to_numpy()[mask]
        fig.add_trace(
            go.Scatter(
                x=window_time,
                y=lead_values,
                mode="lines",
                name=f"Lead {lead_name}",
                line=dict(color="#2DD4BF", width=1.6),
                hovertemplate=(
                    f"<b>Lead {lead_name}</b><br>"
                    "Time: %{x:.3f} s<br>"
                    "Amplitude: %{y:.3f} mV"
                    "<extra></extra>"
                ),
                showlegend=False,
            ),
            row=row_num,
            col=col_num,
        )

        fig.update_xaxes(
            range=[start_s, end_s],
            dtick=major_x_dtick,
            showgrid=True,
            gridcolor=major_grid_color,
            gridwidth=1,
            minor=dict(
                dtick=minor_x_dtick,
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
            dtick=major_y_dtick,
            showgrid=True,
            gridcolor=major_grid_color,
            gridwidth=1,
            minor=dict(
                dtick=minor_y_dtick,
                showgrid=True,
                gridcolor=minor_grid_color,
                gridwidth=0.6,
            ),
            title_text="Amplitude (mV)",
            zeroline=True,
            zerolinecolor="rgba(148, 163, 184, 0.35)",
            zerolinewidth=1,
            row=row_num,
            col=col_num,
        )

    for idx, lead_name in enumerate(left_leads):
        _add_lead_trace(
            lead_name=lead_name,
            row_num=idx + 1,
            col_num=1,
            is_bottom=(idx == len(left_leads) - 1),
        )

    for idx, lead_name in enumerate(right_leads):
        _add_lead_trace(
            lead_name=lead_name,
            row_num=idx + 1,
            col_num=2,
            is_bottom=(idx == len(right_leads) - 1),
        )

    # Hide axes on any empty subplot cells when columns have unequal lead counts.
    for row_idx in range(n_rows):
        if row_idx >= len(left_leads):
            fig.update_xaxes(visible=False, row=row_idx + 1, col=1)
            fig.update_yaxes(visible=False, row=row_idx + 1, col=1)
        if row_idx >= len(right_leads):
            fig.update_xaxes(visible=False, row=row_idx + 1, col=2)
            fig.update_yaxes(visible=False, row=row_idx + 1, col=2)

    fig.update_layout(
        height=max(320, n_rows * 175),
        margin=dict(l=55, r=25, t=42, b=45),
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
    title_col, status_col = st.columns([3, 1], vertical_alignment="center")
    with title_col:
        st.subheader(page.name, icon=page.icon, anchor=False)
        st.caption(page.subtitle)
    with status_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.badge("Synthetic Demo · 500 Hz", icon=":material/science:", color="green")

    # Explicit disclaimer that the displayed waveform is synthetic only.
    st.warning(
        "This viewer displays a **synthetic 12-lead ECG demonstration signal** "
        "(10 s at 500 Hz). It is **NOT** a real patient recording and does not "
        "represent actual clinical measurements or PTB-XL diagnostic data.",
        title="Synthetic demonstration data only",
        icon=":material/warning:",
    )

    # Generate cached 10-second, 500 Hz synthetic 12-lead ECG data.
    time_seconds, signals_df = generate_synthetic_12_lead_ecg(
        duration_seconds=DEMO_DURATION_SECONDS,
        sampling_frequency=DEMO_SAMPLING_FREQUENCY_HZ,
    )

    # Interactive controls card.
    with st.container(border=True, key="ecg_controls_card"):
        st.markdown("**:material/tune: Viewer controls**")
        preset_col, leads_col = st.columns([1, 2], vertical_alignment="top")
        with preset_col:
            st.segmented_control(
                "Lead group preset",
                options=["All 12 leads", "Limb (I–aVF)", "Precordial (V1–V6)", "Custom"],
                key="ecg_lead_preset",
                on_change=_apply_lead_preset,
                help="Quickly switch between all 12 leads, limb leads, or precordial leads.",
            )
        with leads_col:
            selected_leads = st.multiselect(
                "Select ECG leads to display",
                options=list(ALL_12_LEADS),
                key="ecg_selected_leads",
                on_change=_sync_preset_from_multiselect,
                help="Choose any subset of standard 12-lead channels.",
            )

        time_col, gain_col = st.columns([2, 1], vertical_alignment="center")
        with time_col:
            time_window = st.slider(
                "Time window (seconds)",
                min_value=0.0,
                max_value=DEMO_DURATION_SECONDS,
                value=(0.0, 5.0),
                step=0.5,
                key="ecg_time_window",
                help="Adjust the visible time window across the 10-second synthetic recording.",
            )
        with gain_col:
            amplitude_gain = st.select_slider(
                "Amplitude scaling (gain)",
                options=[0.5, 0.75, 1.0, 1.5, 2.0],
                value=1.0,
                format_func=lambda g: f"{g:g}x (±{DEMO_BASE_Y_HALF_SPAN_MV / g:.2f} mV)",
                key="ecg_amplitude_gain",
                help="Adjust vertical display scaling while keeping true mV values on the axis.",
            )

    start_s, end_s = time_window
    window_span = end_s - start_s
    num_window_samples = int(np.sum((time_seconds >= start_s) & (time_seconds <= end_s)))

    # Recording metadata strip showing sampling frequency and duration.
    meta_items = [
        ("Sampling Frequency", f"{DEMO_SAMPLING_FREQUENCY_HZ} Hz", "Synthetic demo"),
        ("Recording Duration", f"{DEMO_DURATION_SECONDS:.1f} s", f"{len(time_seconds):,} samples/lead"),
        ("Visible Window", f"{window_span:.1f} s", f"{num_window_samples:,} samples shown"),
        ("Leads Displayed", f"{len(selected_leads)} / 12", "Two-column 12-lead layout"),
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

    # Main 12-lead Plotly waveform display.
    with st.container(border=True, key="ecg_plot_card"):
        if not selected_leads:
            st.info(
                "Select at least one ECG lead above to display the waveform.",
                icon=":material/info:",
            )
            return

        if window_span <= 0:
            st.info(
                "Please select a time window with an end time greater than the start time.",
                icon=":material/info:",
            )
            return

        col_hdr_left, col_hdr_right = st.columns(2)
        with col_hdr_left:
            st.caption("**Left column:** Limb & Augmented Leads (`I, II, III, aVR, aVL, aVF`)")
        with col_hdr_right:
            st.caption("**Right column:** Precordial Leads (`V1, V2, V3, V4, V5, V6`)")

        fig = build_12_lead_ecg_figure(
            time_seconds=time_seconds,
            signals_df=signals_df,
            selected_leads=selected_leads,
            time_window=time_window,
            amplitude_gain=float(amplitude_gain),
        )
        st.plotly_chart(
            fig,
            width="stretch",
            theme="streamlit",
            key="ecg_12_lead_plotly_chart",
            alt=(
                "Interactive 12-lead synthetic ECG waveform viewer arranged in two "
                "columns with limb leads on the left and precordial leads on the right"
            ),
        )
        st.caption(
            "Tip: Drag horizontally on any waveform to zoom in time, double-click to "
            "reset, or hover to inspect time (s) and synthetic amplitude (mV)."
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
    else:
        render_placeholder_page(active_page)


if __name__ == "__main__":
    main()
