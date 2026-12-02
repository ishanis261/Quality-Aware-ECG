"""Stage 1 Streamlit Dashboard Entry Point.

Project: Quality-Aware 12-Lead ECG Feature Extraction and
Reliability-Guided Cardiac Abnormality Detection Using Deep Learning.

This file sets up the initial dashboard layout, sidebar navigation placeholders,
and a simple Overview page using clearly marked dummy metrics only.
"""

import streamlit as st


# ---------------------------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------------------------
# Configures browser tab title, layout width, and initial sidebar visibility.
st.set_page_config(
    page_title="Quality-Aware ECG Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# 2. Helper Functions for Page Views
# ---------------------------------------------------------------------------
def render_overview_page() -> None:
    """Render the main Overview page with a welcome message and dummy cards."""
    st.subheader("Overview")

    st.info(
        "Welcome to the **Quality-Aware ECG Analysis** dashboard. "
        "This Stage 1 prototype establishes the web interface layout for exploring "
        "12-lead ECG recordings, signal quality metrics, extracted clinical features, "
        "feature reliability scores, and deep learning abnormality predictions in later stages."
    )

    st.markdown("#### Placeholder Summary Metrics (Dummy Data Only)")
    st.caption(
        "Disclaimer: The values below are static dummy placeholders for layout "
        "demonstration only. They do not represent real ECG measurements, signal "
        "quality scores, or model predictions."
    )

    # Four clean placeholder metric cards arranged in a responsive row.
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="ECG Records Loaded (Dummy)",
            value="0",
            delta="Not connected",
            delta_color="off",
        )

    with col2:
        st.metric(
            label="Sample Signal Quality (Dummy)",
            value="0.85 SQI",
            delta="Placeholder",
            delta_color="off",
        )

    with col3:
        st.metric(
            label="Feature Reliability (Dummy)",
            value="92%",
            delta="Placeholder",
            delta_color="off",
        )

    with col4:
        st.metric(
            label="Model Pipeline Status (Dummy)",
            value="Standby",
            delta="Stage 1 UI only",
            delta_color="off",
        )

    st.divider()

    # Brief roadmap overview of what each sidebar tab will host later.
    st.markdown("#### Planned Dashboard Sections")
    left_col, right_col = st.columns(2)

    with left_col:
        st.markdown(
            """
            - **Overview:** Project summary, pipeline status, and high-level indicators.
            - **ECG Viewer:** Interactive 12-lead ECG waveform inspection (Stage 2+).
            - **Feature Analysis:** Extracted morphological and HRV feature summaries.
            """
        )

    with right_col:
        st.markdown(
            """
            - **Reliability Analysis:** Per-lead signal quality and feature reliability scoring.
            - **Model Results:** Reliability-guided cardiac abnormality detection outputs.
            """
        )


def render_placeholder_page(page_name: str, description: str) -> None:
    """Render a clean placeholder message for upcoming dashboard sections."""
    st.subheader(page_name)
    st.warning(
        f"**{page_name}** is currently a Stage 1 navigation placeholder. "
        "No ECG loading, signal processing, or model outputs are connected yet."
    )
    st.write(description)


# ---------------------------------------------------------------------------
# 3. Main Application Header & Sidebar Navigation
# ---------------------------------------------------------------------------
def main() -> None:
    """Build the Streamlit application header, sidebar, and active page view."""
    # Main title and research prototype subtitle.
    st.title("Quality-Aware ECG Analysis")
    st.markdown(
        "A research prototype for **ECG feature analysis** and "
        "**reliability-guided cardiac abnormality detection**."
    )
    st.divider()

    # Sidebar navigation menu with Stage 1 section placeholders.
    st.sidebar.title("Navigation")
    st.sidebar.caption("Stage 1: Prototype Layout")

    pages = [
        "Overview",
        "ECG Viewer",
        "Feature Analysis",
        "Reliability Analysis",
        "Model Results",
    ]
    selected_page = st.sidebar.radio(
        label="Select a section",
        options=pages,
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Status: UI skeleton only. Dataset loading, signal processing, and "
        "deep learning models will be integrated in later stages."
    )

    # Route the main area based on the selected sidebar option.
    if selected_page == "Overview":
        render_overview_page()
    elif selected_page == "ECG Viewer":
        render_placeholder_page(
            page_name="ECG Viewer",
            description="This section will display interactive 12-lead ECG waveforms in a future stage.",
        )
    elif selected_page == "Feature Analysis":
        render_placeholder_page(
            page_name="Feature Analysis",
            description="This section will present extracted ECG intervals and waveform features in a future stage.",
        )
    elif selected_page == "Reliability Analysis":
        render_placeholder_page(
            page_name="Reliability Analysis",
            description="This section will show signal quality indices and feature reliability weights in a future stage.",
        )
    elif selected_page == "Model Results":
        render_placeholder_page(
            page_name="Model Results",
            description="This section will display cardiac abnormality predictions and explanations in a future stage.",
        )


if __name__ == "__main__":
    main()
