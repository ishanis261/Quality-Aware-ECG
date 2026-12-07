"""Streamlit entry point for the Quality-Aware ECG research dashboard."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Quality-Aware ECG | Research workspace",
    page_icon=":material/ecg_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.dashboard import render_dashboard


render_dashboard()
