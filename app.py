"""Streamlit entry point for the 12-lead ECG review workspace."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="12-lead ECG Review",
    page_icon="🫀🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.dashboard import render_dashboard


render_dashboard()
