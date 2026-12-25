"""Streamlit page for conservative single-lead ECG paper-image analysis."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from ui.single_lead_image_analysis import LeadIIImageAnalysis, analyze_lead_ii_image
from ui.single_lead_measurements import (
    compute_single_lead_measurements,
    measurements_to_frame,
    summarize_single_lead_intervals,
)


def _positive_value(raw: str, field_name: str) -> float:
    try:
        value = float(raw.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Enter the {field_name} verified on the ECG printout.") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"The {field_name} must be a positive number.")
    return value


def _render_single_lead_confidence(result: LeadIIImageAnalysis) -> None:
    """Render Stage C3 grid, calibration, and tracing confidence indicators."""
    with st.container(border=True):
        st.subheader("Calibration and tracing confidence", anchor=False)
        cols = st.columns(4)
        cols[0].metric(
            "Validation summary",
            result.overall_status or result.quality_status,
            border=True,
        )
        cols[1].metric(
            "Grid confidence",
            f"{result.grid_confidence:.0%}",
            border=True,
        )
        cols[2].metric(
            "Calibration confidence",
            f"{result.calibration_confidence:.0%}"
            if result.calibration_confidence is not None
            else "Not confirmed",
            border=True,
        )
        cols[3].metric(
            "Tracing confidence",
            f"{result.tracing_confidence:.0%}"
            if result.tracing_confidence is not None
            else "Unavailable",
            border=True,
        )
        if result.calibration_reasons:
            st.caption("Calibration & tracing checks: " + "; ".join(result.calibration_reasons))


def _render_single_lead_quality(result: LeadIIImageAnalysis) -> None:
    """Render the additive single-lead image-derived signal-quality panel."""
    from ui.single_lead_quality import assess_single_lead_quality, quality_metrics_frame

    quality = assess_single_lead_quality(
        result.signal_mv,
        result.sampling_rate_hz,
        result.calibration_validated,
    )
    with st.container(border=True):
        st.subheader("Signal quality (single-lead image-derived research estimate)", anchor=False)
        st.caption(
            "Estimated from the calibrated reconstructed signal (not the pre-filtered trace). "
            "Research heuristic only; not connected to reliability, risk, or any model."
        )
        st.dataframe(
            quality_metrics_frame(quality),
            hide_index=True,
            width="stretch",
            alt="Single-lead heuristic signal quality metrics for the calibrated Lead II image trace",
        )
        if quality.status == "unavailable":
            st.warning(quality.reason or "Quality assessment unavailable.")


def _render_single_lead_measurements(result: LeadIIImageAnalysis) -> None:
    """Render Stage C1/C2 additive beat-level landmark & interval research estimates."""
    if not result.calibration_validated:
        return
    signal_for_meas = (
        result.filtered_signal_mv
        if result.filtered_signal_mv is not None
        else result.signal_mv
    )
    if signal_for_meas is None:
        return

    with st.container(border=True):
        st.subheader("Additive interval & landmark estimates (research only)", anchor=False)
        st.caption(
            "Computed solely from the calibrated single-lead waveform. Approximate QRS width proxy "
            "and QT-to-T-peak proxy are research indicators only—NOT clinically validated QRS/QT "
            "durations—and are never passed to the 12-lead models."
        )
        try:
            rows, summary = compute_single_lead_measurements(
                signal_for_meas,
                result.sampling_rate_hz,
            )
        except ValueError as exc:
            st.warning(f"Single-lead landmark delineation unavailable: {exc}")
            return

        medians = summarize_single_lead_intervals(rows)
        card_specs = (
            ("PR interval (est.)", "pr_interval_ms", "ms", ".1f", "P-onset to QRS-onset"),
            (
                "Approx. QRS width proxy",
                "approximate_qrs_width_ms",
                "ms",
                ".1f",
                "Research proxy — NOT clinical QRS",
            ),
            (
                "QT-to-T-peak proxy",
                "qt_interval_ms_tpeak_proxy",
                "ms",
                ".1f",
                "To T-peak — NOT conventional QT",
            ),
            ("ST J+60 mV (est.)", "st_j60_mv", "mV", "+.3f", "60 ms post-QRS-offset"),
            ("ST J+80 mV (est.)", "st_j80_mv", "mV", "+.3f", "80 ms post-QRS-offset"),
        )
        with st.grid(3, min_column_width=200, gap="small"):
            for label, key, unit, fmt, note in card_specs:
                med_val, count = medians.get(key, (None, 0))
                display = (
                    f"{format(med_val, fmt)} {unit}"
                    if med_val is not None and count > 0
                    else "Unavailable"
                )
                with st.container(border=True):
                    st.metric(label, display)
                    st.caption(f"{note} · {count} / {summary.beats_total} beat(s)")

        st.caption(summary.note)
        if rows:
            with st.expander("View per-beat landmarks and interval proxies", expanded=False):
                st.dataframe(
                    measurements_to_frame(rows),
                    hide_index=True,
                    width="stretch",
                    alt="Per-beat single-lead waveform landmarks, interval proxies, and status indicators",
                )


def _render_analysis(result: LeadIIImageAnalysis) -> None:
    if result.reason:
        st.warning(result.reason, title=result.quality_status)
    else:
        st.success(result.quality_status)

    with st.container(border=True):
        cols = st.columns(4)
        cols[0].metric(
            "Grid spacing",
            f"{result.grid.pixels_per_mm:.2f} px/mm" if result.grid.pixels_per_mm else "Unconfirmed",
        )
        cols[1].metric("Trace coverage", f"{result.trace_coverage:.0%}")
        cols[2].metric(
            "Heart rate",
            f"{result.heart_rate_bpm:.1f} bpm" if result.heart_rate_bpm is not None else "Unavailable",
        )
        cols[3].metric(
            "Median RR",
            f"{np.median(result.rr_intervals_seconds) * 1000.0:.0f} ms"
            if result.rr_intervals_seconds
            else "Unavailable",
        )
    st.caption(
        f"Image quality: {result.quality_status} · Blur score {result.blur_score:.1f} · "
        f"Calibration: {'verified' if result.calibration_validated else 'not verified'}"
    )
    _render_single_lead_confidence(result)

    image_cols = st.columns(3)
    image_cols[0].image(
        result.original_rgb,
        caption="Uploaded Lead II image",
        alt="Original uploaded Lead II ECG strip",
        width="stretch",
    )
    image_cols[1].image(
        result.grid_overlay_rgb,
        caption="Detected grid lines",
        alt="ECG image with detected grid lines overlaid",
        width="stretch",
    )
    image_cols[2].image(
        result.waveform_overlay_rgb,
        caption="Detected waveform",
        alt="ECG image with detected waveform trace overlaid",
        width="stretch",
    )

    if result.signal_mv is None:
        st.info("No numerical mV signal or derived measurements were produced.")
        return

    _render_single_lead_quality(result)
    _render_single_lead_measurements(result)

    time_seconds = np.arange(result.signal_mv.size, dtype=np.float64) / result.sampling_rate_hz
    chart_data = pd.DataFrame(
        {
            "Time (s)": time_seconds,
            "Raw image trace (mV)": result.signal_mv,
            "Filtered trace (mV)": (
                result.filtered_signal_mv
                if result.filtered_signal_mv is not None
                else np.full(result.signal_mv.shape, np.nan)
            ),
        }
    )
    st.line_chart(
        chart_data,
        x="Time (s)",
        y=["Raw image trace (mV)", "Filtered trace (mV)"],
        alt="Calibrated single-lead ECG trace before and after noise filtering",
    )
    st.caption(
        f"Single-lead image-derived signal at {result.sampling_rate_hz:g} Hz for "
        f"{result.duration_seconds:.2f} s. This signal is not sent to the digital 12-lead models."
    )
    if result.rr_intervals_seconds:
        rr_frame = pd.DataFrame(
            {
                "Beat interval": np.arange(1, len(result.rr_intervals_seconds) + 1),
                "RR interval (ms)": np.asarray(result.rr_intervals_seconds) * 1000.0,
            }
        )
        st.dataframe(
            rr_frame,
            hide_index=True,
            width="stretch",
            alt="Detected R-peak to R-peak intervals",
        )


def render_single_lead_image_page() -> None:
    st.title("Lead II image analysis", icon=":material/monitor_heart:", anchor=False)
    st.markdown(
        "Analyze a clear, straight, cropped Lead II image. This workflow is separate from "
        "12-lead reconstruction and never invokes the saved 12-lead models."
    )
    uploaded = st.file_uploader(
        "Upload a Lead II image",
        type=("png", "jpg", "jpeg", "bmp"),
        key="single_lead_image_upload",
        help="Upload a straight image containing one Lead II waveform and visible ECG grid.",
    )
    if uploaded is None:
        st.info("Upload an image to inspect the paper grid and waveform.")
        return

    image_bytes = uploaded.getvalue()
    source_key = sha256(image_bytes).hexdigest()
    try:
        original = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"The uploaded file could not be decoded as an image: {exc}")
        return

    st.image(
        original,
        caption=f"Original image · {original.width} × {original.height} pixels",
        alt="Original uploaded Lead II ECG image",
        width="stretch",
    )
    with st.form("single_lead_calibration_form", border=True):
        st.caption(
            "Enter values read from this printout. No paper speed or gain is assumed. "
            "The grid must also be confirmed from both image directions."
        )
        speed_raw = st.text_input("Paper speed (mm/s)", value="", key="single_lead_paper_speed")
        gain_raw = st.text_input("Gain (mm/mV)", value="", key="single_lead_gain")
        calibration_checked = st.checkbox(
            "I verified both calibration values on the source ECG printout.",
            value=False,
            key="single_lead_calibration_checked",
        )
        atypical_checked = st.checkbox(
            "Confirm atypical speed/gain if intentionally printed (e.g., 12.5/100 mm/s or 20 mm/mV).",
            value=False,
            key="single_lead_atypical_calibration_checked",
        )
        submitted = st.form_submit_button(
            "Analyze Lead II image",
            type="primary",
            icon=":material/analytics:",
        )

    if submitted:
        try:
            speed = _positive_value(speed_raw, "paper speed") if speed_raw.strip() else None
            gain = _positive_value(gain_raw, "gain") if gain_raw.strip() else None
            result = analyze_lead_ii_image(
                original,
                paper_speed_mm_s=speed,
                gain_mm_per_mv=gain,
                calibration_confirmed=calibration_checked,
                atypical_calibration_confirmed=atypical_checked,
            )
            st.session_state["single_lead_image_result"] = result
            st.session_state["single_lead_image_result_key"] = (
                source_key,
                speed_raw.strip(),
                gain_raw.strip(),
                calibration_checked,
                atypical_checked,
            )
        except ValueError as exc:
            st.error(str(exc))

    current_key = (
        source_key,
        speed_raw.strip(),
        gain_raw.strip(),
        calibration_checked,
        atypical_checked,
    )
    if st.session_state.get("single_lead_image_result_key") == current_key:
        result = st.session_state.get("single_lead_image_result")
        if isinstance(result, LeadIIImageAnalysis):
            _render_analysis(result)
