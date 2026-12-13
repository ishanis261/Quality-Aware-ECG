"""Presentation for the fixed-ROI ECG image package demonstration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_OUTPUT_DIR = PROJECT_ROOT / "ecg_output"
PACKAGE_LEADS = ("I", "aVR", "II", "aVL", "III", "aVF", "V1", "V4", "V2", "V5", "V3", "V6")


def _matching_package_output(source_sha256: str) -> bool:
    try:
        metadata = json.loads(
            (PACKAGE_OUTPUT_DIR / "ecg_features.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("input_sha256") == source_sha256


def render_package_image_results(source_sha256: str | None, original_image: object) -> None:
    """Show package outputs only when they belong to the uploaded source image."""
    if not source_sha256 or not _matching_package_output(source_sha256):
        return

    try:
        features = pd.read_csv(PACKAGE_OUTPUT_DIR / "lead_features.csv")
        quality = pd.read_csv(PACKAGE_OUTPUT_DIR / "lead_quality.csv")
        signals = {
            lead: pd.read_csv(PACKAGE_OUTPUT_DIR / f"{lead}_signal.csv")
            for lead in PACKAGE_LEADS
        }
        overlay_paths = {
            lead: PACKAGE_OUTPUT_DIR / f"{lead}_overlay.png" for lead in PACKAGE_LEADS
        }
        mask_paths = {
            lead: PACKAGE_OUTPUT_DIR / f"{lead}_mask.png" for lead in PACKAGE_LEADS
        }
        if not all(path.is_file() for path in (*overlay_paths.values(), *mask_paths.values())):
            raise FileNotFoundError("One or more per-lead overlay or mask files are missing.")
        if any(frame.empty or not {"time_s", "voltage_mV"}.issubset(frame.columns) for frame in signals.values()):
            raise ValueError("One or more per-lead signal CSVs are empty or malformed.")
    except (OSError, pd.errors.ParserError, ValueError) as exc:
        st.warning(f"Package extraction outputs could not be displayed: {exc}")
        return

    st.divider()
    st.subheader("Individual-lead extraction demonstration", anchor=False)
    st.caption(
        "Fixed ROIs from the supplied image package. Overlays are visual quality checks; "
        "the extraction has not been validated against a digital reference. Calibration "
        "uses assumed image scale and is not physically verified."
    )

    status_cols = st.columns(4)
    status_cols[0].metric(
        "Image extraction demonstration",
        f"Completed · {len(signals)} / 12 leads",
        border=True,
    )
    status_cols[1].metric(
        "Automated 12-lead model inference",
        "Unavailable · validation failed",
        border=True,
    )
    sample_counts = [len(frame) for frame in signals.values()]
    status_cols[2].metric(
        "Samples per lead", f"{min(sample_counts)}–{max(sample_counts)}", border=True
    )
    status_cols[3].metric("Target sample rate", "500 Hz", border=True)
    st.warning(
        "These short image-derived strips do not meet the four models’ 5,000-sample-per-lead "
        "input requirement. No samples were padded, repeated, or sent to the models.",
        title="Presentation only",
    )

    if original_image is not None:
        image_col, details_col = st.columns([1.25, 1], gap="medium")
        image_col.image(
            original_image,
            caption="Original uploaded ECG for comparison",
            alt="Original ECG image used by the package extraction demonstration",
            width="stretch",
        )
        with details_col:
            st.markdown("**Extraction status**")
            st.success("All 12 signal CSVs, overlays, and masks are present.")
            st.caption(
                "Calibration used by the package: 25 mm/s, 10 mm/mV, and 8 pixels/mm. "
                "These fixed assumptions are specific to the supplied image layout."
            )

    st.markdown("#### Extracted waveforms")
    for start in range(0, len(PACKAGE_LEADS), 2):
        columns = st.columns(2, gap="medium")
        for column, lead in zip(columns, PACKAGE_LEADS[start : start + 2]):
            frame = signals[lead]
            figure = go.Figure(
                go.Scatter(
                    x=frame["time_s"],
                    y=frame["voltage_mV"],
                    mode="lines",
                    name=f"Lead {lead}",
                    line={"color": "#B8325A", "width": 1.25},
                )
            )
            if "R_peak_times_s" in features.columns and "lead" in features.columns:
                rows = features.loc[features["lead"] == lead, "R_peak_times_s"]
                if not rows.empty and pd.notna(rows.iloc[0]):
                    try:
                        peak_times = json.loads(rows.iloc[0])
                        peak_values = [
                            float(frame.iloc[(frame["time_s"] - t).abs().argmin()]["voltage_mV"])
                            for t in peak_times
                        ]
                        figure.add_trace(go.Scatter(
                            x=peak_times, y=peak_values, mode="markers",
                            name="Detected R peaks (estimate)",
                            marker={"color": "#167D5A", "size": 7, "symbol": "x"},
                        ))
                    except (TypeError, ValueError, KeyError):
                        pass
            figure.update_layout(
                title=f"Lead {lead}",
                height=250,
                margin={"l": 12, "r": 12, "t": 40, "b": 12},
                xaxis_title="Time (s)",
                yaxis_title="Voltage (mV)",
                template="plotly_white",
            )
            column.plotly_chart(
                figure,
                alt=f"Package-extracted ECG waveform for lead {lead}",
                width="stretch",
                key=f"package_waveform_{lead}",
            )

    st.markdown("#### Individual waveform overlays")
    st.caption("Blue marks show the package’s extracted trace centerline on each lead crop.")
    st.warning(
        "V2 needs extra manual review: the overlay has visible discontinuities and stray "
        "centerline marks around steep QRS complexes and near the strip’s right edge. "
        "Do not treat the V2 trace or its measurements as verified.",
        title="V2 overlay review",
    )
    for start in range(0, len(PACKAGE_LEADS), 2):
        columns = st.columns(2, gap="medium")
        for column, lead in zip(columns, PACKAGE_LEADS[start : start + 2]):
            column.image(
                str(overlay_paths[lead]),
                caption=f"Lead {lead} · waveform overlay",
                alt=f"Extracted waveform centerline over the original lead {lead} crop",
                width="stretch",
            )

    with st.expander("View per-lead extraction masks"):
        for start in range(0, len(PACKAGE_LEADS), 3):
            columns = st.columns(3, gap="small")
            for column, lead in zip(columns, PACKAGE_LEADS[start : start + 3]):
                column.image(
                    str(mask_paths[lead]),
                    caption=f"Lead {lead} · ink mask",
                    alt=f"Dark-ink extraction mask for lead {lead}",
                    width="stretch",
                )

    st.markdown("#### Per-lead measurements and features")
    st.caption(
        "Values are the package’s image-derived estimates. Delineation status and missing "
        "measurements are retained in the table. Reliability remains low because paper "
        "speed, gain, and pixels/mm are assumed rather than physically verified."
    )
    st.dataframe(
        features,
        hide_index=True,
        width="stretch",
        alt="Package-generated image-derived ECG features and measurement estimates by lead",
    )

    st.markdown("#### Individual lead quality")
    st.caption("Quality flags and SNR are heuristic image-signal proxies, not validated measurements.")
    st.dataframe(
        quality,
        hide_index=True,
        width="stretch",
        alt="Package-generated heuristic lead quality metrics for each extracted ECG lead",
    )
