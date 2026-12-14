"""Presentation for ECG printed-report OCR extraction and 12-lead image extraction reports."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.ecg_image_loader import ECGImagePageProcessing
from ui.ecg_printed_report import (
    PrintedECGReport,
    PrintedOCRField,
    extract_printed_ecg_report,
)
from ui.risk_assessment import EMERGENCY_WARNING


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_OUTPUT_DIR = PROJECT_ROOT / "ecg_output"
PACKAGE_LEADS = (
    "I",
    "aVR",
    "II",
    "aVL",
    "III",
    "aVF",
    "V1",
    "V4",
    "V2",
    "V5",
    "V3",
    "V6",
)


def matching_package_output(source_sha256: str | None) -> bool:
    """Return True only when the uploaded file's SHA-256 matches ecg_output/ecg_features.json."""
    if not source_sha256:
        return False
    try:
        metadata = json.loads(
            (PACKAGE_OUTPUT_DIR / "ecg_features.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("input_sha256") == source_sha256


# Preserve backward-compatible private alias if imported elsewhere.
_matching_package_output = matching_package_output


def _load_package_artifacts() -> dict[str, Any]:
    features = pd.read_csv(PACKAGE_OUTPUT_DIR / "lead_features.csv")
    quality = pd.read_csv(PACKAGE_OUTPUT_DIR / "lead_quality.csv")
    metadata = json.loads(
        (PACKAGE_OUTPUT_DIR / "ecg_features.json").read_text(encoding="utf-8")
    )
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
    if any(
        frame.empty or not {"time_s", "voltage_mV"}.issubset(frame.columns)
        for frame in signals.values()
    ):
        raise ValueError("One or more per-lead signal CSVs are empty or malformed.")
    montage_path = PACKAGE_OUTPUT_DIR / "overlay_montage.png"
    return {
        "features": features,
        "quality": quality,
        "metadata": metadata,
        "signals": signals,
        "overlay_paths": overlay_paths,
        "mask_paths": mask_paths,
        "montage_path": montage_path if montage_path.is_file() else None,
    }


def _field_confidence_caption(field: PrintedOCRField) -> str:
    if field.status == "extracted_unconfirmed":
        conf_txt = f"OCR conf. {field.confidence:.0%}" if field.confidence is not None else "OCR read"
        src_txt = f" · src: \"{field.source_text}\"" if field.source_text else ""
        return f"Unconfirmed printout ({conf_txt}{src_txt})"
    if field.reason:
        return field.reason
    return "Unavailable from printed OCR."


def _ocr_fields_table(fields: tuple[PrintedOCRField, ...] | list[PrintedOCRField]) -> pd.DataFrame:
    rows = []
    for field in fields:
        rows.append(
            {
                "Field": field.label,
                "Extracted value": field.value,
                "Status": (
                    "Printed on ECG report (OCR-extracted)"
                    if field.status == "extracted_unconfirmed"
                    else "Unavailable"
                ),
                "OCR confidence": (
                    f"{field.confidence:.0%}" if field.confidence is not None else "N/A"
                ),
                "Exact source OCR text": field.source_text or "Not detected",
                "Source region / note": field.source_region or field.reason or "N/A",
            }
        )
    return pd.DataFrame(rows)


def render_printed_ecg_report_sections(
    printed_report: PrintedECGReport,
    *,
    key_prefix: str = "printed",
) -> None:
    """Render OCR-extracted printed metadata, measurements, and machine interpretation."""
    with st.container(border=True, key=f"{key_prefix}_ocr_printed_section"):
        st.subheader("Printed measurements & interpretation (OCR-extracted)", anchor=False)
        with st.container(horizontal=True):
            st.badge("Printed on ECG report (OCR-extracted)", icon=":material/document_scanner:", color="blue")
            st.badge("Unconfirmed machine printout · NOT model output", icon=":material/info:", color="gray")
        st.caption(
            f"Source: {printed_report.source_label} using {printed_report.ocr_engine_name}. "
            "Printed machine values and statements reflect text read from the uploaded page only—they "
            "are NOT calculated from our waveform extraction, NOT outputs of the four trained 12-lead "
            "models, and NOT independently confirmed clinical diagnoses."
        )

        meas_fields = (
            printed_report.printed_hr,
            printed_report.printed_pr,
            printed_report.printed_qrs,
            printed_report.printed_qt_qtc,
            printed_report.printed_paper_speed,
            printed_report.printed_gain,
        )
        with st.grid(3, min_column_width=210, gap="small"):
            for field in meas_fields:
                with st.container(border=True):
                    st.metric(field.label, field.value)
                    st.caption(_field_confidence_caption(field))

        interp = printed_report.printed_interpretation
        st.markdown("**Printed automated ECG interpretation (verbatim machine printout OCR)**")
        if interp.status == "extracted_unconfirmed":
            conf_note = (
                f"OCR confidence {interp.confidence:.0%}"
                if interp.confidence is not None
                else "OCR read"
            )
            st.info(
                f"{interp.value}\n\n"
                f"Source: Printed report text ({conf_note}"
                + (f", region: {interp.source_region}" if interp.source_region else "")
                + "). Treat strictly as unverified machine text—NOT a prediction from our models and "
                "NOT an independently confirmed diagnosis.",
                title="Printed machine interpretation (unconfirmed printout)",
            )
        else:
            st.warning(
                f"Unavailable — {interp.reason or 'No automated ECG interpretation text was confidently recognized.'}"
                + (
                    f"\n\nLow-confidence OCR candidate retained for audit ({interp.confidence:.0%}): "
                    f"`{interp.source_text}`"
                    if interp.source_text and interp.confidence is not None
                    else ""
                ),
                title="Printed automated interpretation: Unavailable",
            )

        st.markdown("**Patient / report metadata & exact OCR source audit**")
        audit_fields = list(printed_report.patient_metadata) + list(meas_fields) + [interp]
        st.dataframe(
            _ocr_fields_table(audit_fields),
            hide_index=True,
            width="stretch",
            alt="OCR-extracted printed ECG metadata, measurements, and interpretation with source text and confidence",
        )

        with st.expander("View raw printed header/footer OCR text with confidence"):
            if printed_report.raw_header_lines:
                raw_df = pd.DataFrame(
                    [
                        {
                            "Verbatim OCR text": text,
                            "Confidence": f"{conf:.0%}",
                            "Source region": region,
                        }
                        for text, conf, region in printed_report.raw_header_lines
                    ]
                )
                st.dataframe(
                    raw_df,
                    hide_index=True,
                    width="stretch",
                    alt="Raw OCR text lines recognized from printed report header and footer",
                )
            else:
                st.caption("No printed header or footer text was recognized by OCR.")


def _lead_feature_row(features: pd.DataFrame, lead: str) -> dict[str, Any]:
    if features.empty or "lead" not in features.columns:
        return {}
    matches = features.loc[features["lead"] == lead]
    if matches.empty:
        return {}
    return matches.iloc[0].to_dict()


def _render_full_package_extraction_report(
    source_sha256: str | None,
    original_image: object,
    *,
    processing: ECGImagePageProcessing | None = None,
    printed_report: PrintedECGReport | None = None,
    source_name: str = "",
    key_prefix: str = "pkg",
) -> bool:
    """Render the full 7-section extraction report strictly for its matching sample ECG."""
    if not matching_package_output(source_sha256):
        return False

    try:
        artifacts = _load_package_artifacts()
    except (OSError, json.JSONDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.warning(f"Package extraction outputs could not be displayed: {exc}")
        return False

    features: pd.DataFrame = artifacts["features"]
    quality: pd.DataFrame = artifacts["quality"]
    metadata: dict[str, Any] = artifacts["metadata"]
    signals: dict[str, pd.DataFrame] = artifacts["signals"]
    overlay_paths: dict[str, Path] = artifacts["overlay_paths"]
    mask_paths: dict[str, Path] = artifacts["mask_paths"]
    montage_path: Path | None = artifacts["montage_path"]

    if printed_report is None and processing is not None:
        printed_report = extract_printed_ecg_report(
            None,
            ocr_spans=processing.inspection.ocr_spans,
            ocr_text=processing.inspection.ocr_text,
            run_targeted_ocr=False,
        )

    st.divider()
    st.subheader("12-lead ECG image extraction report", anchor=False)
    with st.container(horizontal=True):
        st.badge("1 · Printed on ECG report (OCR)", icon=":material/document_scanner:", color="blue")
        st.badge("2 · Calculated from extracted waveform (Low reliability)", icon=":material/monitoring:", color="orange")
        st.badge("3 · Unavailable (Short strips / Models disabled)", icon=":material/block:", color="red")

    # =====================================================================
    # 1. ECG REPORT INFORMATION
    # =====================================================================
    dims = metadata.get("image_dimensions_px") or [None, None]
    calib = metadata.get("calibration") or {}
    target_fs = float(calib.get("target_sampling_rate_hz", 500.0))
    native_rates = pd.to_numeric(features.get("native_sampling_rate_hz"), errors="coerce").dropna()
    native_fs_label = (
        f"{native_rates.min():.0f}–{native_rates.max():.0f} Hz"
        if not native_rates.empty and not np.isclose(native_rates.min(), native_rates.max())
        else (f"{native_rates.iloc[0]:.0f} Hz" if not native_rates.empty else "Pixel-rate")
    )
    sample_counts = [len(frame) for frame in signals.values()]
    durations = pd.to_numeric(features.get("segment_duration_s"), errors="coerce").dropna()
    dur_range = (
        f"{durations.min():.2f}–{durations.max():.2f} s"
        if not durations.empty
        else "Unavailable"
    )
    with st.container(border=True, key=f"{key_prefix}_section1_report_info"):
        st.markdown("### 1. ECG report information")
        info_metrics = st.columns(4)
        info_metrics[0].metric(
            "Image extraction",
            f"Completed · {len(signals)} / 12 leads",
            border=True,
        )
        info_metrics[1].metric(
            "Model inference (4 models)",
            "Unavailable · disabled",
            border=True,
        )
        info_metrics[2].metric(
            "Extracted strip length",
            f"{dur_range} ({min(sample_counts)}–{max(sample_counts)} samples @ {target_fs:g} Hz)",
            border=True,
        )
        info_metrics[3].metric(
            "Assumed scale (unverified)",
            f"{calib.get('paper_speed_mm_s', 25.0):g} mm/s · {calib.get('gain_mm_mV', 10.0):g} mm/mV · {calib.get('pixels_per_mm_assumed', 8.0):g} px/mm",
            border=True,
        )

        img_col, meta_col = st.columns([1.25, 1], gap="medium")
        if original_image is not None:
            img_col.image(
                original_image,
                caption="Source uploaded ECG image retained for visual verification",
                alt="Original uploaded 12-lead ECG image",
                width="stretch",
            )
        with meta_col:
            meta_rows = {
                "Uploaded record": source_name or Path(str(metadata.get("input", "sample.png"))).name,
                "Source SHA-256 prefix": f"`{(source_sha256 or '')[:16]}…`",
                "Image dimensions": f"{dims[0]} × {dims[1]} px" if dims[0] and dims[1] else "Unknown",
                "Fixed-ROI extraction match": "Matched sample template (`ecg_output/`)",
                "Native pixel rate -> Resampled": f"{native_fs_label} native -> {target_fs:g} Hz interpolated",
                "Calibration status": "Low · Assumed scale (not physically verified)",
            }
            if processing is not None:
                ins = processing.inspection
                meta_rows["Detected page orientation"] = f"{ins.orientation_degrees}° ({'Confirmed' if ins.orientation_confirmed else 'Auto'})"
                meta_rows["Image-pipeline grid check"] = (
                    f"{ins.pixels_per_mm:.2f} px/mm ({ins.grid_confidence:.0%})"
                    if ins.grid_detected and ins.pixels_per_mm
                    else f"Not confirmed ({ins.grid_confidence:.0%})"
                )
            st.table(
                meta_rows,
                border="horizontal",
                alt="Uploaded ECG report metadata and extraction configuration",
            )

    # =====================================================================
    # 2. PRINTED MEASUREMENTS AND INTERPRETATION
    # =====================================================================
    st.markdown("### 2. Printed measurements and interpretation")
    if printed_report is not None:
        render_printed_ecg_report_sections(printed_report, key_prefix=f"{key_prefix}_sec2")
    else:
        st.info(
            "Printed ECG OCR output was not passed for this session. Re-run Analyze ECG on the Dashboard to inspect OCR-extracted printed metadata and interpretation.",
            title="Printed OCR report pending",
        )

    # =====================================================================
    # 3. TWELVE-LEAD WAVEFORM VISUALIZATION
    # =====================================================================
    with st.container(border=True, key=f"{key_prefix}_section3_waveforms"):
        st.markdown("### 3. Twelve-lead waveform visualization")
        st.caption(
            "Independent waveforms digitized from fixed template ROIs (`ecg_output/`), shown with "
            "detected R-peak markers (`×`). Overlays must be inspected before interpreting any HR/RR estimate."
        )
        st.warning(
            "V2 needs extra manual review: the overlay has visible discontinuities and stray "
            "centerline marks around steep QRS complexes and near the strip's right edge. "
            "Do not treat the V2 trace or its derived measurements as verified.",
            title="V2 manual review required",
        )

        for start in range(0, len(PACKAGE_LEADS), 2):
            columns = st.columns(2, gap="medium")
            for column, lead in zip(columns, PACKAGE_LEADS[start : start + 2]):
                frame = signals[lead]
                row_feat = _lead_feature_row(features, lead)
                est_hr = row_feat.get("HR_from_RR_bpm")
                est_rr = row_feat.get("RR_mean_ms")
                dur_s = row_feat.get("segment_duration_s")
                beats = row_feat.get("detected_beats")

                hr_text = f"Est. HR {est_hr:.1f} bpm" if pd.notna(est_hr) else "Est. HR Unavailable"
                rr_text = f"Mean RR {est_rr:.0f} ms" if pd.notna(est_rr) else "Mean RR Unavailable"
                dur_text = f"{dur_s:.2f} s" if pd.notna(dur_s) else "N/A"
                v2_tag = " · MANUAL REVIEW REQUIRED" if lead == "V2" else ""

                figure = go.Figure(
                    go.Scatter(
                        x=frame["time_s"],
                        y=frame["voltage_mV"],
                        mode="lines",
                        name=f"Lead {lead}",
                        line={"color": "#315D63", "width": 1.3},
                    )
                )
                rpeaks_raw = row_feat.get("R_peak_times_s")
                if pd.notna(rpeaks_raw):
                    try:
                        peak_times = json.loads(str(rpeaks_raw))
                        peak_values = [
                            float(frame.iloc[(frame["time_s"] - t).abs().argmin()]["voltage_mV"])
                            for t in peak_times
                        ]
                        figure.add_trace(
                            go.Scatter(
                                x=peak_times,
                                y=peak_values,
                                mode="markers",
                                name="Detected R-peaks (est.)",
                                marker={"color": "#167D5A", "size": 7, "symbol": "x"},
                            )
                        )
                    except (TypeError, ValueError, KeyError):
                        pass
                figure.update_layout(
                    title=f"Lead {lead} · {hr_text} · {rr_text}{v2_tag}",
                    height=260,
                    margin={"l": 12, "r": 12, "t": 44, "b": 12},
                    xaxis_title="Time (s)",
                    yaxis_title="Voltage (mV est.)",
                    template="plotly_white",
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                )
                with column:
                    st.plotly_chart(
                        figure,
                        alt=f"Extracted ECG waveform and detected R-peak markers for lead {lead}",
                        width="stretch",
                        key=f"{key_prefix}_package_waveform_{lead}",
                    )
                    st.caption(
                        f"Strip: {dur_text} · Beats: {int(beats) if pd.notna(beats) else 0} · "
                        "Low-reliability waveform estimate (unverified calibration)."
                        + (" Check V2 centerline overlay below." if lead == "V2" else "")
                    )

        st.markdown("#### Trace overlay QC inspection (`*_overlay.png`)")
        st.caption(
            "Blue centerline marks show extracted trace pixels directly over each source lead crop."
        )
        if montage_path is not None:
            with st.expander("View combined 12-lead overlay montage"):
                st.image(
                    str(montage_path),
                    caption="Combined overlay montage across all 12 ROIs",
                    alt="Combined 12-lead waveform extraction overlay montage",
                    width="stretch",
                )
        for start in range(0, len(PACKAGE_LEADS), 2):
            columns = st.columns(2, gap="medium")
            for column, lead in zip(columns, PACKAGE_LEADS[start : start + 2]):
                extra = " · MANUAL REVIEW" if lead == "V2" else ""
                column.image(
                    str(overlay_paths[lead]),
                    caption=f"Lead {lead} · waveform overlay{extra}",
                    alt=f"Extracted waveform centerline over original lead {lead} crop",
                    width="stretch",
                )

        with st.expander("View per-lead dark-ink extraction masks (`*_mask.png`)"):
            for start in range(0, len(PACKAGE_LEADS), 3):
                columns = st.columns(3, gap="small")
                for column, lead in zip(columns, PACKAGE_LEADS[start : start + 3]):
                    column.image(
                        str(mask_paths[lead]),
                        caption=f"Lead {lead} · ink mask",
                        alt=f"Dark-ink extraction mask for lead {lead}",
                        width="stretch",
                    )

    # =====================================================================
    # 4. IMAGE-DERIVED MEASUREMENTS (CALCULATED INDEPENDENTLY — LOW RELIABILITY)
    # =====================================================================
    with st.container(border=True, key=f"{key_prefix}_section4_waveform_meas"):
        st.markdown("### 4. Image-derived measurements")
        with st.container(horizontal=True):
            st.badge("Calculated from extracted waveform", icon=":material/calculate:", color="orange")
            st.badge("Low-reliability estimates · NOT confirmed measurements", icon=":material/warning:", color="red")

        reliability_reasons = (
            features["measurement_reliability_reason"].dropna().unique().tolist()
            if "measurement_reliability_reason" in features.columns
            else []
        )
        st.warning(
            "Measurement reliability: Low (`low_unverified_image_calibration`). "
            + (
                reliability_reasons[0]
                if reliability_reasons
                else "Time and voltage scales rely on assumed paper speed, gain, and pixels/mm without physical verification."
            )
            + " Do not treat these HR/RR estimates as confirmed measurements.",
            title="Calibration & measurement reliability warning",
        )

        hr_vals = pd.to_numeric(features.get("HR_from_RR_bpm"), errors="coerce").dropna()
        rr_vals = pd.to_numeric(features.get("RR_mean_ms"), errors="coerce").dropna()
        m_cols = st.columns(4)
        m_cols[0].metric(
            "Median waveform HR (est.)",
            f"{hr_vals.median():.1f} bpm" if not hr_vals.empty else "Unavailable",
            border=True,
        )
        m_cols[1].metric(
            "HR range across leads (est.)",
            f"{hr_vals.min():.1f}–{hr_vals.max():.1f} bpm" if not hr_vals.empty else "Unavailable",
            border=True,
        )
        m_cols[2].metric(
            "Median RR interval (est.)",
            f"{rr_vals.median():.0f} ms" if not rr_vals.empty else "Unavailable",
            border=True,
        )
        m_cols[3].metric(
            "Reliability tier",
            "Low · Unverified scale",
            border=True,
        )

        derived_rows = []
        for lead in PACKAGE_LEADS:
            row = _lead_feature_row(features, lead)
            hr_v = row.get("HR_from_RR_bpm")
            rr_m = row.get("RR_mean_ms")
            rr_sd = row.get("RR_SD_ms")
            r_amp = row.get("R_peak_amplitude_mV_est")
            dur = row.get("segment_duration_s")
            beats = row.get("detected_beats")
            derived_rows.append(
                {
                    "Lead": lead,
                    "Duration (s)": round(float(dur), 3) if pd.notna(dur) else None,
                    "Detected beats": int(beats) if pd.notna(beats) else 0,
                    "Est. HR (bpm · low rel.)": f"~{float(hr_v):.1f}" if pd.notna(hr_v) else "Unavailable",
                    "Est. RR mean (ms · low rel.)": f"~{float(rr_m):.1f}" if pd.notna(rr_m) else "Unavailable",
                    "RR SD (ms · est.)": round(float(rr_sd), 1) if pd.notna(rr_sd) else None,
                    "R-peak amp (mV · est.)": round(float(r_amp), 3) if pd.notna(r_amp) else None,
                    "Reliability": "Low (unverified scale)",
                    "Manual review flag": (
                        "REQUIRED — V2 overlay gaps/stray marks"
                        if lead == "V2"
                        else "Inspect QC overlay"
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(derived_rows),
            hide_index=True,
            width="stretch",
            alt="Per-lead waveform-derived HR, RR, beat count, and reliability estimates",
        )

    # =====================================================================
    # 5. LEAD-WISE EXTRACTION QUALITY
    # =====================================================================
    with st.container(border=True, key=f"{key_prefix}_section5_quality"):
        st.markdown("### 5. Lead-wise extraction quality")
        st.caption(
            "Trace coverage shows the percentage of horizontal ROI columns containing a dark-ink trace candidate. "
            "SNR proxy and noise RMS values are heuristic indicators only—a clean digital reference waveform is not available."
        )
        quality_ordered = quality.copy()
        if "lead" in quality_ordered.columns:
            lead_order_map = {lead: idx for idx, lead in enumerate(PACKAGE_LEADS)}
            quality_ordered["_order"] = quality_ordered["lead"].map(lead_order_map).fillna(99)
            quality_ordered = quality_ordered.sort_values("_order").drop(columns=["_order"])

        display_quality = quality_ordered.rename(
            columns={
                "lead": "Lead",
                "trace_column_coverage": "Trace coverage (%)",
                "snr_proxy_db": "SNR proxy (dB)",
                "baseline_wander_rms_mV": "Baseline wander RMS (mV)",
                "muscle_band_rms_mV": "Muscle band RMS (mV)",
                "powerline_50Hz_fraction": "50 Hz fraction",
                "powerline_60Hz_fraction": "60 Hz fraction",
                "quality_flag": "Quality flag (heuristic)",
            }
        )
        if "Trace coverage (%)" in display_quality.columns:
            display_quality["Trace coverage (%)"] = (
                pd.to_numeric(display_quality["Trace coverage (%)"], errors="coerce") * 100.0
            )
        st.dataframe(
            display_quality,
            hide_index=True,
            width="stretch",
            column_config={
                "Trace coverage (%)": st.column_config.ProgressColumn(
                    "Trace coverage (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
                "SNR proxy (dB)": st.column_config.NumberColumn("SNR proxy (dB)", format="%.2f"),
                "Baseline wander RMS (mV)": st.column_config.NumberColumn(
                    "Baseline wander RMS (mV)", format="%.4f"
                ),
                "Muscle band RMS (mV)": st.column_config.NumberColumn(
                    "Muscle band RMS (mV)", format="%.4f"
                ),
            },
            alt="Lead-wise trace extraction coverage and heuristic signal quality proxies",
        )

    # =====================================================================
    # 6. UNAVAILABLE MEASUREMENTS AND REASONS
    # =====================================================================
    with st.container(border=True, key=f"{key_prefix}_section6_unavailable"):
        st.markdown("### 6. Unavailable measurements and reasons")
        st.caption(
            "Intervals and automated model outputs that could not be validly measured or run remain "
            "marked Unavailable with their exact limitation reason—never padded or fabricated."
        )
        sample_reason = (
            features["landmark_unavailable_reason"].dropna().unique().tolist()
            if "landmark_unavailable_reason" in features.columns
            else []
        )
        short_reason = (
            sample_reason[0]
            if sample_reason
            else "Strip is too short for reliable P/QRS/T delineation."
        )
        unavail_rows = [
            {
                "Measurement / output": "PR interval",
                "Waveform value": "Unavailable",
                "Reason unavailable": f"{short_reason} (`unavailable_short_segment`, 3.42–3.56 s); image scale unverified.",
            },
            {
                "Measurement / output": "QRS duration",
                "Waveform value": "Unavailable",
                "Reason unavailable": f"{short_reason} (`unavailable_short_segment`, 3.42–3.56 s); image scale unverified.",
            },
            {
                "Measurement / output": "QT interval",
                "Waveform value": "Unavailable",
                "Reason unavailable": f"{short_reason} (`unavailable_short_segment`, 3.42–3.56 s); image scale unverified.",
            },
            {
                "Measurement / output": "QTc (Bazett)",
                "Waveform value": "Unavailable",
                "Reason unavailable": "Requires validated QT interval and R–R measurements; unavailable due to short strip & unverified scale.",
            },
            {
                "Measurement / output": "ST segment (J+60 mV)",
                "Waveform value": "Unavailable",
                "Reason unavailable": f"{short_reason} (`unavailable_short_segment`); ST requires clinical-grade baseline & calibration validation.",
            },
            {
                "Measurement / output": "P / Q / S / T wave landmarks",
                "Waveform value": "Unavailable",
                "Reason unavailable": f"{short_reason} (`P_wave_status`, `QRS_status`, `T_wave_status` = unavailable across all 12 leads).",
            },
            {
                "Measurement / output": "Trained 12-lead models (XGBoost & 1D CNN)",
                "Waveform value": "Unavailable (Disabled)",
                "Reason unavailable": "Saved models require validated 5,000 samples (10 s @ 500 Hz) across all 12 leads with verified physical calibration; short strips are never repeated or padded.",
            },
        ]
        st.dataframe(
            pd.DataFrame(unavail_rows),
            hide_index=True,
            width="stretch",
            alt="Unavailable waveform intervals and model outputs with documented extraction limitations",
        )

    # =====================================================================
    # 7. RESEARCH-ONLY DISCLAIMER
    # =====================================================================
    with st.container(border=True, key=f"{key_prefix}_section7_disclaimer"):
        st.markdown("### 7. Research-only disclaimer & important limitations")
        limitations = metadata.get("important_limitations") or []
        for note in limitations:
            st.markdown(f"- {note}")
        st.error(
            "RESEARCH PROTOTYPE ONLY — NOT FOR CLINICAL CARE OR DIAGNOSIS. "
            "Printed ECG report OCR text (Section 2) reflects only the source machine printout; "
            "waveform-derived HR/RR numbers (Section 4) are low-reliability estimates from assumed calibration; "
            "and trained 12-lead model inference remains disabled for short image strips. "
            + EMERGENCY_WARNING,
            title="Non-diagnostic research disclaimer",
        )
    return True


def _render_package_clinical_summary(
    artifacts: dict[str, Any],
    *,
    source_name: str,
    printed_report: PrintedECGReport | None,
    analysis_time: str | None,
    key_prefix: str,
) -> None:
    features: pd.DataFrame = artifacts["features"]
    metadata: dict[str, Any] = artifacts["metadata"]
    signals: dict[str, pd.DataFrame] = artifacts["signals"]
    durations = pd.to_numeric(features.get("segment_duration_s"), errors="coerce").dropna()
    duration_label = (
        f"{durations.min():.2f}–{durations.max():.2f} s"
        if not durations.empty
        else "Unavailable"
    )

    if analysis_time:
        try:
            time_label = datetime.fromisoformat(analysis_time).astimezone().strftime(
                "%d %b %Y, %H:%M %Z"
            )
        except ValueError:
            time_label = analysis_time
    else:
        time_label = datetime.now().astimezone().strftime("%d %b %Y, %H:%M %Z")

    with st.container(border=True, key=f"{key_prefix}_clinical_review"):
        st.header("Clinical Review Summary", icon=":material/health_and_safety:")
        st.subheader(source_name or "Uploaded ECG image", anchor=False)
        st.caption(f"Printed ECG image · Analysis date: {time_label}")
        summary_cols = st.columns(3)
        summary_cols[0].metric(
            "Image-extraction reliability",
            "Limited · calibration unverified",
            border=True,
        )
        summary_cols[1].metric(
            "Lead strips extracted",
            f"{len(signals)} / 12",
            border=True,
        )
        summary_cols[2].metric(
            "Extracted strip duration",
            duration_label,
            border=True,
        )
        st.caption(
            "This is a qualitative extraction-status indicator, not a numerical confidence "
            "score or diagnostic probability. The source image's physical calibration is "
            "unverified, and the short strips do not meet the trained models' input contract."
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
            else:
                st.caption("Patient/report metadata: unavailable from printed OCR.")
        st.warning(
            "V2 requires manual review because its overlay contains visible discontinuities "
            "and stray centerline marks. Do not treat its trace or derived measurements as verified.",
            title="V2 manual review required",
        )

        if printed_report is not None:
            st.subheader("Printed report measurements · OCR-extracted", anchor=False)
            printed_fields = (
                printed_report.printed_hr,
                printed_report.printed_pr,
                printed_report.printed_qrs,
                printed_report.printed_qt_qtc,
                printed_report.printed_axes,
                printed_report.printed_paper_speed,
                printed_report.printed_gain,
            )
            with st.grid("auto", min_column_width=165, gap="small"):
                for field in printed_fields:
                    with st.container(border=True):
                        st.metric(field.label, field.value)
                        confidence = (
                            f"OCR confidence {field.confidence:.0%}"
                            if field.confidence is not None
                            else "OCR confidence unavailable"
                        )
                        st.caption(
                            f"OCR-extracted · {confidence}"
                            if field.status == "extracted_unconfirmed"
                            else field.reason or "Unavailable from printed report OCR."
                        )

            interpretation = printed_report.printed_interpretation
            st.markdown("**Printed machine interpretation · OCR-extracted and unverified**")
            if interpretation.status == "extracted_unconfirmed":
                confidence = (
                    f" · OCR confidence {interpretation.confidence:.0%}"
                    if interpretation.confidence is not None
                    else ""
                )
                st.info(
                    f"{interpretation.value}{confidence}\n\n"
                    "This is the source machine's printed text—not a prediction from our "
                    "models or an independently confirmed diagnosis."
                )
            else:
                st.caption(
                    "Unavailable — "
                    + (
                        interpretation.reason
                        or "No interpretation text was confidently recognized."
                    )
                )

        hr_values = pd.to_numeric(features.get("HR_from_RR_bpm"), errors="coerce").dropna()
        rr_values = pd.to_numeric(features.get("RR_mean_ms"), errors="coerce").dropna()
        st.subheader(
            "Waveform-derived estimates · calculated independently",
            anchor=False,
        )
        measure_cols = st.columns(3)
        measure_cols[0].metric(
            "Median HR estimate",
            f"~{hr_values.median():.1f} bpm" if not hr_values.empty else "Unavailable",
            border=True,
        )
        measure_cols[1].metric(
            "Median RR estimate",
            f"~{rr_values.median():.0f} ms" if not rr_values.empty else "Unavailable",
            border=True,
        )
        measure_cols[2].metric("Waveform intervals", "Unavailable", border=True)
        st.caption(
            "HR/RR are low-reliability estimates from short strips and assumed image scale; "
            "they are not confirmed measurements. PQRST delineation and calibration are "
            "insufficient for PR, QRS, QT, QTc, or ST waveform intervals."
        )
        st.info(
            "Four-model inference is disabled for these short image strips. They are not "
            "repeated, padded, or sent to the trained models.",
            title="Model input validation not met",
        )


def _render_package_technical_audit(
    artifacts: dict[str, Any],
    *,
    source_sha256: str | None,
    processing: ECGImagePageProcessing | None,
    printed_report: PrintedECGReport | None,
) -> None:
    metadata: dict[str, Any] = artifacts["metadata"]
    st.caption(
        "Engineering diagnostics are retained here for audit. The image-extraction status "
        "is qualitative; these proxy values are not clinical measurements."
    )
    st.markdown("**Fixed-ROI sample match**")
    st.code(f"SHA-256: {source_sha256 or 'Unavailable'}")
    audit_keys = (
        "input",
        "input_sha256",
        "image_dimensions_px",
        "calibration",
        "roi",
        "roi_layout",
        "roi_coordinates",
        "roi_config",
        "extraction_method",
        "important_limitations",
    )
    audit_metadata = {
        key: metadata[key] for key in audit_keys if metadata.get(key) is not None
    }
    st.json(audit_metadata)

    if printed_report is not None and printed_report.raw_header_lines:
        raw_ocr = pd.DataFrame(
            [
                {
                    "Verbatim OCR text": text,
                    "Confidence": f"{confidence:.0%}",
                    "Source region": region,
                }
                for text, confidence, region in printed_report.raw_header_lines
            ]
        )
        st.markdown("**Raw printed header/footer OCR**")
        st.dataframe(
            raw_ocr,
            hide_index=True,
            width="stretch",
            alt="Verbatim printed OCR text, confidence, and source region",
        )

    st.markdown("**Lead-wise extraction quality proxies**")
    st.dataframe(
        artifacts["quality"],
        hide_index=True,
        width="stretch",
        alt="Lead-wise trace coverage, SNR proxy, noise measurements, and heuristic quality flags",
    )

    if processing is not None:
        inspection = processing.inspection
        reconstruction = processing.reconstruction
        st.markdown("**Image processing and model-input validation log**")
        st.json(
            {
                "orientation_degrees": inspection.orientation_degrees,
                "orientation_confirmed": inspection.orientation_confirmed,
                "grid_detected": inspection.grid_detected,
                "pixels_per_mm": inspection.pixels_per_mm,
                "grid_confidence": inspection.grid_confidence,
                "calibration_confirmed": inspection.calibration_confirmed,
                "calibration_confidence": inspection.calibration_confidence,
                "lead_durations_s": reconstruction.lead_durations,
                "lead_missing_segments_s": reconstruction.lead_missing_segments,
                "model_input_validated": reconstruction.signal is not None,
            }
        )
        if reconstruction.reason:
            st.code(reconstruction.reason)
        if reconstruction.warnings:
            st.write(list(reconstruction.warnings))


def render_package_image_results(
    source_sha256: str | None,
    original_image: object,
    *,
    processing: ECGImagePageProcessing | None = None,
    printed_report: PrintedECGReport | None = None,
    source_name: str = "",
    key_prefix: str = "pkg",
    analysis_time: str | None = None,
) -> bool:
    """Render the matching sample report in clinical, detailed, and audit layers."""
    if not matching_package_output(source_sha256):
        return False

    if printed_report is None and processing is not None:
        printed_report = extract_printed_ecg_report(
            None,
            ocr_spans=processing.inspection.ocr_spans,
            ocr_text=processing.inspection.ocr_text,
            run_targeted_ocr=False,
        )

    try:
        artifacts = _load_package_artifacts()
    except (OSError, json.JSONDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.warning(f"Package extraction outputs could not be displayed: {exc}")
        return False

    _render_package_clinical_summary(
        artifacts,
        source_name=source_name,
        printed_report=printed_report,
        analysis_time=analysis_time,
        key_prefix=key_prefix,
    )
    with st.expander("Detailed ECG Analysis", expanded=False):
        st.caption(
            "The full seven-section report below includes all twelve lead waveforms and R-peak "
            "markers, lead-wise HR/RR estimates, measurement limitations, overlays, and the "
            "research disclaimer."
        )
        _render_full_package_extraction_report(
            source_sha256,
            original_image,
            processing=processing,
            printed_report=printed_report,
            source_name=source_name,
            key_prefix=f"{key_prefix}_detail",
        )

    with st.expander("Technical Extraction Audit", expanded=False):
        _render_package_technical_audit(
            artifacts,
            source_sha256=source_sha256,
            processing=processing,
            printed_report=printed_report,
        )
    return True
