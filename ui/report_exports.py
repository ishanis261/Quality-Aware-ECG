"""Branded PDF and high-resolution PNG exports for actual session reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
import math
import re
import unicodedata
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as ReportImage,
    KeepTogether,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#08141e")
TEAL = colors.HexColor("#39c9c1")
PALE = colors.HexColor("#e5eef2")
MUTED = colors.HexColor("#9db2bc")


def build_waveform_png(
    signal: np.ndarray,
    lead_names: Sequence[str],
    sampling_rate_hz: float,
) -> bytes:
    """Render the already-analyzed physical ECG signal for the PDF report."""
    data = np.asarray(signal, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(lead_names) or sampling_rate_hz <= 0:
        raise ValueError("Waveform plot requires a valid signal and matching lead names.")
    time_axis = np.arange(data.shape[0], dtype=float) / sampling_rate_hz
    figure = Figure(figsize=(10.5, 6.0), dpi=180, facecolor="#08141e")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(6, 2, sharex="col")
    for index, (axis, lead) in enumerate(zip(axes.flat, lead_names)):
        axis.set_facecolor("#0b1c27")
        axis.plot(time_axis, data[:, index], color="#39c9c1", linewidth=0.55)
        axis.set_title(str(lead), loc="left", color="#e5eef2", fontsize=7, pad=2)
        axis.grid(True, color="#294552", linewidth=0.35)
        axis.tick_params(colors="#9db2bc", labelsize=5, length=2)
        axis.spines[:].set_color("#294552")
        axis.set_ylabel("mV", color="#9db2bc", fontsize=5)
        axis.set_xlim(float(time_axis[0]), float(time_axis[-1]))
    for axis in axes[-1, :]:
        axis.set_xlabel("Time (s)", color="#9db2bc", fontsize=6)
    figure.tight_layout(pad=0.6)
    output = BytesIO()
    canvas.print_png(output)
    figure.clear()
    return output.getvalue()


def _plain(value: Any) -> str:
    if value is None:
        return "Not available"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        text = str(value).strip()
        return text if text else "Not available"
    if not math.isfinite(number):
        return "Not available"
    if number.is_integer():
        return str(int(number))
    return f"{number:.3f}".rstrip("0").rstrip(".")


def _with_unit(value: Any, unit: str) -> str:
    text = _plain(value)
    return f"{text} {unit}" if text != "Not available" else "Not available"


def _ascii(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "replace").decode("ascii")
    return re.sub(r"\s+", " ", text).strip()


def _paragraph(value: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(_ascii(value)), style)


def _page_chrome(canvas: Any, document: Any) -> None:
    canvas.saveState()
    width, height = letter
    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 0.18 * inch, width, 0.18 * inch, stroke=0, fill=1)
    canvas.setFillColor(TEAL)
    canvas.rect(0, height - 0.18 * inch, 1.65 * inch, 0.18 * inch, stroke=0, fill=1)
    canvas.setStrokeColor(colors.HexColor("#294552"))
    canvas.line(0.55 * inch, 0.48 * inch, width - 0.55 * inch, 0.48 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.55 * inch, 0.3 * inch, "QUALITY-AWARE ECG  |  RESEARCH USE ONLY")
    canvas.drawRightString(width - 0.55 * inch, 0.3 * inch, f"Page {document.page}")
    canvas.restoreState()


def _table(
    rows: Sequence[Sequence[Any]],
    widths: Sequence[float] | None = None,
    header: bool = True,
) -> Table:
    if not rows:
        rows = (("Details",), ("Not available",))
    column_count = max(len(row) for row in rows)
    if widths is None:
        widths = [7.4 * inch / column_count] * column_count
    header_style = ParagraphStyle(
        "ReportTableHeader",
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=8.5,
        textColor=TEAL,
    )
    cell_style = ParagraphStyle(
        "ReportTableCell",
        fontName="Helvetica",
        fontSize=7,
        leading=8.5,
        textColor=PALE,
    )
    normalized = []
    for row_index, row in enumerate(rows):
        style = header_style if header and row_index == 0 else cell_style
        normalized.append(
            [
                Paragraph(
                    escape(_ascii(cell if cell is not None else "Not available")),
                    style,
                )
                for cell in row
            ]
        )
    table = LongTable(
        normalized,
        colWidths=widths,
        repeatRows=1 if header else 0,
        hAlign="LEFT",
    )
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14313d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 1 if header else 0), (-1, -1), PALE),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#0d202b")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#0d202b"), colors.HexColor("#102630")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#294552")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
    ]
    if not header:
        commands = [command for command in commands if command[0] != "ROWBACKGROUNDS"]
    table.setStyle(TableStyle(commands))
    return table


def _frame_table(
    records: Any,
    preferred_columns: Sequence[str] | None = None,
) -> list[list[str]]:
    if not isinstance(records, list) or not records:
        return [["Details"], ["Not available"]]
    if not all(isinstance(row, Mapping) for row in records):
        return [["Details"], ["Not available"]]
    columns = list(preferred_columns or records[0].keys())
    columns = [column for column in columns if any(column in row for row in records)]
    if not columns:
        return [["Details"], ["Not available"]]
    rows: list[list[str]] = [[column.replace("_", " ").title() for column in columns]]
    for record in records:
        rows.append([_plain(record.get(column)) for column in columns])
    return rows


def _quality_label(score: Any) -> str:
    try:
        val = float(score)
    except (TypeError, ValueError, OverflowError):
        return "Not available"
    if not math.isfinite(val):
        return "Not available"
    if val >= 0.75:
        return "Good"
    if val >= 0.50:
        return "Moderate"
    return "Poor"


def build_pdf_report(
    report: Mapping[str, Any],
    waveform_png: bytes | None = None,
    source_image_png: bytes | None = None,
) -> bytes:
    """Render a clean doctor-facing multi-page PDF using only values present in the report payload."""
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.62 * inch,
        title="Quality-Aware ECG Clinical Research Report",
        author="Quality-Aware ECG dashboard",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ResearchTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=26,
            textColor=PALE,
            alignment=TA_LEFT,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=TEAL,
            spaceBefore=10,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=PALE,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportMuted",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=MUTED,
            spaceAfter=4,
        )
    )

    record = report.get("record", {})
    record = record if isinstance(record, Mapping) else {}
    summary = report.get("summary_features", {})
    summary = summary if isinstance(summary, Mapping) else {}
    availability = summary.get("measurement_availability", {})
    availability = availability if isinstance(availability, Mapping) else {}
    metadata = record.get("metadata", {})
    metadata = metadata if isinstance(metadata, Mapping) else {}
    source_name = metadata.get("source", "Not available")
    record_id = report.get("record_id", record.get("id", record.get("name", "Not available")))
    patient_id = _plain(metadata.get("patient_id"))
    age_val = _plain(metadata.get("age"))
    sex_val = _plain(metadata.get("sex"))
    rec_date = _plain(metadata.get("recording_date"))

    story: list[Any] = [
        _paragraph("Quality-Aware 12-Lead ECG", styles["ResearchTitle"]),
        _paragraph("Clinical research summary report", styles["Section"]),
        _paragraph(
            "Research use only. This prototype is not clinically validated and does not "
            "provide a confirmed diagnosis, risk percentage, or treatment prescription.",
            styles["ReportBody"],
        ),
        _table(
            [
                ["Record ID", "Patient ID", "Age / Sex", "Recording Date", "Input Source"],
                [
                    record_id,
                    patient_id,
                    f"{age_val} / {sex_val}" if age_val != "Not available" or sex_val != "Not available" else "Not available",
                    rec_date,
                    source_name,
                ],
            ],
            widths=[1.35 * inch, 1.15 * inch, 1.2 * inch, 1.35 * inch, 1.75 * inch],
        ),
        Spacer(1, 5),
        _table(
            [
                ["Signal Duration", "Sampling Rate", "Units", "Filename"],
                [
                    _with_unit(record.get("duration_seconds"), "s"),
                    _with_unit(record.get("sampling_rate_hz"), "Hz"),
                    _plain(record.get("units")),
                    _plain(metadata.get("filename", record.get("name"))),
                ],
            ],
            widths=[1.4 * inch, 1.4 * inch, 1.1 * inch, 2.9 * inch],
        ),
        Spacer(1, 6),
        _paragraph("Extracted measurements", styles["Section"]),
    ]
    measurement_labels = (
        ("Heart rate", "heart_rate_bpm", "bpm"),
        ("PR interval", "pr_interval_ms", "ms"),
        ("QRS duration", "qrs_duration_ms", "ms"),
        ("QT interval", "qt_interval_ms", "ms"),
        ("QTc (Bazett)", "qtc_bazett_ms", "ms"),
        ("QTc (Fridericia)", "qtc_fridericia_ms", "ms"),
        ("RR interval", "rr_interval_ms", "ms"),
        ("Cardiac axis", "cardiac_axis_deg", "deg"),
    )
    measurement_rows = [["Measurement", "Value", "Availability / Reliability"]]
    for label, key, unit in measurement_labels:
        value_str = _with_unit(summary.get(key), unit)
        avail_str = _plain(availability.get(key))
        if avail_str == "Not available":
            avail_str = "Available" if value_str != "Not available" else "Not available"
        measurement_rows.append([label, value_str, avail_str])
    story.append(
        _table(
            measurement_rows,
            widths=[2.0 * inch, 1.8 * inch, 3.0 * inch],
        )
    )
    reliability_rows = report.get("record_reliability", [])
    overall_score = None
    if isinstance(reliability_rows, list) and reliability_rows and isinstance(reliability_rows[0], Mapping):
        overall_score = reliability_rows[0].get("record_reliability_score")
    score_text = _plain(overall_score)
    quality_band = _quality_label(overall_score)
    score_display = f"{quality_band} ({score_text} / 1.00)" if score_text != "Not available" else "Not available"
    story.extend(
        [
            _paragraph("Overall signal quality", styles["Section"]),
            _paragraph(
                f"{score_display}. Signal reliability reflects technical waveform quality, "
                "not cardiac disease risk.",
                styles["ReportBody"],
            ),
        ]
    )
    if source_image_png:
        story.append(
            KeepTogether(
                [
                    _paragraph("Original uploaded ECG image", styles["Section"]),
                    ReportImage(BytesIO(source_image_png), width=7.0 * inch, height=3.2 * inch),
                ]
            )
        )
    if waveform_png:
        story.append(
            KeepTogether(
                [
                    _paragraph("ECG waveform visualization", styles["Section"]),
                    ReportImage(BytesIO(waveform_png), width=7.3 * inch, height=3.6 * inch),
                    _paragraph(
                        "Reconstructed 12-lead ECG waveform in physical mV.",
                        styles["ReportMuted"],
                    ),
                ]
            )
        )

    reconstruction = report.get("image_reconstruction")
    if isinstance(reconstruction, Mapping):
        story.append(_paragraph("Image digitization status and warnings", styles["Section"]))
        rec_conf = _plain(reconstruction.get("reconstruction_confidence"))
        story.append(
            _paragraph(
                f"Layout: {_plain(reconstruction.get('detected_layout'))} | "
                f"Reconstruction score: {rec_conf} | "
                f"Calibration confirmed: {_plain(reconstruction.get('calibration_confirmed'))}",
                styles["ReportBody"],
            )
        )
        warnings = reconstruction.get("warnings") or []
        for warning in warnings:
            story.append(_paragraph(f"- {warning}", styles["ReportBody"]))
        if reconstruction.get("reason"):
            story.append(_paragraph(reconstruction["reason"], styles["ReportBody"]))
        if not warnings and not reconstruction.get("reason"):
            story.append(_paragraph("No reconstruction warnings reported.", styles["ReportMuted"]))

    lead_table_rows = [["Lead", "Quality Label", "Reliability Score"]]
    raw_lead_rows = report.get("lead_reliability")
    if isinstance(raw_lead_rows, list) and raw_lead_rows:
        for row in raw_lead_rows:
            if isinstance(row, Mapping):
                l_name = _plain(row.get("lead"))
                l_score = row.get("normalized_lead_reliability_score")
                lead_table_rows.append([l_name, _quality_label(l_score), _plain(l_score)])
    else:
        lead_table_rows.append(["Not available", "Not available", "Not available"])

    assessment = report.get("risk_assessment", {})
    assessment = assessment if isinstance(assessment, Mapping) else {}
    category = str(assessment.get("category") or "Inconclusive")
    patterns = assessment.get("detected_patterns", [])
    has_patterns = isinstance(patterns, list) and len(patterns) > 0
    if category == "Inconclusive":
        clinical_status = "Inconclusive - insufficient signal quality"
    elif has_patterns:
        clinical_status = "Abnormality-related research flag detected"
    elif category == "Moderate":
        clinical_status = "Inconclusive - model disagreement observed"
    else:
        clinical_status = "No abnormality-related research flag detected"

    review_text = (
        "Recommended - arrange clinician review of the 12-lead ECG."
        if assessment.get("medical_review_recommended", True)
        else "Routine clinical correlation as indicated."
    )

    story.extend(
        [
            PageBreak(),
            _paragraph("Signal quality and lead reliability", styles["ResearchTitle"]),
            _table(
                lead_table_rows,
                widths=[2.0 * inch, 2.2 * inch, 2.6 * inch],
            ),
            Spacer(1, 8),
            _paragraph("Concise research findings", styles["Section"]),
            _paragraph(
                f"Research status: {clinical_status}. Workflow category: {_plain(category)}.",
                styles["ReportBody"],
            ),
            _paragraph(
                "Classification basis: research-only, not clinically validated risk levels.",
                styles["ReportMuted"],
            ),
            _paragraph(assessment.get("decision_reason", "Not available"), styles["ReportBody"]),
            _paragraph("Clinician review recommendation", styles["Section"]),
            _paragraph(review_text, styles["ReportBody"]),
            _paragraph(
                f"Guidance: {_plain(assessment.get('follow_up_guidance'))}",
                styles["ReportBody"],
            ),
        ]
    )
    if has_patterns:
        story.append(_paragraph("Relevant research abnormality categories", styles["Section"]))
        for pattern in patterns:
            if isinstance(pattern, Mapping):
                story.append(
                    _paragraph(
                        f"- {pattern.get('title', 'Pattern')} "
                        f"({pattern.get('supporting_model_count', 0)} of {pattern.get('valid_model_count', 0)} models): "
                        f"{pattern.get('may_indicate', '')}",
                        styles["ReportBody"],
                    )
                )

    story.extend(
        [
            PageBreak(),
            _paragraph("Saved model agreement and limitations", styles["ResearchTitle"]),
            _paragraph("Model evidence summary", styles["Section"]),
            _table(
                _frame_table(
                    assessment.get("model_evidence"),
                    ("model", "class_code", "score", "saved_threshold", "status"),
                )
            ),
            _paragraph("Emergency warning", styles["Section"]),
            _paragraph(
                "Severe symptoms such as chest pain, severe breathlessness, or fainting "
                "require immediate emergency medical attention. Do not wait for or rely "
                "on an automated ECG output.",
                styles["ReportBody"],
            ),
            _paragraph("Limitations and research disclaimer", styles["Section"]),
            _paragraph(
                report.get(
                    "interpretation_note",
                    "This system is a non-validated research prototype. Automated outputs "
                    "are not diagnoses, disease risk probabilities, or treatment prescriptions.",
                ),
                styles["ReportMuted"],
            ),
            _paragraph(
                "All measurements and model scores are copied from actual session outputs. "
                "Unavailable values are reported as Not available.",
                styles["ReportMuted"],
            ),
        ]
    )
    document.build(story, onFirstPage=_page_chrome, onLaterPages=_page_chrome)
    return buffer.getvalue()


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
    )
    for path in paths:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _wrap_pixels(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    width: int,
) -> list[str]:
    words = _ascii(text).split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), candidate, font=font)[2] > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def build_png_summary(report: Mapping[str, Any]) -> bytes:
    """Create a high-resolution single-page summary from a report payload."""
    width, height = 1800, 2400
    image = Image.new("RGB", (width, height), "#08141e")
    draw = ImageDraw.Draw(image)
    title_font = _font(64, bold=True)
    section_font = _font(34, bold=True)
    body_font = _font(27)
    small_font = _font(22)
    teal, white, muted = "#39c9c1", "#e5eef2", "#9db2bc"
    margin = 96
    content_width = width - 2 * margin
    y = 80
    draw.rounded_rectangle((margin, y, width - margin, y + 168), radius=26, fill="#10232f", outline="#294552", width=3)
    draw.rectangle((margin, y, margin + 18, y + 168), fill=teal)
    draw.text((margin + 48, y + 24), "QUALITY-AWARE ECG", font=title_font, fill=white)
    draw.text((margin + 50, y + 105), "RESEARCH SUMMARY  |  NOT FOR DIAGNOSIS", font=small_font, fill=teal)
    y += 205

    record = report.get("record", {})
    record = record if isinstance(record, Mapping) else {}
    metadata = record.get("metadata", {})
    metadata = metadata if isinstance(metadata, Mapping) else {}
    y += _draw_summary_section(
        draw,
        margin,
        content_width,
        y,
        "Record identification",
        [
            f"Record ID: {_plain(report.get('record_id', record.get('name')))}",
            f"Input source: {_plain(metadata.get('source'))}",
        ],
        section_font,
        body_font,
        teal,
        white,
    ) + 24
    summary = report.get("summary_features", {})
    summary = summary if isinstance(summary, Mapping) else {}
    measurements = [
        f"Heart rate: {_with_unit(summary.get('heart_rate_bpm'), 'bpm')}",
        f"PR interval: {_with_unit(summary.get('pr_interval_ms'), 'ms')}",
        f"QRS duration: {_with_unit(summary.get('qrs_duration_ms'), 'ms')}",
        f"QT interval: {_with_unit(summary.get('qt_interval_ms'), 'ms')}",
        f"QTc (Bazett): {_with_unit(summary.get('qtc_bazett_ms'), 'ms')}",
        f"QTc (Fridericia): {_with_unit(summary.get('qtc_fridericia_ms'), 'ms')}",
        f"RR interval: {_with_unit(summary.get('rr_interval_ms'), 'ms')}",
        f"Cardiac axis: {_with_unit(summary.get('cardiac_axis_deg'), 'deg')}",
    ]
    reliability_rows = report.get("record_reliability", [])
    score = None
    if isinstance(reliability_rows, list) and reliability_rows and isinstance(reliability_rows[0], Mapping):
        score = reliability_rows[0].get("record_reliability_score")
    score_text = _plain(score)
    measurements.append(
        "Overall signal reliability: "
        + (f"{score_text} / 1.00" if score_text != "Not available" else "Not available")
    )
    y += _draw_summary_section(
        draw, margin, content_width, y, "Main measurements", measurements,
        section_font, body_font, teal, white,
    ) + 24

    model_lines = []
    outputs = report.get("saved_model_outputs", {})
    if isinstance(outputs, Mapping):
        for model_name, output in outputs.items():
            if not isinstance(output, Mapping):
                continue
            scores = output.get("probabilities", [])
            thresholds = output.get("thresholds", {})
            decisions = output.get("predictions", [])
            score_row = scores[0] if isinstance(scores, list) and scores and isinstance(scores[0], Mapping) else {}
            threshold_row = thresholds if isinstance(thresholds, Mapping) else {}
            decision_row = decisions[0] if isinstance(decisions, list) and decisions and isinstance(decisions[0], Mapping) else {}
            class_results = [
                f"{class_name} {_plain(score_row.get(class_name))}/"
                f"{_plain(threshold_row.get(class_name))} "
                f"{'+' if decision_row.get(class_name) is True else '-'}"
                for class_name in output.get("class_names", [])
            ]
            detail = "; ".join(class_results) if class_results else "Scores not available"
            model_lines.append(f"{model_name.replace('_', ' ').title()}: {detail}")
    if not model_lines:
        model_lines = ["Model outputs: Not available"]
    y += _draw_summary_section(
        draw, margin, content_width, y, "Available saved model results", model_lines,
        section_font, small_font, teal, white,
    ) + 24
    assessment = report.get("risk_assessment", {})
    assessment = assessment if isinstance(assessment, Mapping) else {}
    patterns = assessment.get("detected_patterns", [])
    pattern_names = [
        str(pattern.get("title", "Possible pattern"))
        for pattern in patterns
        if isinstance(pattern, Mapping)
    ] if isinstance(patterns, list) else []
    normal_guidance = assessment.get("normal_class_guidance")
    if isinstance(normal_guidance, Mapping):
        pattern_names.append(
            str(normal_guidance.get("title", "NORM model output context"))
        )
    risk_lines = [
        f"Research workflow category: {_plain(assessment.get('category'))} (not clinically validated)",
        "Possible patterns: " + (", ".join(pattern_names) if pattern_names else "None reported"),
        f"Follow-up: {_plain(assessment.get('follow_up_guidance'))}",
    ]
    risk_height = _draw_summary_section(
        draw, margin, content_width, y, "Research assessment and follow-up", risk_lines,
        section_font, body_font, teal, white,
    )
    y += risk_height + 24
    disclaimer = (
        "Research use only. Not a diagnosis or medical advice. Model scores are "
        "uncalibrated research outputs; reliability is a heuristic engineering "
        "measure. Severe chest pain, severe breathlessness, or fainting requires "
        "immediate emergency medical attention."
    )
    footer_y = max(y, height - 300)
    draw.line((margin, footer_y, width - margin, footer_y), fill="#294552", width=3)
    line_y = footer_y + 28
    for line in _wrap_pixels(draw, disclaimer, small_font, content_width):
        draw.text((margin, line_y), line, font=small_font, fill=muted)
        line_y += 32

    output = BytesIO()
    image.save(output, format="PNG", dpi=(300, 300), optimize=True)
    return output.getvalue()


def _draw_summary_section(
    draw: ImageDraw.ImageDraw,
    x: int,
    width: int,
    y: int,
    title: str,
    lines: Sequence[str],
    section_font: ImageFont.ImageFont,
    body_font: ImageFont.ImageFont,
    accent: str,
    text_color: str,
) -> int:
    padding = 28
    title_height = 54
    line_height = 40
    content_height = sum(
        max(1, len(_wrap_pixels(draw, line, body_font, width - 2 * padding))) * line_height
        for line in lines
    )
    section_height = padding * 2 + title_height + content_height
    draw.rounded_rectangle(
        (x, y, x + width, y + section_height),
        radius=22,
        fill="#0d202b",
        outline="#294552",
        width=2,
    )
    draw.text((x + padding, y + padding), _ascii(title), font=section_font, fill=accent)
    current_y = y + padding + title_height
    for line in lines:
        wrapped = _wrap_pixels(draw, line, body_font, width - 2 * padding)
        for wrapped_line in wrapped:
            draw.text((x + padding, current_y), wrapped_line, font=body_font, fill=text_color)
            current_y += line_height
    return section_height
