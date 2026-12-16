"""Hybrid reconciliation of printed-OCR and waveform-derived measurements.

Display-only research logic: printed values read from an ECG report by the
existing RapidOCR pipeline (see ``ui.ecg_printed_report``) are preferred for
display when present, waveform-derived values are used when a printed value
is unavailable, and both values are retained with their absolute difference
when both exist. Large disagreements are flagged for review instead of being
silently resolved. Printed values always keep their unverified label because
they are machine-generated text read by OCR, not independent measurements.

This module never feeds model features, reliability scoring, risk
assessment, or model predictions; it only organizes values that existing
dashboard summaries already calculated.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from ui.ecg_printed_report import PrintedECGReport

HYBRID_METRICS = ("HR_bpm", "PR_ms", "QRS_ms", "QT_ms", "QTc_ms", "Axis_deg")

METRIC_LABELS = {
    "HR_bpm": "Heart rate",
    "PR_ms": "PR interval",
    "QRS_ms": "QRS duration",
    "QT_ms": "QT interval",
    "QTc_ms": "QTc interval",
    "Axis_deg": "Cardiac axis",
}

METRIC_UNITS = {
    "HR_bpm": "bpm",
    "PR_ms": "ms",
    "QRS_ms": "ms",
    "QT_ms": "ms",
    "QTc_ms": "ms",
    "Axis_deg": "°",
}

PRINTED_RANGES: dict[str, tuple[float, float]] = {
    "HR_bpm": (20.0, 250.0),
    "PR_ms": (60.0, 500.0),
    "QRS_ms": (40.0, 300.0),
    "QT_ms": (150.0, 900.0),
    "QTc_ms": (150.0, 900.0),
    "Axis_deg": (-180.0, 180.0),
}

AXIS_REVIEW_THRESHOLD_DEG = 30.0

REVIEW_THRESHOLDS: dict[str, float] = {
    "HR_bpm": 8.0,
    "PR_ms": 20.0,
    "QRS_ms": 20.0,
    "QT_ms": 20.0,
    "QTc_ms": 20.0,
    "Axis_deg": AXIS_REVIEW_THRESHOLD_DEG,
}

REVIEW_THRESHOLD_UNITS: dict[str, str] = {
    "HR_bpm": "bpm",
    "PR_ms": "ms",
    "QRS_ms": "ms",
    "QT_ms": "ms",
    "QTc_ms": "ms",
    "Axis_deg": "degrees",
}

PRINTED_SOURCE_LABEL = (
    "Printed on ECG report (OCR-extracted — unverified printout value)"
)
WAVEFORM_SOURCE_LABEL = "Waveform-derived measurement"
SOURCE_LABELS = {
    "printed_OCR": PRINTED_SOURCE_LABEL,
    "waveform_calculation": WAVEFORM_SOURCE_LABEL,
}

_NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
_QT_QTC_PAIR_PATTERN = re.compile(
    r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*ms\s*",
    flags=re.IGNORECASE,
)
_QT_VALUE_PATTERN = re.compile(r"\bQT\s+(\d+(?:\.\d+)?)\s*ms\b", flags=re.IGNORECASE)
_QTC_VALUE_PATTERN = re.compile(r"\bQTc\s+(\d+(?:\.\d+)?)\s*ms\b", flags=re.IGNORECASE)


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _printed_bounded(metric: str, value: Any) -> float | None:
    number = _finite_float(value)
    if number is None:
        return None
    low, high = PRINTED_RANGES[metric]
    return number if low <= number <= high else None


def _circular_axis_difference_deg(first: float, second: float) -> float:
    linear = abs(first - second) % 360.0
    return float(min(linear, 360.0 - linear))


def _first_number(text: str) -> float | None:
    match = _NUMBER_PATTERN.search(text)
    return _finite_float(match.group(0)) if match else None


def _single_axis_number(text: str) -> float | None:
    numbers = _NUMBER_PATTERN.findall(text)
    if len(numbers) != 1:
        return None
    return _finite_float(numbers[0])


def printed_values_from_report(
    report: PrintedECGReport | None,
) -> dict[str, float | None]:
    """Return numeric printed-OCR values keyed by hybrid metric name."""
    values: dict[str, float | None] = {metric: None for metric in HYBRID_METRICS}
    if report is None:
        return values

    def extracted(field: Any) -> bool:
        return getattr(field, "status", None) == "extracted_unconfirmed"

    if extracted(report.printed_hr):
        values["HR_bpm"] = _printed_bounded("HR_bpm", _first_number(report.printed_hr.value))
    if extracted(report.printed_pr):
        values["PR_ms"] = _printed_bounded("PR_ms", _first_number(report.printed_pr.value))
    if extracted(report.printed_qrs):
        values["QRS_ms"] = _printed_bounded("QRS_ms", _first_number(report.printed_qrs.value))

    qt_qtc = report.printed_qt_qtc
    if extracted(qt_qtc):
        pair = _QT_QTC_PAIR_PATTERN.fullmatch(qt_qtc.value)
        if pair:
            values["QT_ms"] = _printed_bounded("QT_ms", pair.group(1))
            values["QTc_ms"] = _printed_bounded("QTc_ms", pair.group(2))
        else:
            qt_match = _QT_VALUE_PATTERN.search(qt_qtc.value)
            if qt_match:
                values["QT_ms"] = _printed_bounded("QT_ms", qt_match.group(1))
            qtc_match = _QTC_VALUE_PATTERN.search(qt_qtc.value)
            if qtc_match:
                values["QTc_ms"] = _printed_bounded("QTc_ms", qtc_match.group(1))

    if extracted(report.printed_axes):
        values["Axis_deg"] = _printed_bounded(
            "Axis_deg", _single_axis_number(report.printed_axes.value)
        )
    return values


def waveform_entry(
    value: Any,
    *,
    valid_beats: int = 0,
    lead: str | None = "II",
) -> dict[str, Any]:
    """Normalize one waveform-derived value for hybrid reconciliation."""
    return {
        "value": _finite_float(value),
        "valid_beats": int(valid_beats) if valid_beats else 0,
        "lead": str(lead) if lead else None,
    }


def build_hybrid_measurements(
    printed_values: Mapping[str, Any] | None,
    waveform_values: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Reconcile printed-OCR and waveform-derived measurements for display.

    Printed values are range-gated defensively; waveform values are only
    checked for finiteness because they come from already-validated interval
    summaries. Neither source is altered for any downstream calculation.
    """
    printed_values = printed_values or {}
    waveform_values = waveform_values or {}
    measurements: dict[str, Any] = {}
    for metric in HYBRID_METRICS:
        printed_value = _printed_bounded(metric, printed_values.get(metric))
        raw_waveform = waveform_values.get(metric)
        if isinstance(raw_waveform, Mapping):
            waveform_value = _finite_float(raw_waveform.get("value"))
            waveform_lead = raw_waveform.get("lead")
            waveform_lead = str(waveform_lead) if waveform_lead else None
            try:
                valid_beats = int(raw_waveform.get("valid_beats", 0) or 0)
            except (TypeError, ValueError):
                valid_beats = 0
        else:
            waveform_value = _finite_float(raw_waveform)
            waveform_lead = None
            valid_beats = 0

        if printed_value is not None:
            display_value, display_source = printed_value, "printed_OCR"
        elif waveform_value is not None:
            display_value, display_source = waveform_value, "waveform_calculation"
        else:
            display_value, display_source = None, "unavailable"

        difference = None
        requires_review = False
        comparison_status = "not_compared"
        if printed_value is not None and waveform_value is not None:
            if metric == "Axis_deg":
                difference = _circular_axis_difference_deg(
                    printed_value, waveform_value
                )
                requires_review = bool(difference > AXIS_REVIEW_THRESHOLD_DEG)
                comparison_status = "compared"
            elif metric == "QTc_ms":
                difference = float(abs(printed_value - waveform_value))
                requires_review = False
                comparison_status = "method_not_comparable"
            else:
                difference = float(abs(printed_value - waveform_value))
                requires_review = bool(difference > REVIEW_THRESHOLDS[metric])
                comparison_status = "compared"

        measurements[metric] = {
            "display_value": display_value,
            "display_source": display_source,
            "printed_OCR_value": printed_value,
            "waveform_value": waveform_value,
            "waveform_lead": waveform_lead,
            "waveform_valid_beats": valid_beats,
            "absolute_difference": difference,
            "comparison_status": comparison_status,
            "requires_review": requires_review,
        }

    return {
        "status": "display_only_research_estimates",
        "source_labels": dict(SOURCE_LABELS),
        "review_thresholds": dict(REVIEW_THRESHOLDS),
        "review_threshold_units": dict(REVIEW_THRESHOLD_UNITS),
        "measurements": measurements,
        "limitations": [
            "Printed values are unverified machine-generated printout text read by OCR.",
            "Waveform values depend on delineation, calibration, and lead selection.",
            "The printed QTc correction method is not identified by the OCR parser; "
            "waveform QTc in this project uses Bazett correction.",
            "A multi-value printed axis string is not reduced to a single hybrid value.",
            "Axis disagreement uses the circular angular difference "
            "min(|difference|, 360 - |difference|) with a 30-degree review threshold.",
            "Hybrid display values are never used as model features or predictions.",
            "Do not use these outputs for diagnosis or patient management.",
        ],
    }


def hybrid_measurements_have_values(hybrid: Mapping[str, Any]) -> bool:
    """Return True when at least one source supplied a numeric value."""
    measurements = hybrid.get("measurements")
    if not isinstance(measurements, Mapping):
        return False
    return any(
        isinstance(item, Mapping)
        and (
            item.get("printed_OCR_value") is not None
            or item.get("waveform_value") is not None
        )
        for item in measurements.values()
    )


def hybrid_measurement_rows(hybrid: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return display-ready rows for the hybrid measurements table."""
    measurements = hybrid.get("measurements")
    if not isinstance(measurements, Mapping):
        return []

    def format_value(metric: str, value: Any) -> str:
        number = _finite_float(value)
        if number is None:
            return "Not available"
        unit = METRIC_UNITS[metric]
        if metric == "Axis_deg":
            return f"{number:g}{unit}"
        return f"{number:g} {unit}"

    rows: list[dict[str, Any]] = []
    for metric in HYBRID_METRICS:
        item = measurements.get(metric)
        if not isinstance(item, Mapping):
            continue
        source = item.get("display_source")
        source_label = {
            "printed_OCR": "Printed OCR (unverified)",
            "waveform_calculation": "Waveform",
            "unavailable": "Unavailable",
        }.get(str(source), "Unavailable")
        difference = _finite_float(item.get("absolute_difference"))
        if item.get("comparison_status") == "method_not_comparable":
            review_label = "n/a (method)"
        elif item.get("requires_review"):
            review_label = "Review"
        else:
            review_label = "—"
        rows.append(
            {
                "Measurement": METRIC_LABELS[metric],
                "Displayed value": format_value(metric, item.get("display_value")),
                "Source": source_label,
                "Printed OCR": format_value(metric, item.get("printed_OCR_value")),
                "Waveform": format_value(metric, item.get("waveform_value")),
                "Waveform lead": item.get("waveform_lead") or "—",
                "Valid beats": int(item.get("waveform_valid_beats", 0) or 0),
                "Absolute difference": (
                    format_value(metric, difference) if difference is not None else "—"
                ),
                "Review": review_label,
            }
        )
    return rows
