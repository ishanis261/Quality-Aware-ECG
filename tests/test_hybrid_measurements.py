"""Tests for display-only hybrid printed-OCR vs waveform measurements."""

from __future__ import annotations

import json
import unittest

from streamlit.testing.v1 import AppTest

from ui.ecg_printed_report import PrintedECGReport, PrintedOCRField
from ui.hybrid_measurements import (
    build_hybrid_measurements,
    hybrid_measurement_rows,
    hybrid_measurements_have_values,
    printed_values_from_report,
    waveform_entry,
)
from ui.report_exports import build_csv_report
from ui.report_serialization import serialize_research_report


def _field(
    label: str,
    value: str = "Unavailable",
    *,
    extracted: bool = False,
) -> PrintedOCRField:
    if extracted:
        return PrintedOCRField(
            label=label,
            value=value,
            status="extracted_unconfirmed",
            confidence=0.9,
        )
    return PrintedOCRField(
        label=label,
        value=value,
        status="unavailable",
        reason="Not extracted in test.",
    )


def _printed_report(
    *,
    hr: PrintedOCRField | None = None,
    pr: PrintedOCRField | None = None,
    qrs: PrintedOCRField | None = None,
    qt_qtc: PrintedOCRField | None = None,
    axes: PrintedOCRField | None = None,
) -> PrintedECGReport:
    return PrintedECGReport(
        patient_metadata=(),
        printed_hr=hr or _field("Printed heart rate"),
        printed_pr=pr or _field("Printed PR interval"),
        printed_qrs=qrs or _field("Printed QRS duration"),
        printed_qt_qtc=qt_qtc or _field("Printed QT / QTc"),
        printed_axes=axes or _field("Printed P / QRS / T axes"),
        printed_paper_speed=_field("Printed paper speed"),
        printed_gain=_field("Printed gain"),
        printed_interpretation=_field("Printed automated ECG interpretation"),
        raw_header_lines=(),
    )


def _render_hybrid_section_for_test(printed_report, waveform_measurements):
    from ui import dashboard

    dashboard._render_hybrid_measurements(printed_report, waveform_measurements)


class PrintedValuesTests(unittest.TestCase):
    def test_extracts_numeric_printed_values(self) -> None:
        report = _printed_report(
            hr=_field("Printed heart rate", "72 bpm", extracted=True),
            pr=_field("Printed PR interval", "158 ms", extracted=True),
            qrs=_field("Printed QRS duration", "92 ms", extracted=True),
            qt_qtc=_field("Printed QT / QTc", "340 / 462 ms", extracted=True),
            axes=_field("Printed P / QRS / T axes", "60°", extracted=True),
        )

        values = printed_values_from_report(report)

        self.assertEqual(values["HR_bpm"], 72.0)
        self.assertEqual(values["PR_ms"], 158.0)
        self.assertEqual(values["QRS_ms"], 92.0)
        self.assertEqual(values["QT_ms"], 340.0)
        self.assertEqual(values["QTc_ms"], 462.0)
        self.assertEqual(values["Axis_deg"], 60.0)

    def test_unavailable_and_out_of_range_printed_values_are_none(self) -> None:
        report = _printed_report(
            hr=_field("Printed heart rate", "999 bpm", extracted=True),
        )

        values = printed_values_from_report(report)

        self.assertIsNone(values["HR_bpm"])
        self.assertIsNone(values["PR_ms"])
        self.assertIsNone(values["QT_ms"])

    def test_qt_only_and_multi_axis_strings_are_not_reduced(self) -> None:
        report = _printed_report(
            qt_qtc=_field(
                "Printed QT / QTc",
                "QT 340 ms (QTc unavailable)",
                extracted=True,
            ),
            axes=_field("Printed P / QRS / T axes", "60 80°", extracted=True),
        )

        values = printed_values_from_report(report)

        self.assertEqual(values["QT_ms"], 340.0)
        self.assertIsNone(values["QTc_ms"])
        self.assertIsNone(values["Axis_deg"])

    def test_none_report_yields_all_none(self) -> None:
        values = printed_values_from_report(None)

        self.assertTrue(all(value is None for value in values.values()))


class BuildHybridMeasurementsTests(unittest.TestCase):
    def test_printed_value_preferred_and_unverified_label_retained(self) -> None:
        hybrid = build_hybrid_measurements(
            {"HR_bpm": 72.0},
            {"HR_bpm": waveform_entry(70.0, valid_beats=9, lead="II")},
        )

        measurement = hybrid["measurements"]["HR_bpm"]
        self.assertEqual(measurement["display_value"], 72.0)
        self.assertEqual(measurement["display_source"], "printed_OCR")
        self.assertEqual(measurement["printed_OCR_value"], 72.0)
        self.assertEqual(measurement["waveform_value"], 70.0)
        self.assertEqual(measurement["waveform_valid_beats"], 9)
        self.assertEqual(measurement["absolute_difference"], 2.0)
        self.assertFalse(measurement["requires_review"])
        self.assertIn("unverified", hybrid["source_labels"]["printed_OCR"])

    def test_waveform_fallback_when_printed_unavailable(self) -> None:
        hybrid = build_hybrid_measurements(
            {"PR_ms": None},
            {"PR_ms": waveform_entry(160.0, valid_beats=8, lead="II")},
        )

        measurement = hybrid["measurements"]["PR_ms"]
        self.assertEqual(measurement["display_value"], 160.0)
        self.assertEqual(measurement["display_source"], "waveform_calculation")
        self.assertIsNone(measurement["printed_OCR_value"])
        self.assertIsNone(measurement["absolute_difference"])

    def test_out_of_range_printed_value_falls_back_to_waveform(self) -> None:
        hybrid = build_hybrid_measurements(
            {"HR_bpm": 999.0},
            {"HR_bpm": waveform_entry(72.0, valid_beats=10, lead="II")},
        )

        measurement = hybrid["measurements"]["HR_bpm"]
        self.assertEqual(measurement["display_source"], "waveform_calculation")
        self.assertIsNone(measurement["printed_OCR_value"])

    def test_review_threshold_boundaries(self) -> None:
        at_threshold = build_hybrid_measurements(
            {"HR_bpm": 80.0, "PR_ms": 180.0},
            {
                "HR_bpm": waveform_entry(72.0, valid_beats=10),
                "PR_ms": waveform_entry(160.0, valid_beats=10),
            },
        )
        self.assertFalse(at_threshold["measurements"]["HR_bpm"]["requires_review"])
        self.assertFalse(at_threshold["measurements"]["PR_ms"]["requires_review"])

        over_threshold = build_hybrid_measurements(
            {"HR_bpm": 80.5, "PR_ms": 181.0},
            {
                "HR_bpm": waveform_entry(72.0, valid_beats=10),
                "PR_ms": waveform_entry(160.0, valid_beats=10),
            },
        )
        self.assertTrue(over_threshold["measurements"]["HR_bpm"]["requires_review"])
        self.assertTrue(over_threshold["measurements"]["PR_ms"]["requires_review"])

    def test_axis_threshold_uses_separate_30_degree_circular_rule(self) -> None:
        within = build_hybrid_measurements(
            {"Axis_deg": 60.0},
            {"Axis_deg": waveform_entry(85.0, valid_beats=0, lead="I + aVF")},
        )
        axis_within = within["measurements"]["Axis_deg"]
        self.assertEqual(axis_within["absolute_difference"], 25.0)
        self.assertFalse(axis_within["requires_review"])
        self.assertEqual(axis_within["comparison_status"], "compared")
        self.assertEqual(within["review_thresholds"]["Axis_deg"], 30.0)
        self.assertEqual(within["review_threshold_units"]["Axis_deg"], "degrees")
        self.assertEqual(within["review_threshold_units"]["HR_bpm"], "bpm")
        self.assertEqual(within["review_threshold_units"]["PR_ms"], "ms")

        over = build_hybrid_measurements(
            {"Axis_deg": 60.0},
            {"Axis_deg": waveform_entry(95.0, valid_beats=0, lead="I + aVF")},
        )
        axis_over = over["measurements"]["Axis_deg"]
        self.assertEqual(axis_over["absolute_difference"], 35.0)
        self.assertTrue(axis_over["requires_review"])

    def test_axis_wraparound_uses_circular_difference(self) -> None:
        hybrid = build_hybrid_measurements(
            {"Axis_deg": 179.0},
            {"Axis_deg": waveform_entry(-179.0, valid_beats=0, lead="I + aVF")},
        )

        axis = hybrid["measurements"]["Axis_deg"]
        self.assertEqual(axis["absolute_difference"], 2.0)
        self.assertFalse(axis["requires_review"])

    def test_qtc_difference_is_informational_when_method_unknown(self) -> None:
        hybrid = build_hybrid_measurements(
            {"QTc_ms": 462.0, "QT_ms": 380.0},
            {
                "QTc_ms": waveform_entry(421.0, valid_beats=10, lead="II"),
                "QT_ms": waveform_entry(340.0, valid_beats=10, lead="II"),
            },
        )

        qtc = hybrid["measurements"]["QTc_ms"]
        self.assertEqual(qtc["printed_OCR_value"], 462.0)
        self.assertEqual(qtc["waveform_value"], 421.0)
        self.assertEqual(qtc["absolute_difference"], 41.0)
        self.assertEqual(qtc["comparison_status"], "method_not_comparable")
        self.assertFalse(qtc["requires_review"])

        qt = hybrid["measurements"]["QT_ms"]
        self.assertEqual(qt["comparison_status"], "compared")
        self.assertTrue(qt["requires_review"])

        rows = hybrid_measurement_rows(hybrid)
        qtc_row = next(row for row in rows if row["Measurement"] == "QTc interval")
        self.assertEqual(qtc_row["Absolute difference"], "41 ms")
        self.assertEqual(qtc_row["Review"], "n/a (method)")

    def test_missing_everything_is_unavailable(self) -> None:
        hybrid = build_hybrid_measurements(None, None)

        self.assertFalse(hybrid_measurements_have_values(hybrid))
        for measurement in hybrid["measurements"].values():
            self.assertEqual(measurement["display_source"], "unavailable")
            self.assertIsNone(measurement["display_value"])
            self.assertFalse(measurement["requires_review"])

    def test_rows_and_serialization_are_display_ready(self) -> None:
        hybrid = build_hybrid_measurements(
            {"HR_bpm": 90.0},
            {"HR_bpm": waveform_entry(72.0, valid_beats=11, lead="II")},
        )

        rows = hybrid_measurement_rows(hybrid)
        hr_row = next(row for row in rows if row["Measurement"] == "Heart rate")
        self.assertEqual(hr_row["Displayed value"], "90 bpm")
        self.assertEqual(hr_row["Source"], "Printed OCR (unverified)")
        self.assertEqual(hr_row["Waveform"], "72 bpm")
        self.assertEqual(hr_row["Valid beats"], 11)
        self.assertEqual(hr_row["Review"], "Review")

        parsed = json.loads(serialize_research_report({"hybrid": hybrid}))
        self.assertEqual(parsed["hybrid"]["measurements"]["HR_bpm"]["display_value"], 90.0)

    def test_csv_export_ignores_hybrid_section_safely(self) -> None:
        hybrid = build_hybrid_measurements({"HR_bpm": 90.0}, {})
        report = {
            "record_id": "test",
            "record": {"id": "test"},
            "summary_features": {"heart_rate_bpm": 72.0},
            "record_reliability": [{"record_reliability_score": 0.9}],
            "hybrid_measurements": hybrid,
        }

        csv_bytes = build_csv_report(report)

        self.assertIn(b"Heart rate (bpm)", csv_bytes)
        self.assertIn(b"72", csv_bytes)


class HybridDashboardAppTests(unittest.TestCase):
    def test_hybrid_section_renders_both_sources_and_review_flag(self) -> None:
        report = _printed_report(
            hr=_field("Printed heart rate", "90 bpm", extracted=True),
        )
        app = AppTest.from_function(
            _render_hybrid_section_for_test,
            args=(
                report,
                {"HR_bpm": waveform_entry(72.0, valid_beats=11, lead="II")},
            ),
        )

        app.run(timeout=30)

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(app.dataframe)
        frame = app.dataframe[0].value
        hr_row = frame.loc[frame["Measurement"] == "Heart rate"].iloc[0]
        self.assertEqual(hr_row["Displayed value"], "90 bpm")
        self.assertEqual(hr_row["Source"], "Printed OCR (unverified)")
        self.assertEqual(hr_row["Waveform"], "72 bpm")
        self.assertEqual(int(hr_row["Valid beats"]), 11)
        self.assertEqual(hr_row["Review"], "Review")
        captions = " ".join(item.value for item in app.caption)
        self.assertIn("unverified", captions)
        self.assertIn("Bazett", captions)
        self.assertIn("not identified", captions)

    def test_qtc_row_shows_method_not_applicable_without_review(self) -> None:
        report = _printed_report(
            qt_qtc=_field("Printed QT / QTc", "340 / 462 ms", extracted=True),
        )
        app = AppTest.from_function(
            _render_hybrid_section_for_test,
            args=(
                report,
                {"QTc_ms": waveform_entry(421.0, valid_beats=10, lead="II")},
            ),
        )

        app.run(timeout=30)

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(app.dataframe)
        frame = app.dataframe[0].value
        qtc_row = frame.loc[frame["Measurement"] == "QTc interval"].iloc[0]
        self.assertEqual(qtc_row["Displayed value"], "462 ms")
        self.assertEqual(qtc_row["Waveform"], "421 ms")
        self.assertEqual(qtc_row["Absolute difference"], "41 ms")
        self.assertEqual(qtc_row["Review"], "n/a (method)")
        captions = " ".join(item.value for item in app.caption)
        self.assertIn("Bazett", captions)
        self.assertIn("not identified", captions)

    def test_hybrid_section_suppressed_without_values(self) -> None:
        app = AppTest.from_function(
            _render_hybrid_section_for_test,
            args=(_printed_report(), {}),
        )

        app.run(timeout=30)

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertFalse(app.dataframe)


if __name__ == "__main__":
    unittest.main()
