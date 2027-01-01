"""Tests for printed ECG report OCR extraction and the 7-section image extraction report."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from PIL import Image, ImageDraw, ImageFont
from streamlit.testing.v1 import AppTest

from ui.ecg_image_processing import OCRSpan
from ui.ecg_printed_report import (
    PrintedOCRField,
    extract_printed_ecg_report,
    parse_printed_ecg_report,
    printed_report_as_dict,
)
from ui.package_image_results import matching_package_output
from ui.report_serialization import serialize_research_report


def _load_font(size: int = 22) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class ECGImageReportTests(unittest.TestCase):
    def test_parse_printed_ecg_report_extracts_measurements_metadata_and_interpretation(self) -> None:
        spans = (
            OCRSpan("ID: 994210", 0.96, (30.0, 24.0, 160.0, 48.0), "printed-header"),
            OCRSpan("2026-12-12 09:14", 0.94, (30.0, 54.0, 210.0, 78.0), "printed-header"),
            OCRSpan("58 yrs Female", 0.91, (30.0, 84.0, 190.0, 108.0), "printed-header"),
            OCRSpan("HR: 112 bpm", 0.95, (360.0, 24.0, 500.0, 48.0), "printed-header"),
            OCRSpan("PR: 156 ms", 0.93, (360.0, 54.0, 490.0, 78.0), "printed-header"),
            OCRSpan("QRS: 94 ms", 0.92, (360.0, 84.0, 490.0, 108.0), "printed-header"),
            OCRSpan("QT/QTc: 340/462 ms", 0.90, (360.0, 114.0, 560.0, 138.0), "printed-header"),
            OCRSpan("Sinus tachycardia", 0.89, (740.0, 24.0, 960.0, 48.0), "printed-header"),
            OCRSpan("Abnormal ECG", 0.88, (740.0, 54.0, 930.0, 78.0), "printed-header"),
            OCRSpan("25mm/s  10mm/mV  0.05-150Hz", 0.95, (40.0, 960.0, 410.0, 988.0), "printed-footer"),
        )
        report = parse_printed_ecg_report(spans, image_height=1024)

        self.assertEqual(report.printed_hr.value, "112 bpm")
        self.assertEqual(report.printed_hr.source_text, "HR: 112 bpm")
        self.assertAlmostEqual(report.printed_hr.confidence or 0.0, 0.95)
        self.assertEqual(report.printed_pr.value, "156 ms")
        self.assertEqual(report.printed_qrs.value, "94 ms")
        self.assertEqual(report.printed_qt_qtc.value, "340 / 462 ms")
        self.assertEqual(report.printed_paper_speed.value, "25 mm/s")
        self.assertEqual(report.printed_gain.value, "10 mm/mV")
        self.assertEqual(report.printed_interpretation.status, "extracted_unconfirmed")
        self.assertIn("Sinus tachycardia", report.printed_interpretation.value)
        self.assertIn("Abnormal ECG", report.printed_interpretation.value)

        meta_map = {field.label: field for field in report.patient_metadata}
        self.assertEqual(meta_map["Patient / record ID"].value, "994210")
        self.assertEqual(meta_map["Recorded date / time"].value, "2026-12-12 09:14")
        self.assertEqual(meta_map["Age / sex metadata"].value, "58 yrs Female")
        self.assertEqual(meta_map["Filter / acquisition settings"].value, "0.05-150Hz")

        strict_json = serialize_research_report(printed_report_as_dict(report))
        self.assertIn("Sinus tachycardia", strict_json.decode("utf-8"))

    def test_parse_concatenated_ocr_tokens_from_unspaced_banners(self) -> None:
        spans = (
            OCRSpan("ID:123456HR:72bpmPR:158msQRS:92msQT/QTc:340/462ms", 0.93, (20.0, 20.0, 620.0, 50.0), "printed-header"),
            OCRSpan("25mm/s10mm/mV", 0.98, (20.0, 960.0, 220.0, 990.0), "printed-footer"),
        )
        report = parse_printed_ecg_report(spans, image_height=1024)
        meta_map = {field.label: field for field in report.patient_metadata}
        self.assertEqual(meta_map["Patient / record ID"].value, "123456")
        self.assertEqual(report.printed_hr.value, "72 bpm")
        self.assertEqual(report.printed_pr.value, "158 ms")
        self.assertEqual(report.printed_qrs.value, "92 ms")
        self.assertEqual(report.printed_qt_qtc.value, "340 / 462 ms")
        self.assertEqual(report.printed_paper_speed.value, "25 mm/s")
        self.assertEqual(report.printed_gain.value, "10 mm/mV")

    def test_fullwidth_colon_split_qt_axis_and_duplicate_line_collapse(self) -> None:
        spans = (
            OCRSpan("Sinus tachycardia with Left Axis Deviation", 0.96, (480.0, 22.0, 920.0, 46.0), "page"),
            OCRSpan("Sinus tachycardiawith Left AxisDeviation", 0.96, (480.0, 22.0, 920.0, 46.0), "printed-header"),
            OCRSpan("HR ：118bpm", 0.94, (480.0, 56.0, 620.0, 80.0), "printed-header"),
            OCRSpan("QT", 0.99, (480.0, 88.0, 515.0, 110.0), "printed-header"),
            OCRSpan("：424ms", 0.95, (520.0, 88.0, 600.0, 110.0), "page"),
            OCRSpan("QTc ：487 ms", 0.87, (480.0, 120.0, 620.0, 144.0), "page"),
            OCRSpan("Axis: -45°", 0.97, (960.0, 88.0, 1080.0, 112.0), "printed-header"),
        )
        report = parse_printed_ecg_report(spans, image_height=1024)
        self.assertEqual(report.printed_hr.value, "118 bpm")
        self.assertEqual(report.printed_qt_qtc.value, "424 / 487 ms")
        self.assertEqual(report.printed_axes.value, "-45°")
        interp_lines = report.printed_interpretation.value.splitlines()
        self.assertEqual(interp_lines, ["Sinus tachycardia with Left Axis Deviation"])

    def test_low_confidence_or_missing_ocr_stays_unavailable(self) -> None:
        spans = (
            OCRSpan("HR: 88 bpm", 0.31, (360.0, 24.0, 500.0, 48.0), "printed-header"),
            OCRSpan("Possible artifact", 0.29, (740.0, 24.0, 960.0, 48.0), "printed-header"),
        )
        report = parse_printed_ecg_report(spans, image_height=1024)

        self.assertEqual(report.printed_hr.value, "Unavailable")
        self.assertEqual(report.printed_hr.status, "unavailable")
        self.assertEqual(report.printed_hr.source_text, "HR: 88 bpm")
        self.assertAlmostEqual(report.printed_hr.confidence or 0.0, 0.31)
        self.assertEqual(report.printed_pr.value, "Unavailable")
        self.assertEqual(report.printed_qrs.value, "Unavailable")
        self.assertEqual(report.printed_qt_qtc.value, "Unavailable")
        self.assertEqual(report.printed_interpretation.value, "Unavailable")
        self.assertEqual(report.printed_interpretation.status, "unavailable")

    def test_single_token_waveform_hallucinations_are_not_treated_as_interpretation(self) -> None:
        spans = (
            OCRSpan("MOYYY", 0.60, (1033.9, 132.9, 1200.0, 182.6), "metadata-header"),
            OCRSpan("LLL", 0.90, (813.6, 120.0, 1097.5, 160.0), "metadata-header"),
            OCRSpan("ZXQWV", 0.62, (900.0, 40.0, 1060.0, 72.0), "printed-header"),
        )
        report = parse_printed_ecg_report(spans, image_height=1024)
        self.assertEqual(report.printed_interpretation.status, "unavailable")
        self.assertEqual(report.printed_interpretation.value, "Unavailable")

        # High-confidence standalone word and multi-word interpretations remain accepted.
        valid_single = parse_printed_ecg_report(
            (OCRSpan("Borderline", 0.92, (900.0, 40.0, 1060.0, 72.0), "printed-header"),),
            image_height=1024,
        )
        self.assertEqual(valid_single.printed_interpretation.status, "extracted_unconfirmed")
        self.assertEqual(valid_single.printed_interpretation.value, "Borderline")

        valid_multi = parse_printed_ecg_report(
            (OCRSpan("Sinus tachycardia", 0.60, (900.0, 40.0, 1180.0, 72.0), "printed-header"),),
            image_height=1024,
        )
        self.assertEqual(valid_multi.printed_interpretation.status, "extracted_unconfirmed")
        self.assertEqual(valid_multi.printed_interpretation.value, "Sinus tachycardia")

    def test_targeted_banner_ocr_reads_printed_ecg_image(self) -> None:
        img = Image.new("RGB", (1536, 1024), (255, 250, 250))
        draw = ImageDraw.Draw(img)
        font = _load_font(24)
        draw.text((40, 25), "ID: TEST42   2026-12-10", font=font, fill=(10, 10, 10))
        draw.text((460, 25), "HR: 112 bpm   PR: 158 ms", font=font, fill=(10, 10, 10))
        draw.text((460, 70), "QRS: 92 ms   QT/QTc: 344/470 ms", font=font, fill=(10, 10, 10))
        draw.text((980, 25), "Sinus tachycardia", font=font, fill=(10, 10, 10))
        draw.text((40, 965), "25 mm/s   10 mm/mV", font=font, fill=(10, 10, 10))

        report = extract_printed_ecg_report(img, run_targeted_ocr=True)

        self.assertEqual(report.printed_hr.value, "112 bpm")
        self.assertEqual(report.printed_pr.value, "158 ms")
        self.assertEqual(report.printed_qrs.value, "92 ms")
        self.assertEqual(report.printed_qt_qtc.value, "344 / 470 ms")
        self.assertEqual(report.printed_paper_speed.value, "25 mm/s")
        self.assertEqual(report.printed_gain.value, "10 mm/mV")
        self.assertEqual(report.printed_interpretation.status, "extracted_unconfirmed")
        self.assertIn("sinustachycardia", report.printed_interpretation.value.lower().replace(" ", ""))

    def test_fixed_roi_package_is_restricted_to_matching_sha256_and_renders_clinical_view(self) -> None:
        pkg_json = Path(__file__).resolve().parents[1] / "ecg_output" / "ecg_features.json"
        if not pkg_json.is_file():
            self.skipTest("ecg_output/ecg_features.json is not present.")
        metadata = json.loads(pkg_json.read_text(encoding="utf-8"))
        sample_sha = metadata["input_sha256"]

        self.assertTrue(matching_package_output(sample_sha))
        self.assertFalse(matching_package_output("0" * 64))

        def non_matching_script():
            import streamlit as st
            from ui.package_image_results import render_package_image_results

            rendered = render_package_image_results("0" * 64, None)
            st.write(f"RENDERED:{rendered}")

        app_non = AppTest.from_function(non_matching_script, default_timeout=60).run()
        self.assertFalse(app_non.exception, [item.message for item in app_non.exception])
        self.assertTrue(any("RENDERED:False" in md.value for md in app_non.markdown))

        printed_fixture = extract_printed_ecg_report(
            None,
            ocr_spans=(
                OCRSpan("HR: 112 bpm", 0.94, (400.0, 24.0, 520.0, 48.0), "printed-header"),
                OCRSpan("PR: 148 ms", 0.91, (400.0, 54.0, 520.0, 78.0), "printed-header"),
                OCRSpan("QRS: 92 ms", 0.92, (400.0, 84.0, 520.0, 108.0), "printed-header"),
                OCRSpan("QT/QTc: 344/470 ms", 0.90, (400.0, 114.0, 590.0, 138.0), "printed-header"),
                OCRSpan("Sinus tachycardia", 0.89, (860.0, 24.0, 1080.0, 48.0), "printed-header"),
                OCRSpan("25 mm/s  10 mm/mV", 0.95, (40.0, 960.0, 260.0, 990.0), "printed-footer"),
            ),
            run_targeted_ocr=False,
        )

        def matching_script(digest_val: str, printed_obj):
            from PIL import Image
            import streamlit as st
            from ui.package_image_results import render_package_image_results

            sample_preview = Image.new("RGB", (600, 400), "white")
            rendered = render_package_image_results(
                digest_val,
                sample_preview,
                printed_report=printed_obj,
                source_name="sample_printout.png",
                key_prefix="testpkg",
                analysis_time="2026-12-13T10:00:00+00:00",
            )
            st.write(f"RENDERED:{rendered}")

        app_match = AppTest.from_function(
            matching_script, args=(sample_sha, printed_fixture), default_timeout=60
        ).run()
        self.assertFalse(app_match.exception, [item.message for item in app_match.exception])
        md_text = "\n".join(item.value for item in app_match.markdown)
        self.assertIn("RENDERED:True", md_text)
        metric_labels = [metric.label for metric in app_match.metric]
        self.assertNotIn("Heart Rate", metric_labels)
        self.assertNotIn("ECG Reliability Score", metric_labels)
        self.assertIn("Printed heart rate", metric_labels)
        self.assertIn("Clinical Review Summary", [item.value for item in app_match.header])
        self.assertNotIn("Model results", [item.value for item in app_match.subheader])
        expander_labels = [item.label for item in app_match.expander]
        self.assertIn("12-lead extracted waveforms", expander_labels)
        self.assertNotIn("Technical Extraction Audit", expander_labels)

        warning_text = "\n".join(item.value for item in app_match.warning)
        self.assertEqual(warning_text, "")
        # Phase 10C removed the redundant blue st.info OCR box; printed interpretation
        # is rendered inside the Disease / abnormality status card via _render_clinical_findings.
        info_text = "\n".join(item.value for item in app_match.info)
        self.assertEqual(info_text, "")
        self.assertEqual(len(app_match.get("plotly_chart")), 1)


if __name__ == "__main__":
    unittest.main()
