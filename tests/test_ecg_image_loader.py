"""Tests for fail-closed ECG image/document handling."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas

from deployment.inference_pipeline import MODEL_LEADS
from streamlit.testing.v1 import AppTest
from ui.ecg_image_loader import (
    ECGImagePage,
    crop_ecg_image,
    detect_grid_lines,
    identify_leads_from_text,
    inspect_ecg_image_page,
    load_ecg_image_document,
    process_ecg_image_page,
    reconstruct_ecg_image,
    validate_reconstructed_signal,
)
from ui.ecg_image_processing import (
    LeadRegion,
    OCRSpan,
    PulseDetection,
    _assign_individual_lead_regions,
    _assign_layout_regions,
    _detect_waveform_row_baselines,
    _estimate_and_deskew,
    _explicit_lead_hits,
    _ocr_label_columns,
    correct_document_perspective,
    detect_calibration_pulses,
    detect_ecg_grid,
    digitize_lead_region,
    _parse_printed_measurements,
    _ocr_label_columns,
)


def _image_bytes(image_format: str) -> bytes:
    image = Image.new("RGB", (240, 160), "white")
    output = BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def _pdf_bytes() -> bytes:
    output = BytesIO()
    pdf = canvas.Canvas(output)
    pdf.drawString(40, 760, "Page 1: ECG report")
    pdf.showPage()
    pdf.drawString(40, 760, "Page 2: ECG report")
    pdf.showPage()
    pdf.save()
    return output.getvalue()


def _ecg_wave(x_arr: np.ndarray, amp_px: float) -> np.ndarray:
    phase = (x_arr % 100.0) / 100.0
    y = np.zeros_like(phase, dtype=float)
    y += 0.15 * amp_px * np.exp(-((phase - 0.18) / 0.03) ** 2)
    y -= 0.12 * amp_px * np.exp(-((phase - 0.30) / 0.012) ** 2)
    y += 1.00 * amp_px * np.exp(-((phase - 0.33) / 0.014) ** 2)
    y -= 0.25 * amp_px * np.exp(-((phase - 0.36) / 0.014) ** 2)
    y += 0.28 * amp_px * np.exp(-((phase - 0.56) / 0.05) ** 2)
    return y


def _load_font(size: int = 22) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_grid(draw: ImageDraw.ImageDraw, width: int, height: int, px_per_mm: int = 4) -> None:
    for x in range(0, width, px_per_mm):
        color = (225, 160, 165) if (x % (5 * px_per_mm) == 0) else (245, 215, 218)
        draw.line([(x, 0), (x, height - 1)], fill=color, width=1)
    for y in range(0, height, px_per_mm):
        color = (225, 160, 165) if (y % (5 * px_per_mm) == 0) else (245, 215, 218)
        draw.line([(0, y), (width - 1, y)], fill=color, width=1)


def _synthetic_ecg_image(
    width: int,
    height: int = 1440,
    *,
    omit_leads: set[str] | None = None,
    gap_lead: str | None = None,
) -> Image.Image:
    px_per_mm = 4
    image = Image.new("RGB", (width, height), (255, 250, 250))
    draw = ImageDraw.Draw(image)
    _draw_grid(draw, width, height, px_per_mm)
    font = _load_font(22)
    omitted = omit_leads or set()

    left_leads = ["Lead I", "Lead II", "Lead III", "aVR", "aVL", "aVF"]
    right_leads = ["V1", "V2", "V3", "V4", "V5", "V6"]
    split_x = int(width * 0.5)
    right_edge = int(width * 0.94) - 8

    for row in range(6):
        by = 220 + row * 190
        px = 150
        draw.line(
            [(px, by), (px, by - 40), (px + 20, by - 40), (px + 20, by)],
            fill=(0, 0, 0),
            width=2,
        )
        left_canonical = ("I", "II", "III", "AVR", "AVL", "AVF")[row]
        if left_canonical not in omitted:
            draw.text((198, by - 36), left_leads[row], font=font, fill=(0, 0, 0))
        if right_leads[row] not in omitted:
            draw.text((split_x + 28, by - 36), right_leads[row], font=font, fill=(0, 0, 0))
        left_start = 290
        left_end = split_x - 8
        if left_end > left_start:
            xs_l = np.arange(left_start, left_end + 1)
            ys_l = by - np.round(_ecg_wave(xs_l - left_start, 40.0)).astype(int)
            draw.line(list(zip(xs_l.tolist(), ys_l.tolist())), fill=(0, 0, 0), width=2)
        right_start = split_x + 90
        if right_edge > right_start:
            xs_r = np.arange(right_start, right_edge + 1)
            ys_r = by - np.round(_ecg_wave(xs_r - right_start, 40.0)).astype(int)
            if gap_lead == right_leads[row]:
                mid = len(xs_r) // 2
                draw.line(list(zip(xs_r[:mid - 30].tolist(), ys_r[:mid - 30].tolist())), fill=(0, 0, 0), width=2)
                draw.line(list(zip(xs_r[mid + 30:].tolist(), ys_r[mid + 30:].tolist())), fill=(0, 0, 0), width=2)
            else:
                draw.line(list(zip(xs_r.tolist(), ys_r.tolist())), fill=(0, 0, 0), width=2)

    draw.text((150, height - 65), "25 mm/s   10 mm/mV", font=font, fill=(0, 0, 0))
    return image


def _synthetic_uncalibrated_paired_ecg_image() -> Image.Image:
    width, height = 1536, 1024
    image = Image.new("RGB", (width, height), (255, 249, 249))
    draw = ImageDraw.Draw(image)
    for x in range(0, width, 8):
        draw.line((x, 0, x, height), fill=(244, 216, 218), width=1)
    for y in range(0, height, 11):
        draw.line((0, y, width, y), fill=(244, 216, 218), width=1)

    font = _load_font(24)
    left_leads = ("I", "II", "III", "V1", "V2", "V3")
    right_leads = ("AVR", "AVL", "AVF", "V4", "V5", "V6")
    for row, (left_lead, right_lead) in enumerate(zip(left_leads, right_leads)):
        baseline = 145 + row * 157
        draw.text((20, baseline - 34), left_lead, font=font, fill=(0, 0, 0))
        draw.text(
            (int(width * 0.505), baseline - 34),
            right_lead,
            font=font,
            fill=(0, 0, 0),
        )
        for start, end in (
            (55, int(width * 0.49)),
            (int(width * 0.56), int(width * 0.99)),
        ):
            xs = np.arange(start, end)
            ys = baseline - np.round(_ecg_wave(xs - start, 30.0)).astype(int)
            draw.line(
                list(zip(xs.tolist(), ys.tolist())),
                fill=(0, 0, 0),
                width=2,
            )
    return image


def _synthetic_3x4_rhythm_image(width: int = 1600, height: int = 1080) -> Image.Image:
    px_per_mm = 4
    image = Image.new("RGB", (width, height), (255, 250, 250))
    draw = ImageDraw.Draw(image)
    _draw_grid(draw, width, height, px_per_mm)
    font = _load_font(20)
    cols = (
        ("Lead I", "Lead II", "Lead III"),
        ("aVR", "aVL", "aVF"),
        ("V1", "V2", "V3"),
        ("V4", "V5", "V6"),
    )
    col_step = width / 4.0
    for row in range(3):
        by = 200 + row * 210
        px = 110
        draw.line([(px, by), (px, by - 40), (px + 20, by - 40), (px + 20, by)], fill=(0, 0, 0), width=2)
        for c_idx, col_leads in enumerate(cols):
            lx = int(c_idx * col_step) + (38 if c_idx else 156)
            draw.text((lx, by - 36), col_leads[row], font=font, fill=(0, 0, 0))
            sx = lx + 82
            ex = int((c_idx + 1) * col_step) - 10 if c_idx < 3 else int(width * 0.94) - 10
            if ex > sx:
                xs = np.arange(sx, ex + 1)
                ys = by - np.round(_ecg_wave(xs - sx, 36.0)).astype(int)
                draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(0, 0, 0), width=2)
    # Rhythm strip (row 3)
    by = 850
    draw.line([(110, by), (110, by - 40), (130, by - 40), (130, by)], fill=(0, 0, 0), width=2)
    draw.text((156, by - 36), "Lead II", font=font, fill=(0, 0, 0))
    xs = np.arange(240, int(width * 0.94) - 10)
    ys = by - np.round(_ecg_wave(xs - 240, 36.0)).astype(int)
    draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(0, 0, 0), width=2)
    draw.text((110, height - 60), "25 mm/s   10 mm/mV", font=font, fill=(0, 0, 0))
    return image


class ECGImageDocumentTests(unittest.TestCase):
    def test_confident_page_labels_skip_redundant_label_column_ocr(self) -> None:
        known_spans = []
        leads_by_column = (
            ("I", "II", "III"),
            ("aVR", "aVL", "aVF"),
            ("V1", "V2", "V3"),
            ("V4", "V5", "V6"),
        )
        x_centers = (100, 300, 550, 800)
        y_centers = (200, 400, 600)
        for x_center, leads in zip(x_centers, leads_by_column):
            for y_center, lead in zip(y_centers, leads):
                known_spans.append(
                    OCRSpan(
                        lead,
                        0.9,
                        (
                            float(x_center - 20),
                            float(y_center - 10),
                            float(x_center + 20),
                            float(y_center + 10),
                        ),
                    )
                )

        with patch("ui.ecg_image_processing._ocr_engine") as ocr_engine:
            spans = _ocr_label_columns(
                np.full((1000, 1000, 3), 255, dtype=np.uint8),
                known_spans=known_spans,
            )

        self.assertEqual(spans, [])
        ocr_engine.assert_not_called()

    def test_sideways_page_labels_skip_misaligned_label_column_ocr(self) -> None:
        known_spans = [
            OCRSpan("Lead I", 0.95, (100.0, 100.0, 120.0, 160.0)),
            OCRSpan("Lead II", 0.95, (300.0, 100.0, 320.0, 160.0)),
            OCRSpan("Lead III", 0.95, (500.0, 100.0, 520.0, 160.0)),
        ]

        with patch("ui.ecg_image_processing._ocr_engine") as ocr_engine:
            spans = _ocr_label_columns(
                np.full((1000, 1000, 3), 255, dtype=np.uint8),
                known_spans=known_spans,
            )

        self.assertEqual(spans, [])
        ocr_engine.assert_not_called()

    def test_printed_measurements_keep_unverified_ocr_provenance(self) -> None:
        spans = [
            OCRSpan("QTc: 430 ms", 0.95, (0, 0, 100, 20)),
            OCRSpan("QT: 400 ms", 0.91, (0, 25, 100, 45)),
            OCRSpan("HR 72 BPM", 0.88, (0, 50, 100, 70)),
            OCRSpan("PR 160 ms", 0.40, (0, 75, 100, 95)),
            OCRSpan("HR 999 BPM", 0.99, (0, 100, 100, 120)),
        ]

        values = _parse_printed_measurements(spans)

        self.assertEqual(set(values), {"QTc_ms", "QT_ms", "HR_bpm"})
        self.assertEqual(values["QTc_ms"]["value"], 430.0)
        self.assertEqual(values["QT_ms"]["value"], 400.0)
        self.assertEqual(values["HR_bpm"]["value"], 72.0)
        for item in values.values():
            self.assertEqual(item["source"], "printed_OCR_unverified")
            self.assertEqual(item["status"], "unverified_text_extraction")
            self.assertTrue(item["requires_review"])

    def test_printed_measurements_handle_split_spans_and_fullwidth_punctuation(self) -> None:
        # Exact OCR span geometry and punctuation observed on ecg_details.png:
        # note the right-hand spans for QT and Axis have slightly smaller y-midpoints.
        spans = [
            OCRSpan("HR:118bpm", 0.954, (20.0, 57.0, 188.0, 89.0)),
            OCRSpan("QT", 0.995, (292.0, 61.0, 333.0, 88.0)),
            OCRSpan("：424ms", 0.956, (351.0, 57.0, 445.0, 88.0)),
            OCRSpan("PR:164ms", 0.970, (20.0, 83.0, 177.0, 118.0)),
            OCRSpan("QTc", 0.920, (289.0, 83.0, 345.0, 118.0)),
            OCRSpan("：487 ms", 0.872, (346.0, 86.0, 445.0, 117.0)),
            OCRSpan("QRS:132ms", 0.972, (21.0, 113.0, 175.0, 145.0)),
            OCRSpan("Axis:", 0.958, (289.0, 117.0, 343.0, 143.0)),
            OCRSpan("-45°", 0.981, (362.0, 115.0, 416.0, 144.0)),
            # Low-confidence split pair and Unicode minus out-of-range value must stay rejected.
            OCRSpan("QT", 0.95, (20.0, 200.0, 60.0, 225.0)),
            OCRSpan("：410ms", 0.50, (70.0, 200.0, 150.0, 225.0)),
            OCRSpan("Axis：", 0.95, (20.0, 240.0, 80.0, 265.0)),
            OCRSpan("−220°", 0.95, (90.0, 240.0, 150.0, 265.0)),
        ]

        values = _parse_printed_measurements(spans)

        self.assertEqual(
            set(values),
            {"HR_bpm", "PR_ms", "QRS_ms", "QT_ms", "QTc_ms", "Axis_deg"},
        )
        self.assertEqual(values["HR_bpm"]["value"], 118.0)
        self.assertEqual(values["PR_ms"]["value"], 164.0)
        self.assertEqual(values["QRS_ms"]["value"], 132.0)
        self.assertEqual(values["QT_ms"]["value"], 424.0)
        self.assertAlmostEqual(values["QT_ms"]["ocr_confidence"], 0.956, places=4)
        self.assertEqual(values["QTc_ms"]["value"], 487.0)
        self.assertAlmostEqual(values["QTc_ms"]["ocr_confidence"], 0.872, places=4)
        self.assertEqual(values["Axis_deg"]["value"], -45.0)
        self.assertAlmostEqual(values["Axis_deg"]["ocr_confidence"], 0.958, places=4)
        for item in values.values():
            self.assertEqual(item["source"], "printed_OCR_unverified")
            self.assertEqual(item["status"], "unverified_text_extraction")
            self.assertTrue(item["requires_review"])

        # Confirm Unicode minus and full-width equals work within valid range.
        unicode_axis = _parse_printed_measurements(
            [
                OCRSpan("Axis＝", 0.91, (10.0, 10.0, 70.0, 35.0)),
                OCRSpan("−30°", 0.89, (80.0, 9.0, 130.0, 34.0)),
            ]
        )
        self.assertEqual(unicode_axis["Axis_deg"]["value"], -30.0)
        self.assertAlmostEqual(unicode_axis["Axis_deg"]["ocr_confidence"], 0.89, places=4)
        self.assertEqual(unicode_axis["Axis_deg"]["source"], "printed_OCR_unverified")
        self.assertTrue(unicode_axis["Axis_deg"]["requires_review"])

    def test_png_upload_creates_preview_page(self) -> None:
        document = load_ecg_image_document(_image_bytes("PNG"), "scan.png")

        self.assertEqual(len(document.pages), 1)
        self.assertEqual(document.pages[0].page_number, 1)
        self.assertEqual(document.pages[0].image.mode, "RGB")

    def test_jpg_upload_creates_preview_page(self) -> None:
        document = load_ecg_image_document(_image_bytes("JPEG"), "scan.jpg")

        self.assertEqual(len(document.pages), 1)
        self.assertEqual(document.pages[0].image.size, (240, 160))

    def test_jpeg_upload_creates_preview_page(self) -> None:
        document = load_ecg_image_document(_image_bytes("JPEG"), "scan.jpeg")

        self.assertEqual(len(document.pages), 1)
        self.assertEqual(document.pages[0].image.mode, "RGB")

    def test_pdf_upload_renders_all_pages_and_extracts_text(self) -> None:
        document = load_ecg_image_document(_pdf_bytes(), "report.pdf")

        self.assertEqual(len(document.pages), 2)
        self.assertIn("Page 1", document.pages[0].embedded_text)
        self.assertIn("Page 2", document.pages[1].embedded_text)
        self.assertGreater(document.pages[1].image.width, 0)

    def test_invalid_images_and_unsupported_extensions_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "decode"):
            load_ecg_image_document(b"not an image", "bad.png")
        with self.assertRaisesRegex(ValueError, "matching image"):
            load_ecg_image_document(_image_bytes("PNG"), "mismatch.jpg")
        with self.assertRaisesRegex(ValueError, "Could not read uploaded PDF"):
            load_ecg_image_document(b"not a PDF", "bad.pdf")
        with self.assertRaisesRegex(ValueError, "Supported image documents"):
            load_ecg_image_document(b"content", "trace.tiff")

    def test_lead_identification_requires_explicit_lead_labels(self) -> None:
        text = " ".join(f"Lead {name}" for name in MODEL_LEADS)

        self.assertEqual(identify_leads_from_text(text), MODEL_LEADS)
        self.assertEqual(identify_leads_from_text("I have a report"), ())

    def test_calibration_text_is_distinct_from_physical_calibration(self) -> None:
        image = Image.new("RGB", (240, 160), "white")
        page = ECGImagePage(
            image=image,
            page_number=1,
            embedded_text="Paper speed 25 mm/s; gain 10 mm/mV",
        )

        inspection = inspect_ecg_image_page(page)

        self.assertTrue(inspection.calibration_text_recognized)
        self.assertFalse(inspection.calibration_confirmed)
        self.assertEqual(inspection.paper_speed_mm_s, 25.0)
        self.assertEqual(inspection.gain_mm_per_mv, 10.0)

        unmarked = inspect_ecg_image_page(
            ECGImagePage(image=image, page_number=1, embedded_text="")
        )
        self.assertFalse(unmarked.calibration_confirmed)
        self.assertFalse(unmarked.calibration_text_recognized)
        self.assertIsNone(unmarked.paper_speed_mm_s)
        self.assertIsNone(unmarked.gain_mm_per_mv)

    def test_repeated_colored_grid_bands_are_detected(self) -> None:
        image = Image.new("RGB", (220, 180), "white")
        draw = ImageDraw.Draw(image)
        for position in range(10, 180, 20):
            draw.line((0, position, 219, position), fill=(230, 160, 170), width=1)
        for position in range(10, 220, 20):
            draw.line((position, 0, position, 179), fill=(230, 160, 170), width=1)

        detected, spacing = detect_grid_lines(image)

        self.assertTrue(detected)
        self.assertIn(20, spacing)

    def test_incomplete_digitization_is_rejected_with_specific_reason(self) -> None:
        page = ECGImagePage(
            image=Image.new("RGB", (240, 160), "white"),
            page_number=1,
            embedded_text="Lead II; 25 mm/s; 10 mm/mV",
        )

        result = reconstruct_ecg_image(page)

        self.assertIsNone(result.signal)
        self.assertIsNone(result.confidence)
        self.assertIn("digitization method", result.reason)
        self.assertTrue(any("twelve standard leads" in warning for warning in result.warnings))

    def test_validated_signal_contract_requires_confirmed_properties(self) -> None:
        placeholder_contract_fixture = np.zeros((5000, 12), dtype=np.float64)
        ordered, leads = validate_reconstructed_signal(
            placeholder_contract_fixture,
            500,
            tuple(reversed(MODEL_LEADS)),
            ("mV",) * 12,
            calibration_confirmed=True,
            confidence=0.99,
        )

        self.assertEqual(ordered.shape, (5000, 12))
        self.assertEqual(leads, MODEL_LEADS)
        with self.assertRaisesRegex(ValueError, "calibration"):
            validate_reconstructed_signal(
                placeholder_contract_fixture,
                500,
                MODEL_LEADS,
                ("mV",) * 12,
                calibration_confirmed=False,
                confidence=0.99,
            )
        with self.assertRaisesRegex(ValueError, "confidence"):
            validate_reconstructed_signal(
                placeholder_contract_fixture,
                500,
                MODEL_LEADS,
                ("mV",) * 12,
                calibration_confirmed=True,
                confidence=0.8,
            )

    def test_non_standard_calibration_is_not_confirmed_for_inference(self) -> None:
        page = ECGImagePage(
            image=Image.new("RGB", (240, 160), "white"),
            page_number=1,
            embedded_text="Paper speed 50 mm/s; gain 5 mm/mV",
        )

        inspection = inspect_ecg_image_page(page)

        self.assertEqual(inspection.paper_speed_mm_s, 50.0)
        self.assertEqual(inspection.gain_mm_per_mv, 5.0)
        self.assertTrue(inspection.calibration_text_recognized)
        self.assertFalse(inspection.calibration_confirmed)

    def test_grid_detection_confirms_minor_and_major_spacing_under_uneven_light(self) -> None:
        width, height, px_per_mm = 1200, 900, 5
        image = Image.new("RGB", (width, height), (248, 240, 232))
        draw = ImageDraw.Draw(image)
        _draw_grid(draw, width, height, px_per_mm=px_per_mm)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        illumination = 0.94 - 0.38 * xx / width - 0.16 * yy / height
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR).astype(np.float32)
        shadowed = np.clip(bgr * illumination[..., None], 0, 255).astype(np.uint8)

        grid = detect_ecg_grid(shadowed)

        self.assertTrue(grid.detected, grid.failure_reason)
        self.assertAlmostEqual(grid.pixels_per_mm or 0.0, px_per_mm, delta=0.7)
        self.assertIsNotNone(grid.large_horizontal_px)
        self.assertIsNotNone(grid.large_vertical_px)
        self.assertAlmostEqual(grid.large_horizontal_px or 0.0, 5 * px_per_mm, delta=1.5)
        self.assertAlmostEqual(grid.large_vertical_px or 0.0, 5 * px_per_mm, delta=1.5)

    def test_left_edge_ocr_scans_entire_label_margin_without_weakening_confidence(self) -> None:
        width, height = 1400, 1200
        image = Image.new("RGB", (width, height), (255, 250, 250))
        draw = ImageDraw.Draw(image)
        font = _load_font(30)
        left = ("Lead I", "Lead II", "Lead III", "aVR", "aVL", "aVF")
        right = tuple(f"V{i}" for i in range(1, 7))
        for row, (limb, chest) in enumerate(zip(left, right)):
            y = 120 + row * 155
            draw.text((1, y), limb, font=font, fill=(0, 0, 0))
            draw.text((720, y), chest, font=font, fill=(0, 0, 0))

        spans = _ocr_label_columns(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        hits = _explicit_lead_hits(spans, width=width, height=height)
        confidence_by_lead = {lead: confidence for lead, confidence, _, _ in hits}

        self.assertTrue(set(MODEL_LEADS).issubset(confidence_by_lead), confidence_by_lead)
        self.assertTrue(all(confidence_by_lead[lead] >= 0.75 for lead in MODEL_LEADS))

    def test_six_row_paired_layout_requires_row_and_column_evidence(self) -> None:
        width, height = 1600, 1100
        left = ("I", "II", "III", "AVR", "AVL", "AVF")
        right = tuple(f"V{i}" for i in range(1, 7))
        pulses = [
            PulseDetection(x=90, y=150 + row * 140, width=20, height=40, confidence=0.95)
            for row in range(6)
        ]
        hits = []
        for row, (limb, chest) in enumerate(zip(left, right)):
            cy = pulses[row].baseline_y - 25
            hits.append((limb, 0.95, (120.0, cy - 12, 180.0, cy + 12), "label-column-limb"))
            hits.append((chest, 0.95, (880.0, cy - 12, 940.0, cy + 12), "label-column-chest"))

        layout, regions, explicit, inferred, _ = _assign_layout_regions(
            hits, pulses, width, height, 4.0, 25.0
        )
        self.assertEqual(layout, "6x2")
        self.assertEqual(len(regions), 12)
        self.assertEqual({region.lead for region in regions}, set(MODEL_LEADS))
        self.assertEqual(set(explicit), set(MODEL_LEADS))
        self.assertFalse(inferred)

        incomplete_layout, incomplete_regions, _, _, _ = _assign_layout_regions(
            hits[:-1], pulses, width, height, 4.0, 25.0
        )
        self.assertEqual(incomplete_layout, "6x2")
        self.assertEqual(len(incomplete_regions), 11)
        self.assertNotIn("V6", {region.lead for region in incomplete_regions})

    def test_unscaled_six_row_layout_returns_only_unscaled_image_regions(self) -> None:
        width, height = 1600, 1100
        baselines = [150 + row * 140 for row in range(6)]
        left = ("I", "II", "III", "V1", "V2", "V3")
        right = ("AVR", "AVL", "AVF", "V4", "V5", "V6")
        hits = []
        for row, (left_lead, right_lead) in enumerate(zip(left, right)):
            center_y = baselines[row] - 25
            hits.extend(
                (
                    (left_lead, 0.95, (120.0, center_y - 12, 180.0, center_y + 12), "label-column-limb"),
                    (right_lead, 0.95, (880.0, center_y - 12, 940.0, center_y + 12), "label-column-chest"),
                )
            )

        layout, regions, explicit, inferred, _ = _assign_layout_regions(
            hits,
            [],
            width,
            height,
            None,
            None,
            waveform_baselines=baselines,
        )

        self.assertEqual(layout, "6x2")
        self.assertEqual(len(regions), 12)
        self.assertTrue(all(region.duration_seconds == 0.0 for region in regions))
        self.assertTrue(all(region.x_end > region.x_start for region in regions))
        self.assertEqual(set(explicit), set(MODEL_LEADS))
        self.assertFalse(inferred)

        wrong_rows = list(hits)
        for row in range(6):
            wrong_left = hits[(5 - row) * 2]
            wrong_rows[row * 2] = (wrong_left[0], wrong_left[1], hits[row * 2][2], wrong_left[3])
        wrong_layout, wrong_regions, _, _, _ = _assign_layout_regions(
            wrong_rows,
            [],
            width,
            height,
            None,
            None,
            waveform_baselines=baselines,
        )
        self.assertEqual(wrong_layout, "unconfirmed")
        self.assertEqual(wrong_regions, [])

    def test_uncalibrated_pink_grid_recognizes_layout_without_enabling_inference(self) -> None:
        image = _synthetic_uncalibrated_paired_ecg_image()
        bgr = np.asarray(image)[:, :, ::-1].copy()
        grid = detect_ecg_grid(bgr)
        self.assertFalse(grid.detected)

        image_buffer = BytesIO()
        image.save(image_buffer, format="PNG")
        document = load_ecg_image_document(
            image_buffer.getvalue(),
            "uncalibrated_paired.png",
        )
        processing = process_ecg_image_page(
            document.pages[0],
            manual_rotation_degrees=0,
        )

        self.assertEqual(processing.inspection.detected_layout, "6x2")
        self.assertFalse(processing.inspection.grid_detected)
        self.assertFalse(processing.inspection.calibration_confirmed)
        self.assertEqual(processing.inspection.calibration_pulse_count, 0)
        self.assertIsNone(processing.reconstruction.signal)
        self.assertEqual(processing.reconstruction.lead_waveforms, {})
        self.assertEqual(processing.inspection.inferred_leads, ())
        self.assertEqual(set(processing.reconstruction.lead_digitizations), set(MODEL_LEADS))
        self.assertEqual(set(processing.inspection.lead_processing_status), set(MODEL_LEADS))
        for lead, trace in processing.reconstruction.lead_digitizations.items():
            self.assertIsNone(trace.signal_mv)
            if trace.region is None:
                self.assertEqual(trace.processing_status, "failed")
                self.assertIn("region was not detected", trace.warning)
            else:
                self.assertEqual(trace.region.lead, lead)
                self.assertIsNotNone(trace.trace_pixel_x)
                self.assertIsNotNone(trace.trace_pixel_y)
                self.assertEqual(trace.calibration_status, "unavailable")
                self.assertEqual(trace.processing_status, "pixel_domain")

    def test_individual_regions_survive_unconfirmed_layout_without_filling_missing_leads(self) -> None:
        width, height = 1600, 1100
        anchors = [(190 + row * 145, 90, 20) for row in range(6)]
        leads = ("I", "II", "III", "AVR", "AVL", "V1")
        hits = [
            (lead, 0.91, (130.0, baseline - 35.0, 180.0, baseline - 12.0), "label-column")
            for lead, (baseline, _, _) in zip(leads, anchors)
        ]

        regions = _assign_individual_lead_regions(
            hits, anchors, width, height, pixels_per_mm=4.0, speed=25.0
        )

        self.assertEqual({region.lead for region in regions}, set(leads))
        self.assertTrue(all(region.label_source == "OCR-individual" for region in regions))
        self.assertTrue(all(region.x_end > region.x_start for region in regions))
        self.assertNotIn("V2", {region.lead for region in regions})

    def test_short_five_second_ecg_image_rejects_inference_and_keeps_previews(self) -> None:
        short_image = _synthetic_ecg_image(width=1520)
        buffer = BytesIO()
        short_image.save(buffer, format="PNG")
        document = load_ecg_image_document(buffer.getvalue(), "short_5s.png")

        processing = process_ecg_image_page(document.pages[0])

        self.assertIsNone(processing.reconstruction.signal)
        self.assertTrue(processing.inspection.grid_detected)
        self.assertTrue(processing.inspection.calibration_confirmed)
        self.assertGreater(len(processing.reconstruction.lead_waveforms), 0)
        self.assertIn("not the required 10 seconds", processing.reconstruction.reason or "")

    def test_synthetic_12_lead_ecg_image_keeps_preview_but_blocks_model_input(self) -> None:
        ecg_image = _synthetic_ecg_image(width=2700)
        buffer = BytesIO()
        ecg_image.save(buffer, format="PNG")
        document = load_ecg_image_document(buffer.getvalue(), "full_10s.png")

        processing = process_ecg_image_page(document.pages[0])

        self.assertEqual(processing.inspection.explicit_leads, MODEL_LEADS)
        self.assertEqual(processing.inspection.inferred_leads, ())
        self.assertTrue(processing.inspection.grid_detected)
        self.assertTrue(processing.inspection.calibration_confirmed)
        self.assertIsNone(processing.reconstruction.signal)
        self.assertEqual(set(processing.reconstruction.lead_waveforms), set(MODEL_LEADS))
        self.assertEqual(tuple(processing.reconstruction.lead_waveforms), MODEL_LEADS)
        self.assertEqual(set(processing.reconstruction.lead_digitizations), set(MODEL_LEADS))
        self.assertEqual(tuple(processing.reconstruction.lead_digitizations), MODEL_LEADS)
        self.assertEqual(set(processing.reconstruction.lead_extraction_confidences), set(MODEL_LEADS))
        self.assertEqual(set(processing.inspection.lead_processing_status), set(MODEL_LEADS))
        for lead, trace in processing.reconstruction.lead_digitizations.items():
            self.assertEqual(trace.region.lead, lead)
            self.assertEqual(trace.calibration_status, "calibrated")
            self.assertEqual(
                trace.calibration_confidence,
                processing.inspection.calibration_confidence,
            )
            self.assertIn(trace.processing_status, {"success", "partial"})
            self.assertGreater(trace.extraction_confidence, 0.0)
            self.assertIsNotNone(trace.trace_pixel_x)
            self.assertIsNotNone(trace.trace_pixel_y)
        self.assertIn(
            "native 500 Hz acquisition",
            processing.reconstruction.reason or "",
        )

    def test_photographed_shadowed_sheet_corrects_boundary_and_detects_pulses(self) -> None:
        sheet = np.asarray(_synthetic_ecg_image(width=1520, height=1440), dtype=np.float32)
        # Apply a diagonal illumination shadow across the ECG sheet.
        yy, xx = np.mgrid[0:sheet.shape[0], 0:sheet.shape[1]]
        shadow = 1.0 - 0.35 * (xx / sheet.shape[1]) - 0.15 * (yy / sheet.shape[0])
        shadowed_sheet = np.clip(sheet * shadow[..., None], 0, 255).astype(np.uint8)
        # Place the sheet inside a darker desk background photo.
        photo = np.full((1740, 1820, 3), 55, dtype=np.uint8)
        photo[150:1590, 150:1670] = shadowed_sheet[:, :, ::-1]

        warped, corrected = correct_document_perspective(photo)

        self.assertTrue(corrected)
        grid = detect_ecg_grid(warped)
        self.assertTrue(grid.detected)
        pulses = detect_calibration_pulses(warped, grid.pixels_per_mm)
        self.assertGreaterEqual(len(pulses), 6)

    def test_3x4_rhythm_strip_layout_measures_independent_durations_and_disables_inference(self) -> None:
        image = _synthetic_3x4_rhythm_image()
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        document = load_ecg_image_document(buffer.getvalue(), "ecg_3x4.png")

        processing = process_ecg_image_page(document.pages[0])

        self.assertIsNone(processing.reconstruction.signal)
        self.assertIn("3x4", processing.inspection.detected_layout)
        self.assertIn("II", processing.inspection.rhythm_strips)
        self.assertTrue(processing.reconstruction.lead_durations)
        self.assertTrue(all(d < 4.0 for d in processing.reconstruction.lead_durations.values()))

    def test_missing_waveform_gap_is_preserved_as_nan_and_blocks_inference(self) -> None:
        image = _synthetic_ecg_image(width=2700, gap_lead="V1")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        document = load_ecg_image_document(buffer.getvalue(), "gap_v1.png")

        processing = process_ecg_image_page(document.pages[0])

        self.assertIsNone(processing.reconstruction.signal)
        self.assertIn("V1", processing.reconstruction.lead_waveforms)
        self.assertTrue(np.isnan(processing.reconstruction.lead_waveforms["V1"]).any())
        self.assertTrue(processing.reconstruction.lead_missing_segments.get("V1"))
        self.assertIn("untraced waveform gaps", processing.reconstruction.reason or "")

    def test_missing_paired_layout_labels_do_not_get_assigned_waveform_regions(self) -> None:
        image = _synthetic_ecg_image(width=1520, omit_leads={"V2", "AVF"})
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        document = load_ecg_image_document(buffer.getvalue(), "partial_labels.png")

        processing = process_ecg_image_page(document.pages[0])

        self.assertIsNone(processing.reconstruction.signal)
        self.assertNotIn("V2", processing.inspection.explicit_leads)
        self.assertNotIn("AVF", processing.inspection.explicit_leads)
        self.assertNotIn("V2", processing.inspection.inferred_leads)
        self.assertNotIn("AVF", processing.inspection.inferred_leads)
        self.assertNotIn("V2", processing.reconstruction.lead_waveforms)
        self.assertNotIn("AVF", processing.reconstruction.lead_waveforms)

    def test_reconstruction_quality_dashboard_renders_in_apptest(self) -> None:
        short_image = _synthetic_ecg_image(width=1520)
        processing = process_ecg_image_page(
            ECGImagePage(image=short_image, page_number=1, embedded_text="")
        )

        def script(proc_obj):
            import streamlit as st
            from ui.dashboard import _render_image_processing_results

            _render_image_processing_results(
                proc_obj,
                digest="0123456789abcdef",
                page_number=1,
                original_image=proc_obj.enhanced_image,
            )

        app = AppTest.from_function(script, args=(processing,), default_timeout=60)
        app.run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        subheaders = [item.value for item in app.subheader]
        self.assertIn("Reconstruction quality", subheaders)
        self.assertEqual(
            set(processing.diagnostic_images),
            {
                "corrected",
                "ocr_preprocessed",
                "grid_overlay",
                "calibration_pulses",
                "lead_regions",
                "waveform_overlay",
            },
        )

    def test_manual_rotation_and_crop_process_rotated_image_cleanly(self) -> None:
        base_img = _synthetic_ecg_image(width=2700)
        # Pad dark border + rotate 90 degrees CCW so 90 degrees CW recovers upright orientation.
        bordered = Image.new("RGB", (3100, 1800), (35, 35, 35))
        bordered.paste(base_img, (200, 180))
        sideways = bordered.rotate(90, expand=True)

        cropped = crop_ecg_image(
            sideways,
            left_pct=6,
            top_pct=5,
            right_pct=6,
            bottom_pct=5,
        )
        processing = process_ecg_image_page(
            ECGImagePage(image=cropped, page_number=1, embedded_text=""),
            manual_rotation_degrees=90,
        )

        self.assertTrue(processing.inspection.orientation_confirmed)
        self.assertEqual(processing.inspection.orientation_degrees, 90)
        self.assertTrue(processing.inspection.grid_detected)
        self.assertTrue(processing.inspection.calibration_confirmed)
        self.assertGreaterEqual(len(processing.inspection.explicit_leads), 10)

    def test_baseline_connected_pulses_detected_without_qrs_false_positives(self) -> None:
        px_per_mm = 4
        width, height = 1600, 1200
        image = Image.new("RGB", (width, height), (255, 250, 250))
        draw = ImageDraw.Draw(image)
        _draw_grid(draw, width, height, px_per_mm)
        for row in range(6):
            by = 180 + row * 165
            # Pulse wired straight into baseline and ECG waveform without any gap!
            pts = [
                (110, by),
                (140, by),
                (140, by - 40),
                (160, by - 40),
                (160, by),
                (210, by),
            ]
            xs = np.arange(210, 1450)
            ys = by - np.round(_ecg_wave(xs - 210, 40.0)).astype(int)
            pts.extend(zip(xs.tolist(), ys.tolist()))
            draw.line(pts, fill=(0, 0, 0), width=2)

        bgr = np.asarray(image)[:, :, ::-1].copy()
        pulses = detect_calibration_pulses(bgr, float(px_per_mm))

        self.assertGreaterEqual(len(pulses), 6)
        self.assertTrue(all(pulse.x < 200 for pulse in pulses))

    def test_shadow_gradient_without_grid_does_not_report_high_confidence(self) -> None:
        h, w = 800, 1000
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.clip(235.0 - 90.0 * (xx / w) - 30.0 * (yy / h), 60, 255).astype(np.uint8)
        bgr = np.dstack([bg, bg, bg])
        grid = detect_ecg_grid(bgr)

        self.assertFalse(grid.detected)
        self.assertLess(grid.confidence, 0.45)
        self.assertIsNotNone(grid.failure_reason)

    def test_high_resolution_grid_spacing_above_12px_is_detected(self) -> None:
        width, height = 1600, 1200
        image = Image.new("RGB", (width, height), (255, 250, 250))
        draw = ImageDraw.Draw(image)
        _draw_grid(draw, width, height, px_per_mm=15)
        bgr = np.asarray(image)[:, :, ::-1].copy()
        grid = detect_ecg_grid(bgr)

        self.assertTrue(grid.detected)
        self.assertIsNotNone(grid.pixels_per_mm)
        self.assertAlmostEqual(grid.pixels_per_mm, 15.0, delta=1.5)

    def test_weak_evidence_keeps_layout_unconfirmed_and_no_inferred_leads(self) -> None:
        width, height = 1400, 1000
        image = Image.new("RGB", (width, height), (255, 250, 250))
        draw = ImageDraw.Draw(image)
        _draw_grid(draw, width, height, px_per_mm=4)
        font = _load_font(22)
        draw.text((220, 280), "aVR", font=font, fill=(0, 0, 0))
        draw.text((220, 440), "aVL", font=font, fill=(0, 0, 0))
        processing = process_ecg_image_page(
            ECGImagePage(image=image, page_number=1, embedded_text="")
        )

        self.assertEqual(processing.inspection.detected_layout, "unconfirmed")
        self.assertEqual(processing.inspection.inferred_leads, ())
        self.assertIsNone(processing.reconstruction.signal)

    def test_uncalibrated_six_by_two_layout_exposes_regions_without_digitizing(self) -> None:
        width, height = 1600, 1200
        image = np.full((height, width, 3), 255, dtype=np.uint8)
        for row, baseline in enumerate(150 + row * 170 for row in range(6)):
            xs = np.arange(100, 1500)
            ys = baseline - np.round(_ecg_wave(xs - 100, 35.0)).astype(int)
            points = np.column_stack((xs, ys)).astype(np.int32)
            cv2.polylines(image, [points], False, (0, 0, 0), thickness=2)
        row_baselines = _detect_waveform_row_baselines(image, pixels_per_mm=None)
        self.assertEqual(len(row_baselines), 6)
        limb_leads = ("I", "II", "III", "AVR", "AVL", "AVF")
        chest_leads = ("V1", "V2", "V3", "V4", "V5", "V6")
        hits = []
        for row, baseline in enumerate(row_baselines):
            hits.append(
                (
                    limb_leads[row],
                    0.98,
                    (100.0, baseline - 34.0, 160.0, baseline - 8.0),
                    "page",
                )
            )
            hits.append(
                (
                    chest_leads[row],
                    0.99,
                    (880.0, baseline - 34.0, 930.0, baseline - 8.0),
                    "page",
                )
            )

        layout, regions, explicit, inferred, rhythm = _assign_layout_regions(
            hits,
            [],
            width,
            height,
            pixels_per_mm=None,
            speed=None,
            waveform_baselines=row_baselines,
        )

        self.assertEqual(layout, "6x2")
        self.assertEqual(len(regions), 12)
        self.assertEqual(set(explicit), set(MODEL_LEADS))
        self.assertEqual(inferred, {})
        self.assertEqual(rhythm, [])
        self.assertTrue(all(region.duration_seconds == 0.0 for region in regions))
        self.assertTrue(all(0 <= region.x_start < region.x_end <= width for region in regions))

    def test_crop_orientation_and_diagnostic_expander_in_apptest(self) -> None:
        short_image = _synthetic_ecg_image(width=1520)
        processing = process_ecg_image_page(
            ECGImagePage(image=short_image, page_number=1, embedded_text="")
        )

        def script(proc_obj):
            import streamlit as st
            from ui.dashboard import _render_image_processing_results

            _render_image_processing_results(
                proc_obj,
                digest="fedcba9876543210",
                page_number=1,
                original_image=proc_obj.enhanced_image,
            )

        app = AppTest.from_function(script, args=(processing,), default_timeout=60)
        app.run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        expanders = [exp for exp in app.expander if "Diagnostic view" in exp.label]
        self.assertEqual(len(expanders), 1)

    def test_app_upload_orientation_crop_confirm_and_diagnostics_apptest(self) -> None:
        short_image = _synthetic_ecg_image(width=1520)
        buf = BytesIO()
        short_image.save(buf, format="PNG")
        app_path = Path(__file__).resolve().parents[1] / "app.py"

        app = AppTest.from_file(str(app_path), default_timeout=180).run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertEqual(
            app.sidebar.radio(key="dashboard_navigation").value,
            "Dashboard",
        )
        self.assertIn("Upload ECG", [h.value for h in app.subheader])

        # Uploading opens orientation & crop preview on Dashboard before analysis runs.
        app.file_uploader[0].upload("short_5s.png", buf.getvalue(), "image/png").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertNotIn("ecg_image_processing", app.session_state)

        # Rotate manually to 90° and click Analyze ECG -> incomplete 5s image runs pipeline & reports clear error.
        rot_control = next(
            ctrl for ctrl in app.get("segmented_control") if "Image orientation" in ctrl.label
        )
        rot_control.set_value("90°").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])

        analyze_btn = app.button(key="run_ecg_analysis")
        analyze_btn.click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        proc_rot = app.session_state["ecg_image_processing"]
        self.assertEqual(proc_rot.inspection.orientation_degrees, 90)
        self.assertTrue(proc_rot.inspection.orientation_confirmed)
        self.assertIsNone(app.session_state["ecg_analysis"])
        self.assertTrue(any(app.error))

        # Reset to 0°, re-run Analyze ECG, and inspect Signal Quality & Clinical Summary for incomplete ECG.
        rot_control = next(
            ctrl for ctrl in app.get("segmented_control") if "Image orientation" in ctrl.label
        )
        rot_control.set_value("0°").run()
        app.button(key="run_ecg_analysis").click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        proc = app.session_state["ecg_image_processing"]
        self.assertEqual(proc.inspection.orientation_degrees, 0)
        self.assertTrue(proc.inspection.orientation_confirmed)

        app.sidebar.radio(key="dashboard_navigation").set_value("Signal Quality").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertIn("Limited \u00b7 incomplete reconstruction", [m.value for m in app.metric])

        app.sidebar.radio(key="dashboard_navigation").set_value("Clinical Summary").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(
            any(
                "image-derived per-lead waveform measurements" in item.value.lower()
                for item in app.caption
            )
        )

    def test_doctor_workflow_npz_analysis_all_pages_and_dev_mode_apptest(self) -> None:
        t = np.arange(5000, dtype=np.float32) / 500.0
        beat = np.exp(-((t % 0.8 - 0.20) / 0.025) ** 2) * 1.1
        signal = np.stack([beat * (0.6 + 0.05 * idx) for idx in range(12)], axis=1).astype(np.float32)
        npz_buf = BytesIO()
        np.savez(
            npz_buf,
            raw_signal=signal,
            fs=np.asarray(500),
            lead_names=np.asarray(MODEL_LEADS),
            units=np.asarray(["mV"] * 12),
        )

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=180).run()
        self.assertFalse(app.exception, [item.message for item in app.exception])

        # Default navigation exposes only clinician-facing workflows.
        nav_options = list(app.sidebar.radio(key="dashboard_navigation").options)
        self.assertEqual(
            nav_options,
            [
                "Dashboard",
                "Clinical Summary",
                "ECG Analysis",
                "Signal Quality",
                "Reports",
            ],
        )

        # Upload 10s NPZ on Dashboard and click Analyze ECG.
        app.file_uploader[0].upload("synthetic_10s.npz", npz_buf.getvalue(), "application/octet-stream").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        app.button(key="run_ecg_analysis").click().run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertFalse(app.error, [err.value for err in app.error])
        self.assertIsNotNone(app.session_state["ecg_analysis"])

        # ECG Analysis shows all 7 measurements including RR interval and Cardiac axis.
        app.sidebar.radio(key="dashboard_navigation").set_value("ECG Analysis").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        metric_labels = [m.label for m in app.metric]
        for expected in ("Heart rate", "RR interval", "PR interval", "QRS duration", "QT interval", "QTc · Bazett", "Cardiac axis"):
            self.assertIn(expected, metric_labels)

        # Signal Quality shows simple quality band label.
        app.sidebar.radio(key="dashboard_navigation").set_value("Signal Quality").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        quality_values = [m.value for m in app.metric]
        self.assertTrue(
            any(v in {"High", "Moderate", "Low"} for v in quality_values),
            quality_values,
        )

        # Clinical Summary runs cleanly.
        app.sidebar.radio(key="dashboard_navigation").set_value("Clinical Summary").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])

        # Reports renders all requested export formats.
        app.sidebar.radio(key="dashboard_navigation").set_value("Reports").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        download_keys = {btn.key for btn in app.get("download_button")}
        self.assertTrue(
            {
                "download_research_report_pdf",
                "download_research_report_csv",
                "download_research_report_png",
                "download_research_report",
            }.issubset(download_keys),
            download_keys,
        )

        nav_options = list(app.sidebar.radio(key="dashboard_navigation").options)
        self.assertNotIn("Research Tools", nav_options)
        self.assertNotIn("Model Evaluation", nav_options)
        self.assertEqual(len(app.toggle), 0)

    def test_faded_discolored_paper_grid_and_1mv_gain_ocr(self) -> None:
        width, height = 1600, 1200
        # Simulate aged yellowish thermal paper with very faint minor grid and 10mm/1mV gain text.
        image = Image.new("RGB", (width, height), (242, 232, 206))
        draw = ImageDraw.Draw(image)
        for x in range(0, width, 5):
            color = (205, 165, 145) if (x % 25 == 0) else (232, 218, 192)
            draw.line([(x, 0), (x, height - 1)], fill=color, width=1)
        for y in range(0, height, 5):
            color = (205, 165, 145) if (y % 25 == 0) else (232, 218, 192)
            draw.line([(0, y), (width - 1, y)], fill=color, width=1)
        font = _load_font(22)
        draw.text((120, height - 70), "25mm/s  10mm/1mV", font=font, fill=(25, 25, 25))
        processing = process_ecg_image_page(
            ECGImagePage(image=image, page_number=1, embedded_text=""),
            manual_rotation_degrees=0,
        )

        self.assertTrue(processing.inspection.grid_detected)
        self.assertIsNotNone(processing.inspection.pixels_per_mm)
        self.assertAlmostEqual(processing.inspection.pixels_per_mm, 5.0, delta=0.8)
        self.assertEqual(processing.inspection.paper_speed_mm_s, 25.0)
        self.assertEqual(processing.inspection.gain_mm_per_mv, 10.0)
        self.assertTrue(processing.inspection.calibration_text_recognized)
        self.assertFalse(processing.inspection.calibration_confirmed)

    def test_tilted_perspective_distortion_deskew_and_grid_recovery(self) -> None:
        sheet = cv2.cvtColor(
            np.asarray(_synthetic_ecg_image(width=1520, height=1440), dtype=np.uint8),
            cv2.COLOR_RGB2BGR,
        )
        h, w = sheet.shape[:2]
        canvas_h, canvas_w = 1760, 1860
        src = np.asarray([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        # Apply realistic trapezoidal perspective keystone + ~2.5 deg camera rotation.
        dst = np.asarray(
            [[210, 140], [1630, 195], [1710, 1590], [120, 1540]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        warped_photo = cv2.warpPerspective(
            sheet,
            matrix,
            (canvas_w, canvas_h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(48, 52, 58),
        )
        rectified, corrected = correct_document_perspective(warped_photo)
        self.assertTrue(corrected)
        deskewed, _ = _estimate_and_deskew(rectified)
        grid = detect_ecg_grid(deskewed)
        self.assertTrue(grid.detected, grid.failure_reason)
        self.assertIsNotNone(grid.pixels_per_mm)
        pulses = detect_calibration_pulses(deskewed, grid.pixels_per_mm)
        self.assertGreaterEqual(len(pulses), 4)

    def test_uneven_lighting_shadow_blur_and_folded_paper_waveform_continuity(self) -> None:
        rgb = np.asarray(_synthetic_ecg_image(width=1520, height=1440), dtype=np.float32)
        bgr = rgb[:, :, ::-1]
        yy, xx = np.mgrid[0 : bgr.shape[0], 0 : bgr.shape[1]]
        # Strong uneven shadow gradient (bright left -> 55% darker right) + vertical fold crease.
        illumination = 1.0 - 0.55 * (xx / bgr.shape[1]) - 0.12 * (yy / bgr.shape[0])
        fold_crease = np.exp(-((xx - bgr.shape[1] * 0.52) / 5.0) ** 2) * 28.0
        rng = np.random.default_rng(42)
        noisy = np.clip(
            bgr * illumination[..., None] - fold_crease[..., None] + rng.normal(0.0, 3.5, bgr.shape),
            0,
            255,
        ).astype(np.uint8)
        blurry_photo = cv2.GaussianBlur(noisy, (3, 3), 0.7)

        grid = detect_ecg_grid(blurry_photo)
        self.assertTrue(grid.detected, grid.failure_reason)
        self.assertIsNotNone(grid.pixels_per_mm)
        self.assertAlmostEqual(grid.pixels_per_mm, 4.0, delta=0.6)

        pulses = detect_calibration_pulses(blurry_photo, grid.pixels_per_mm)
        self.assertGreaterEqual(len(pulses), 5)

        # Verify dark trace in shadowed right column (x > 850) digitizes cleanly without false gaps.
        shadow_region = LeadRegion(
            lead="V1",
            label_source="OCR",
            label_confidence=0.95,
            row_index=0,
            x_start=850,
            x_end=1410,
            y_start=150,
            y_end=290,
            baseline_y=220.0,
            duration_seconds=(1410 - 850) / (grid.pixels_per_mm * 25.0),
        )
        res = digitize_lead_region(
            blurry_photo,
            shadow_region,
            pixels_per_mm=grid.pixels_per_mm,
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            baseline_y=220.0,
        )
        self.assertIsNotNone(res.signal_mv)
        self.assertGreaterEqual(res.pixel_coverage, 0.88)

    def test_single_untraced_column_remains_missing_after_resampling(self) -> None:
        image = np.full((120, 300, 3), 255, dtype=np.uint8)
        ys = 55 - np.round(18.0 * np.sin(np.arange(300) / 18.0)).astype(int)
        for x in range(300):
            if x != 150:
                cv2.circle(image, (x, int(ys[x])), 1, (0, 0, 0), -1)
        image[:, 150] = 255
        region = LeadRegion(
            lead="II",
            label_source="OCR",
            label_confidence=0.95,
            row_index=0,
            x_start=0,
            x_end=300,
            y_start=0,
            y_end=120,
            baseline_y=55.0,
            duration_seconds=3.0,
        )

        result = digitize_lead_region(
            image,
            region,
            pixels_per_mm=4.0,
            paper_speed_mm_s=25.0,
            gain_mm_per_mv=10.0,
            baseline_y=55.0,
        )

        self.assertIsNotNone(result.signal_mv)
        self.assertTrue(result.missing_segments_seconds)
        self.assertTrue(np.isnan(result.signal_mv).any())

    def test_ocr_uncertainty_and_alias_confidence_stays_strict(self) -> None:
        # Ambiguous tokens ("av1", "il", "vl", or low-confidence text) must never reach >= 0.75 confidence.
        spans = [
            OCRSpan(text="av1", confidence=0.92, box=(120.0, 400.0, 170.0, 430.0), source="label-column-limb"),
            OCRSpan(text="il", confidence=0.95, box=(120.0, 250.0, 160.0, 280.0), source="label-column-limb"),
            OCRSpan(text="vl", confidence=0.90, box=(120.0, 520.0, 165.0, 550.0), source="label-column-limb"),
            OCRSpan(text="V3", confidence=0.62, box=(760.0, 400.0, 800.0, 430.0), source="label-column-chest"),
        ]
        hits = _explicit_lead_hits(spans, width=1600, height=1200)
        conf_by_lead = {lead: conf for lead, conf, _, _ in hits}
        self.assertLess(conf_by_lead.get("AVL", 0.0), 0.75)
        self.assertLess(conf_by_lead.get("II", 0.0), 0.75)
        self.assertNotIn("V3", [lead for lead, conf, _, src in hits if src != "ambiguous-layout-anchor" and conf >= 0.72])

    def test_unsupported_scrambled_and_2x6_layouts_stay_unconfirmed(self) -> None:
        width, height = 1600, 1000
        image = Image.new("RGB", (width, height), (255, 250, 250))
        draw = ImageDraw.Draw(image)
        _draw_grid(draw, width, height, px_per_mm=4)
        font = _load_font(20)
        # Unsupported scrambled 3x4 geometry (chest leads where limb leads belong and vice versa).
        scrambled_cols = (
            ("V5", "V6", "V1"),
            ("V2", "V3", "V4"),
            ("aVR", "Lead I", "aVF"),
            ("Lead III", "aVL", "Lead II"),
        )
        col_step = width / 4.0
        for row in range(3):
            by = 220 + row * 220
            draw.line([(100, by), (100, by - 40), (120, by - 40), (120, by)], fill=(0, 0, 0), width=2)
            for c_idx, col_leads in enumerate(scrambled_cols):
                lx = int(c_idx * col_step) + (145 if c_idx == 0 else 35)
                draw.text((lx, by - 36), col_leads[row], font=font, fill=(0, 0, 0))
                sx = lx + 75
                ex = int((c_idx + 1) * col_step) - 10 if c_idx < 3 else int(width * 0.94) - 10
                if ex > sx:
                    xs = np.arange(sx, ex + 1)
                    ys = by - np.round(_ecg_wave(xs - sx, 36.0)).astype(int)
                    draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(0, 0, 0), width=2)
        draw.text((110, height - 60), "25 mm/s   10 mm/mV", font=font, fill=(0, 0, 0))

        processing = process_ecg_image_page(
            ECGImagePage(image=image, page_number=1, embedded_text=""),
            manual_rotation_degrees=0,
        )
        self.assertEqual(processing.inspection.detected_layout, "unconfirmed")
        self.assertIsNone(processing.reconstruction.signal)

        # Also check 2-row x 6-column arrangement cannot be forced into 3x4 or 6x2.
        row_anchors_2x6 = [
            PulseDetection(x=100, y=200, width=20, height=40, confidence=0.95),
            PulseDetection(x=100, y=500, width=20, height=40, confidence=0.95),
        ]
        layout_2x6, regs_2x6, _, _, _ = _assign_layout_regions([], row_anchors_2x6, width, height, 4.0, 25.0)
        self.assertEqual(layout_2x6, "unconfirmed")
        self.assertEqual(regs_2x6, [])

    def test_tilted_shadowed_jpeg_grid_adjacent_pulses_and_footer_calibration(self) -> None:
        w, h = 2400, 1800
        img = Image.new("RGB", (w, h), (249, 240, 232))
        draw = ImageDraw.Draw(img)
        px_mm = 4
        for x in range(100, w - 100, px_mm):
            is_maj = ((x - 100) % (5 * px_mm)) == 0
            draw.line(
                [(x, 150), (x, h - 140)],
                fill=(210, 125, 130) if is_maj else (240, 200, 204),
                width=2 if is_maj else 1,
            )
        for y in range(150, h - 140, px_mm):
            is_maj = ((y - 150) % (5 * px_mm)) == 0
            draw.line(
                [(100, y), (w - 100, y)],
                fill=(210, 125, 130) if is_maj else (240, 200, 204),
                width=2 if is_maj else 1,
            )
        font_hdr = _load_font(22)
        font_lbl = _load_font(20)
        draw.text((120, 60), "ID: 123456   HR: 72 bpm   PR: 158 ms", font=font_hdr, fill=(25, 25, 25))
        cols = (("Lead I", "Lead II", "Lead III"), ("aVR", "aVL", "aVF"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))
        col_w = (w - 260) / 4.0
        for row_idx in range(3):
            by = 420 + row_idx * 300
            # Place rectangular 1 mV pulse near a vertical 5 mm grid line (x=140/145).
            draw.line([(130, by), (145, by), (145, by - 40), (165, by - 40), (165, by), (180, by)], fill=(15, 15, 15), width=2)
            for c_idx, col_leads in enumerate(cols):
                lx = int(195 + c_idx * col_w)
                draw.text((lx, by - 68), col_leads[row_idx], font=font_lbl, fill=(10, 10, 10))
                sx = lx + 4
                ex = int(195 + (c_idx + 1) * col_w) - 18
                xs = np.arange(sx, ex)
                ys = by - np.round(_ecg_wave((xs - sx) * 1.1, 32.0)).astype(int)
                draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(12, 12, 12), width=2)
        by_r = 1360
        draw.line([(130, by_r), (145, by_r), (145, by_r - 40), (165, by_r - 40), (165, by_r), (180, by_r)], fill=(15, 15, 15), width=2)
        draw.text((195, by_r - 68), "Lead II", font=font_lbl, fill=(10, 10, 10))
        xs = np.arange(200, w - 130)
        ys = by_r - np.round(_ecg_wave((xs - 200) * 1.1, 32.0)).astype(int)
        draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(12, 12, 12), width=2)
        draw.text((120, h - 90), "25mm/s  10mm/mV  0.05-150Hz  500Hz", font=font_hdr, fill=(25, 25, 25))

        arr = np.asarray(img, dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        shade = 1.0 - 0.32 * (xx / w) - 0.12 * (yy / h)
        bgr = cv2.cvtColor(np.clip(arr * shade[..., None], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 1.6, 1.0)
        tilted = cv2.warpAffine(bgr, rot_m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        ok, buf = cv2.imencode(".jpg", tilted, [cv2.IMWRITE_JPEG_QUALITY, 75])
        self.assertTrue(ok)
        doc = load_ecg_image_document(buf.tobytes(), "tilted_shadowed_3x4.jpg")
        processing = process_ecg_image_page(doc.pages[0], manual_rotation_degrees=0)

        self.assertFalse(processing.inspection.boundary_corrected)
        self.assertGreaterEqual(abs(processing.inspection.deskew_degrees), 0.8)
        self.assertTrue(processing.inspection.grid_detected)
        self.assertAlmostEqual(processing.inspection.pixels_per_mm, 4.0, delta=0.5)
        self.assertEqual(processing.inspection.calibration_pulse_count, 4)
        self.assertTrue(processing.inspection.calibration_confirmed)
        self.assertEqual(processing.inspection.paper_speed_mm_s, 25.0)
        self.assertEqual(processing.inspection.gain_mm_per_mv, 10.0)
        self.assertIn("3x4", processing.inspection.detected_layout)
        self.assertGreaterEqual(len(processing.inspection.explicit_leads), 10)
        self.assertGreaterEqual(len(processing.reconstruction.lead_waveforms), 10)
        self.assertIsNone(processing.reconstruction.signal)

    def test_grid_strength_suppresses_shadowed_dark_waveform_ink_leakage(self) -> None:
        from ui.ecg_image_processing import _grid_strength_map, detect_ecg_grid

        width, height, px_per_mm = 1500, 1050, 4
        img = Image.new("RGB", (width, height), (244, 232, 224))
        draw = ImageDraw.Draw(img)
        for x in range(40, width - 40, px_per_mm):
            is_maj = ((x - 40) % (5 * px_per_mm)) == 0
            draw.line(
                [(x, 80), (x, height - 80)],
                fill=(206, 128, 134) if is_maj else (238, 178, 186),
                width=2 if is_maj else 1,
            )
        for y in range(80, height - 80, px_per_mm):
            is_maj = ((y - 80) % (5 * px_per_mm)) == 0
            draw.line(
                [(40, y), (width - 40, y)],
                fill=(206, 128, 134) if is_maj else (238, 178, 186),
                width=2 if is_maj else 1,
            )

        t = np.arange(0, 1280)
        wave = np.where((t % 160) < 8, 48.0 * np.sin((t % 160) / 8.0 * np.pi), 5.0 * np.sin(t / 14.0))
        trace_mask_img = Image.new("L", (width, height), 0)
        trace_draw = ImageDraw.Draw(trace_mask_img)
        for row in range(6):
            by = 190 + row * 145
            pts = [(110 + int(x), int(round(by - wave[x]))) for x in range(1280)]
            draw.line(pts, fill=(24, 24, 24), width=3)
            trace_draw.line(pts, fill=255, width=3)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        shade = 0.92 - 0.42 * (xx / width)
        bgr = cv2.cvtColor(
            np.clip(np.asarray(img, dtype=np.float32) * shade[..., None], 0, 255).astype(np.uint8),
            cv2.COLOR_RGB2BGR,
        )
        bgr = cv2.GaussianBlur(bgr, (3, 3), 0.55)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        self.assertTrue(ok)
        photo = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        gs = _grid_strength_map(photo)
        core_trace = np.asarray(trace_mask_img) > 0
        self.assertLess(float(np.mean(gs[core_trace])), 10.0)
        grid = detect_ecg_grid(photo)
        self.assertTrue(grid.detected, grid.failure_reason)
        self.assertGreaterEqual(grid.confidence, 0.45)

        # Control: heavy shadowed waveforms without any grid must still fail closed.
        no_grid = Image.new("RGB", (width, height), (242, 232, 224))
        ndraw = ImageDraw.Draw(no_grid)
        for row in range(6):
            by = 190 + row * 145
            pts = [(110 + int(x), int(round(by - wave[x]))) for x in range(1280)]
            ndraw.line(pts, fill=(24, 24, 24), width=3)
        no_grid_bgr = cv2.cvtColor(
            np.clip(np.asarray(no_grid, dtype=np.float32) * shade[..., None], 0, 255).astype(np.uint8),
            cv2.COLOR_RGB2BGR,
        )
        no_grid_grid = detect_ecg_grid(no_grid_bgr)
        self.assertFalse(no_grid_grid.detected)
        self.assertLess(no_grid_grid.confidence, 0.45)

    def test_major_grid_recovery_uses_physical_pulses_without_assuming_speed_or_gain(self) -> None:
        from ui.ecg_image_processing import analyze_ecg_image

        width, height, px_per_mm = 1500, 1080, 3
        major_px = 5 * px_per_mm
        img = Image.new("RGB", (width, height), (244, 234, 226))
        draw = ImageDraw.Draw(img)
        # Draw crisp 5 mm major grid and ultra-faint 1 mm lines eroded by Gaussian/JPEG blur.
        for x in range(45, width - 45, px_per_mm):
            is_maj = ((x - 45) % major_px) == 0
            draw.line(
                [(x, 90), (x, height - 90)],
                fill=(208, 128, 134) if is_maj else (240, 224, 218),
                width=2 if is_maj else 1,
            )
        for y in range(90, height - 90, px_per_mm):
            is_maj = ((y - 90) % major_px) == 0
            draw.line(
                [(45, y), (width - 45, y)],
                fill=(208, 128, 134) if is_maj else (240, 224, 218),
                width=2 if is_maj else 1,
            )

        t = np.arange(0, 1180)
        wave = np.where((t % 150) < 6, 26.0 * np.sin((t % 150) / 6.0 * np.pi), 3.0 * np.sin(t / 14.0))
        pulse_w = 5 * px_per_mm
        pulse_h = 10 * px_per_mm
        for row in range(6):
            by = 200 + row * 135
            draw.line(
                [
                    (85, by),
                    (98, by),
                    (98, by - pulse_h),
                    (98 + pulse_w, by - pulse_h),
                    (98 + pulse_w, by),
                    (98 + pulse_w + 15, by),
                ],
                fill=(20, 20, 20),
                width=2,
            )
            pts = [(175 + int(x), int(round(by - wave[x]))) for x in range(1180)]
            draw.line(pts, fill=(24, 24, 24), width=2)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        shade = 0.94 - 0.28 * (xx / width)
        blurred = cv2.GaussianBlur(
            cv2.cvtColor(
                np.clip(np.asarray(img, dtype=np.float32) * shade[..., None], 0, 255).astype(np.uint8),
                cv2.COLOR_RGB2BGR,
            ),
            (3, 3),
            0.85,
        )
        ok, buf = cv2.imencode(".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 68])
        self.assertTrue(ok)
        jpg = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        jpg_pil = Image.fromarray(cv2.cvtColor(jpg, cv2.COLOR_BGR2RGB))

        result = analyze_ecg_image(jpg_pil, manual_rotation_degrees=0)
        self.assertTrue(result.grid.detected, result.grid.failure_reason)
        self.assertAlmostEqual(result.grid.pixels_per_mm or 0.0, float(px_per_mm), delta=0.6)
        self.assertGreaterEqual(len(result.calibration_pulses), 3)
        self.assertIsNone(result.paper_speed_mm_s)
        self.assertIsNone(result.gain_mm_per_mv)
        self.assertEqual(result.calibration_confidence, 0.0)
        self.assertEqual(len(result.lead_waveforms), 0)
        self.assertIsNone(result.reconstructed_signal)

        # Control: same 5 mm-only grid WITHOUT physical calibration pulses must fail closed.
        no_pulse = Image.new("RGB", (width, height), (244, 234, 226))
        np_draw = ImageDraw.Draw(no_pulse)
        for x in range(45, width - 45, px_per_mm):
            is_maj = ((x - 45) % major_px) == 0
            np_draw.line(
                [(x, 90), (x, height - 90)],
                fill=(208, 128, 134) if is_maj else (240, 224, 218),
                width=2 if is_maj else 1,
            )
        for y in range(90, height - 90, px_per_mm):
            is_maj = ((y - 90) % major_px) == 0
            np_draw.line(
                [(45, y), (width - 45, y)],
                fill=(208, 128, 134) if is_maj else (240, 224, 218),
                width=2 if is_maj else 1,
            )
        for row in range(6):
            by = 200 + row * 135
            pts = [(175 + int(x), int(round(by - wave[x]))) for x in range(1180)]
            np_draw.line(pts, fill=(24, 24, 24), width=2)
        np_blurred = cv2.GaussianBlur(
            cv2.cvtColor(
                np.clip(np.asarray(no_pulse, dtype=np.float32) * shade[..., None], 0, 255).astype(np.uint8),
                cv2.COLOR_RGB2BGR,
            ),
            (3, 3),
            0.85,
        )
        ok, np_buf = cv2.imencode(".jpg", np_blurred, [cv2.IMWRITE_JPEG_QUALITY, 68])
        self.assertTrue(ok)
        np_jpg = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        np_res = analyze_ecg_image(
            Image.fromarray(cv2.cvtColor(np_jpg, cv2.COLOR_BGR2RGB)),
            manual_rotation_degrees=0,
        )
        self.assertFalse(np_res.grid.detected)
        self.assertIsNone(np_res.grid.pixels_per_mm)
        self.assertIsNotNone(np_res.grid.major_grid_px)
        self.assertIsNone(np_res.reconstructed_signal)

    def test_calibration_ocr_separator_errors_and_missing_pair_fail_closed(self) -> None:
        from ui.ecg_image_processing import OCRSpan, _merge_same_line_spans, _parse_calibration

        for speed_tok, gain_tok in (
            ("25 mm|s", "10 mm|mV"),
            ("25 mm\\s", "10 mm\\mV"),
            ("25 mmls", "10 mmlmV"),
            ("25 mm:s", "10 mm1mV"),
            ("25 mm per s", "10 mm per mV"),
            ("25 mm s", "10 mm mV"),
        ):
            spans = [
                OCRSpan(text=speed_tok, confidence=0.92, box=(20, 800, 140, 820), source="ocr"),
                OCRSpan(text=gain_tok, confidence=0.89, box=(160, 800, 290, 820), source="ocr"),
            ]
            speed, gain, conf = _parse_calibration(f"{speed_tok} {gain_tok}", spans, "")
            self.assertEqual(speed, 25.0, msg=speed_tok)
            self.assertEqual(gain, 10.0, msg=gain_tok)
            self.assertAlmostEqual(conf, 0.89, places=4)

        # Three-token horizontal split ('25' + 'mm' + '/s') must merge cleanly.
        split_spans = _merge_same_line_spans(
            [
                OCRSpan(text="25", confidence=0.94, box=(20, 800, 42, 818), source="footer"),
                OCRSpan(text="mm", confidence=0.91, box=(46, 800, 76, 818), source="footer"),
                OCRSpan(text="/s", confidence=0.88, box=(78, 800, 96, 818), source="footer"),
                OCRSpan(text="10", confidence=0.95, box=(120, 800, 142, 818), source="footer"),
                OCRSpan(text="mm", confidence=0.90, box=(146, 800, 176, 818), source="footer"),
                OCRSpan(text="/mV", confidence=0.86, box=(178, 800, 212, 818), source="footer"),
            ]
        )
        sp, gn, cf = _parse_calibration(" ".join(s.text for s in split_spans), split_spans, "")
        self.assertEqual((sp, gn), (25.0, 10.0))
        self.assertAlmostEqual(cf, 0.86, places=4)

        # Strong speed never masks weak gain confidence; missing one fails closed.
        weak_gain = [
            OCRSpan(text="25 mm/s", confidence=0.96, box=(20, 800, 120, 820), source="ocr"),
            OCRSpan(text="10 mm/mV", confidence=0.62, box=(140, 800, 260, 820), source="ocr"),
        ]
        sp_w, gn_w, cf_w = _parse_calibration("25 mm/s 10 mm/mV", weak_gain, "")
        self.assertEqual((sp_w, gn_w), (25.0, 10.0))
        self.assertAlmostEqual(cf_w, 0.62, places=4)

        only_speed = [OCRSpan(text="25 mm/s", confidence=0.97, box=(20, 800, 120, 820), source="ocr")]
        sp_m, gn_m, cf_m = _parse_calibration("25 mm/s", only_speed, "")
        self.assertEqual(sp_m, 25.0)
        self.assertIsNone(gn_m)
        self.assertEqual(cf_m, 0.0)

    def test_metadata_bands_detect_small_text_and_middle_band_under_shadows(self) -> None:
        from ui.ecg_image_processing import _ocr_metadata_bands, _parse_calibration

        width, height, px_per_mm = 1600, 900, 4
        small_font = _load_font(13)
        hdr_font = _load_font(20)

        def _make_pink_sheet() -> Image.Image:
            canvas = Image.new("RGB", (width, height), (249, 240, 234))
            draw = ImageDraw.Draw(canvas)
            for x in range(40, width - 40, px_per_mm):
                is_maj = ((x - 40) % (5 * px_per_mm)) == 0
                draw.line(
                    [(x, 60), (x, height - 60)],
                    fill=(212, 132, 138) if is_maj else (240, 200, 204),
                    width=2 if is_maj else 1,
                )
            for y in range(60, height - 60, px_per_mm):
                is_maj = ((y - 60) % (5 * px_per_mm)) == 0
                draw.line(
                    [(40, y), (width - 40, y)],
                    fill=(212, 132, 138) if is_maj else (240, 200, 204),
                    width=2 if is_maj else 1,
                )
            return canvas

        def _shadow_jpg(canvas: Image.Image) -> np.ndarray:
            arr = np.asarray(canvas, dtype=np.float32)
            yy, xx = np.mgrid[0:height, 0:width]
            shade = 0.94 - 0.34 * (xx / width) - 0.10 * (yy / height)
            bgr = cv2.cvtColor(np.clip(arr * shade[..., None], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
            self.assertTrue(ok)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)

        # Case 1: Small (13 px) calibration text in footer on a wide (1600 px) shadowed JPEG.
        footer_img = _make_pink_sheet()
        fdraw = ImageDraw.Draw(footer_img)
        fdraw.text((80, 40), "ID: 771122   HR: 70 bpm", font=hdr_font, fill=(25, 25, 25))
        fdraw.text((120, height - 75), "25mm/s   10mm/mV   150Hz", font=small_font, fill=(35, 35, 35))
        footer_spans = _ocr_metadata_bands(_shadow_jpg(footer_img))
        sp_f, gn_f, cf_f = _parse_calibration(" ".join(s.text for s in footer_spans), footer_spans, "")
        self.assertEqual((sp_f, gn_f), (25.0, 10.0))
        self.assertGreaterEqual(cf_f, 0.80)

        # Case 2: Calibration text printed in middle divider band (~52% height).
        mid_img = _make_pink_sheet()
        mdraw = ImageDraw.Draw(mid_img)
        mdraw.text((80, 40), "ID: 771133   500 Hz", font=hdr_font, fill=(25, 25, 25))
        mdraw.text((220, int(height * 0.52)), "25 mm/s    10 mm/mV", font=small_font, fill=(35, 35, 35))
        mdraw.text((80, height - 75), "Filter: 0.05-150 Hz", font=hdr_font, fill=(25, 25, 25))
        mid_spans = _ocr_metadata_bands(_shadow_jpg(mid_img))
        sp_m2, gn_m2, cf_m2 = _parse_calibration(" ".join(s.text for s in mid_spans), mid_spans, "")
        self.assertEqual((sp_m2, gn_m2), (25.0, 10.0))
        self.assertGreaterEqual(cf_m2, 0.80)

        # Case 3: Missing calibration text must never be inferred from grid spacing.
        bare_img = _make_pink_sheet()
        bdraw = ImageDraw.Draw(bare_img)
        bdraw.text((80, 40), "ID: 771144", font=hdr_font, fill=(25, 25, 25))
        bare_spans = _ocr_metadata_bands(_shadow_jpg(bare_img))
        sp_b, gn_b, cf_b = _parse_calibration(" ".join(s.text for s in bare_spans), bare_spans, "")
        self.assertIsNone(sp_b)
        self.assertIsNone(gn_b)
        self.assertEqual(cf_b, 0.0)

    def test_ambiguous_lead_tokens_and_explicit_confirmation_stay_strict(self) -> None:
        from ui.ecg_image_processing import OCRSpan, _explicit_lead_hits, _normalize_lead_token

        for raw, expected in (
            ("I", "I"),
            ("II", "II"),
            ("III", "III"),
            ("aVR", "AVR"),
            ("aVL", "AVL"),
            ("aVF", "AVF"),
            ("V1", "V1"),
            ("V2", "V2"),
            ("V3", "V3"),
            ("V4", "V4"),
            ("V5", "V5"),
            ("V6", "V6"),
        ):
            self.assertEqual(_normalize_lead_token(raw), expected, msg=raw)

        # Bare 'l' / '1' outside label/pulse alignment must never be accepted.
        self.assertIsNone(_normalize_lead_token("l"))
        self.assertIsNone(_normalize_lead_token("1"))

        # Pipe/OCR separator errors only normalize inside explicit label zones with capped confidence.
        spans = [
            OCRSpan(text="|I", confidence=0.95, box=(80, 260, 110, 282), source="label-column-limb"),
            OCRSpan(text="II|", confidence=0.95, box=(80, 420, 120, 442), source="label-column-limb"),
            OCRSpan(text="aV|", confidence=0.95, box=(460, 260, 505, 282), source="label-column-q1"),
            OCRSpan(text="V|", confidence=0.95, box=(880, 260, 915, 282), source="label-column-chest"),
            OCRSpan(text="vl", confidence=0.95, box=(460, 420, 495, 442), source="label-column-limb"),
        ]
        hits = _explicit_lead_hits(spans, width=1600, height=1100)
        by_lead = {lead: (conf, src) for lead, conf, _, src in hits}
        self.assertLessEqual(by_lead["II"][0], 0.72)
        self.assertLessEqual(by_lead["III"][0], 0.72)
        self.assertEqual(by_lead["V1"][0], 0.95)
        self.assertIn("AVL", by_lead)
        # Ambiguous 'vl' stays weak layout-anchor only (never >= 0.72 explicit confirmation).
        ambig = [h for h in hits if h[3] == "ambiguous-layout-anchor"]
        self.assertEqual(len(ambig), 1)
        self.assertLessEqual(ambig[0][1], 0.55)

    def test_baseline_guided_ocr_recovers_small_labels_in_3x4_and_6x2_and_missing_stays_fail_closed(self) -> None:
        from ui.ecg_image_processing import (
            _assign_layout_regions,
            _detect_waveform_row_baselines,
            _explicit_lead_hits,
            _ocr_label_columns,
        )

        # Case 1: 3x4 pink-grid shadowed sheet with small faded labels near waveform baselines.
        w, h, px_mm = 1800, 1200, 4
        img34 = Image.new("RGB", (w, h), (249, 240, 234))
        d34 = ImageDraw.Draw(img34)
        for x in range(40, w - 40, px_mm):
            is_maj = ((x - 40) % (5 * px_mm)) == 0
            d34.line([(x, 80), (x, h - 80)], fill=(210, 130, 136) if is_maj else (240, 200, 204), width=2 if is_maj else 1)
        for y in range(80, h - 80, px_mm):
            is_maj = ((y - 80) % (5 * px_mm)) == 0
            d34.line([(40, y), (w - 40, y)], fill=(210, 130, 136) if is_maj else (240, 200, 204), width=2 if is_maj else 1)

        lbl_font = _load_font(17)
        cols34 = (("Lead I", "Lead II", "Lead III"), ("aVR", "aVL", "aVF"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))
        col_w = (w - 220) / 4.0
        for r_idx in range(3):
            by = 280 + r_idx * 270
            for c_idx, col_leads in enumerate(cols34):
                lx = int(120 + c_idx * col_w)
                d34.text((lx, by - 48), col_leads[r_idx], font=lbl_font, fill=(38, 38, 38))
                sx = lx + 4
                ex = int(120 + (c_idx + 1) * col_w) - 24
                xs = np.arange(sx, ex)
                ys = by - np.round(_ecg_wave((xs - sx) * 1.1, 28.0)).astype(int)
                d34.line(list(zip(xs.tolist(), ys.tolist())), fill=(20, 20, 20), width=2)

        arr34 = np.asarray(img34, dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        shade34 = 0.94 - 0.30 * (xx / w) - 0.08 * (yy / h)
        bgr34 = cv2.cvtColor(np.clip(arr34 * shade34[..., None], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf34 = cv2.imencode(".jpg", bgr34, [cv2.IMWRITE_JPEG_QUALITY, 75])
        self.assertTrue(ok)
        jpg34 = cv2.imdecode(buf34, cv2.IMREAD_COLOR)

        rows34 = _detect_waveform_row_baselines(jpg34, float(px_mm))
        self.assertGreaterEqual(len(rows34), 3)
        spans34 = _ocr_label_columns(jpg34, layout_rows=rows34[:3])
        hits34 = _explicit_lead_hits(spans34, w, h)
        layout34, _, explicit34, inferred34, _ = _assign_layout_regions(
            hits34, (), w, h, float(px_mm), 25.0, waveform_baselines=rows34[:3]
        )
        self.assertEqual(layout34, "3x4")
        self.assertEqual(set(explicit34), set(MODEL_LEADS))
        self.assertEqual(len(inferred34), 0)

        # Case 2: 6x2 shadowed sheet where V4 and V5 labels are missing; missing leads must not be inferred.
        w6, h6 = 1600, 1280
        img62 = Image.new("RGB", (w6, h6), (249, 240, 234))
        d62 = ImageDraw.Draw(img62)
        for x in range(40, w6 - 40, px_mm):
            is_maj = ((x - 40) % (5 * px_mm)) == 0
            d62.line([(x, 70), (x, h6 - 70)], fill=(210, 130, 136) if is_maj else (240, 200, 204), width=2 if is_maj else 1)
        for y in range(70, h6 - 70, px_mm):
            is_maj = ((y - 70) % (5 * px_mm)) == 0
            d62.line([(40, y), (w6 - 40, y)], fill=(210, 130, 136) if is_maj else (240, 200, 204), width=2 if is_maj else 1)
        hdr_font = _load_font(22)
        d62.text((80, 30), "25 mm/s   10 mm/mV", font=hdr_font, fill=(25, 25, 25))
        limb_62 = ("Lead I", "Lead II", "Lead III", "aVR", "aVL", "aVF")
        chest_62 = ("V1", "V2", "V3", "", "", "V6")
        for r_idx in range(6):
            by = 190 + r_idx * 175
            d62.line([(65, by), (78, by), (78, by - 40), (98, by - 40), (98, by), (112, by)], fill=(18, 18, 18), width=2)
            d62.text((120, by - 42), limb_62[r_idx], font=lbl_font, fill=(35, 35, 35))
            xs_l = np.arange(182, 740)
            ys_l = by - np.round(_ecg_wave((xs_l - 182) * 1.1, 28.0)).astype(int)
            d62.line(list(zip(xs_l.tolist(), ys_l.tolist())), fill=(20, 20, 20), width=2)
            if chest_62[r_idx]:
                d62.text((790, by - 42), chest_62[r_idx], font=lbl_font, fill=(35, 35, 35))
            xs_r = np.arange(830, 1480)
            ys_r = by - np.round(_ecg_wave((xs_r - 830) * 1.1, 28.0)).astype(int)
            d62.line(list(zip(xs_r.tolist(), ys_r.tolist())), fill=(20, 20, 20), width=2)

        arr62 = np.asarray(img62, dtype=np.float32)
        yy6, xx6 = np.mgrid[0:h6, 0:w6]
        shade62 = 0.94 - 0.28 * (xx6 / w6)
        bgr62 = cv2.cvtColor(np.clip(arr62 * shade62[..., None], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf62 = cv2.imencode(".jpg", bgr62, [cv2.IMWRITE_JPEG_QUALITY, 75])
        self.assertTrue(ok)
        doc62 = load_ecg_image_document(buf62.tobytes(), "missing_v4_v5_6x2.jpg")
        proc62 = process_ecg_image_page(doc62.pages[0], manual_rotation_degrees=0)

        self.assertIn("6x2", proc62.inspection.detected_layout)
        for present in ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V6"):
            self.assertIn(present, proc62.inspection.explicit_leads)
        self.assertNotIn("V4", proc62.inspection.explicit_leads)
        self.assertNotIn("V4", proc62.inspection.inferred_leads)
        self.assertNotIn("V5", proc62.inspection.explicit_leads)
        self.assertNotIn("V5", proc62.inspection.inferred_leads)
        self.assertIsNone(proc62.reconstruction.signal)

    def test_tiny_unreadable_standalone_roman_labels_stay_unconfirmed(self) -> None:
        from ui.ecg_image_processing import (
            _assign_layout_regions,
            _detect_waveform_row_baselines,
            _explicit_lead_hits,
            _ocr_label_columns,
        )

        # Tiny bare I/II/III glyphs on a pink grid must remain unconfirmed (no positional inference).
        w, h, px_mm = 1800, 1200, 4
        img = Image.new("RGB", (w, h), (249, 240, 234))
        draw = ImageDraw.Draw(img)
        for x in range(40, w - 40, px_mm):
            is_maj = ((x - 40) % (5 * px_mm)) == 0
            draw.line(
                [(x, 80), (x, h - 80)],
                fill=(210, 130, 136) if is_maj else (240, 200, 204),
                width=2 if is_maj else 1,
            )
        for y in range(80, h - 80, px_mm):
            is_maj = ((y - 80) % (5 * px_mm)) == 0
            draw.line(
                [(40, y), (w - 40, y)],
                fill=(210, 130, 136) if is_maj else (240, 200, 204),
                width=2 if is_maj else 1,
            )
        lbl_font = _load_font(17)
        for r_idx, text in enumerate(("I", "II", "III")):
            by = 280 + r_idx * 270
            draw.text((120, by - 36), text, font=lbl_font, fill=(38, 38, 38))
            xs = np.arange(124, 496)
            ys = by - np.round(_ecg_wave((xs - 124) * 1.1, 28.0)).astype(int)
            draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(20, 20, 20), width=2)

        bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        rows = _detect_waveform_row_baselines(bgr, float(px_mm))
        self.assertEqual(len(rows), 3)
        spans = _ocr_label_columns(bgr, layout_rows=rows)
        hits = _explicit_lead_hits(spans, w, h)
        layout, regions, explicit, inferred, _ = _assign_layout_regions(
            hits, (), w, h, float(px_mm), 25.0, waveform_baselines=rows
        )

        self.assertEqual(layout, "unconfirmed")
        self.assertEqual(explicit, {})
        self.assertEqual(inferred, {})
        self.assertEqual(regions, [])

        # Common PP-OCR misreads of vertical Roman numerals must also stay rejected.
        misread_spans = [
            OCRSpan("一", 0.95, (120.0, 240.0, 150.0, 260.0), source="label-column-limb"),
            OCRSpan("=", 0.95, (120.0, 510.0, 150.0, 530.0), source="label-column-limb"),
            OCRSpan("川", 0.95, (120.0, 780.0, 150.0, 800.0), source="label-column-limb"),
            OCRSpan("三", 0.95, (120.0, 780.0, 150.0, 800.0), source="label-column-limb"),
        ]
        self.assertEqual(_explicit_lead_hits(misread_spans, w, h), [])


if __name__ == "__main__":
    unittest.main()
