"""Tests for fail-closed ECG image/document handling."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import unittest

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
        self.assertIn("Incomplete", [m.value for m in app.metric])

        app.sidebar.radio(key="dashboard_navigation").set_value("Clinical Summary").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(any(app.warning))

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

        # Default doctor sidebar hides Research Tools / Model Evaluation.
        nav_options = list(app.sidebar.radio(key="dashboard_navigation").options)
        self.assertEqual(
            nav_options,
            [
                "Dashboard",
                "ECG Analysis",
                "Signal Quality",
                "Clinical Summary",
                "Reports",
                "Lead II image analysis",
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

        # Reports renders PDF, PNG, and JSON export buttons.
        app.sidebar.radio(key="dashboard_navigation").set_value("Reports").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        download_keys = {btn.key for btn in app.get("download_button")}
        self.assertTrue(
            {"download_research_report_pdf", "download_research_report_png", "download_research_report"}.issubset(
                download_keys
            ),
            download_keys,
        )

        # Developer / research mode reveals Research Tools and Model Evaluation.
        app.sidebar.toggle(key="developer_research_mode").set_value(True).run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        dev_options = list(app.sidebar.radio(key="dashboard_navigation").options)
        self.assertIn("Research Tools", dev_options)
        self.assertIn("Model Evaluation", dev_options)
        app.sidebar.radio(key="dashboard_navigation").set_value("Research Tools").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])
        app.sidebar.radio(key="dashboard_navigation").set_value("Model Evaluation").run()
        self.assertFalse(app.exception, [item.message for item in app.exception])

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


if __name__ == "__main__":
    unittest.main()
