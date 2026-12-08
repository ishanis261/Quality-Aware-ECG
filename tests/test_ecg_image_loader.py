"""Tests for fail-closed ECG image/document handling."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas

from deployment.inference_pipeline import MODEL_LEADS, analyze_ecg_signal
from deployment.predict import ECGModelBundle
from ui.ecg_image_loader import (
    ECGImagePage,
    detect_grid_lines,
    identify_leads_from_text,
    inspect_ecg_image_page,
    load_ecg_image_document,
    process_ecg_image_page,
    reconstruct_ecg_image,
    validate_reconstructed_signal,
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


def _synthetic_ecg_image(width: int, height: int = 1440) -> Image.Image:
    px_per_mm = 4
    image = Image.new("RGB", (width, height), (255, 250, 250))
    draw = ImageDraw.Draw(image)
    for x in range(0, width, px_per_mm):
        color = (225, 160, 165) if (x % (5 * px_per_mm) == 0) else (245, 215, 218)
        draw.line([(x, 0), (x, height - 1)], fill=color, width=1)
    for y in range(0, height, px_per_mm):
        color = (225, 160, 165) if (y % (5 * px_per_mm) == 0) else (245, 215, 218)
        draw.line([(0, y), (width - 1, y)], fill=color, width=1)

    font = ImageFont.load_default(size=22)
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            font = ImageFont.truetype(path, 22)
            break
        except OSError:
            continue

    left_leads = ["Lead I", "Lead II", "Lead III", "aVR", "aVL", "aVF"]
    right_leads = ["V1", "V2", "V3", "V4", "V5", "V6"]
    split_x = int(width * 0.5)
    right_edge = int(width * 0.94) - 8

    def ecg_wave(x_arr: np.ndarray, amp_px: float) -> np.ndarray:
        phase = (x_arr % 100.0) / 100.0
        y = np.zeros_like(phase, dtype=float)
        y += 0.15 * amp_px * np.exp(-((phase - 0.18) / 0.03) ** 2)
        y -= 0.12 * amp_px * np.exp(-((phase - 0.30) / 0.012) ** 2)
        y += 1.00 * amp_px * np.exp(-((phase - 0.33) / 0.014) ** 2)
        y -= 0.25 * amp_px * np.exp(-((phase - 0.36) / 0.014) ** 2)
        y += 0.28 * amp_px * np.exp(-((phase - 0.56) / 0.05) ** 2)
        return y

    for row in range(6):
        by = 220 + row * 190
        px = 150
        draw.line(
            [(px, by), (px, by - 40), (px + 20, by - 40), (px + 20, by)],
            fill=(0, 0, 0),
            width=2,
        )
        draw.text((198, by - 36), left_leads[row], font=font, fill=(0, 0, 0))
        draw.text((split_x + 28, by - 36), right_leads[row], font=font, fill=(0, 0, 0))
        left_start = 290
        left_end = split_x - 8
        if left_end > left_start:
            xs_l = np.arange(left_start, left_end + 1)
            ys_l = by - np.round(ecg_wave(xs_l - left_start, 40.0)).astype(int)
            draw.line(list(zip(xs_l.tolist(), ys_l.tolist())), fill=(0, 0, 0), width=2)
        right_start = split_x + 90
        if right_edge > right_start:
            xs_r = np.arange(right_start, right_edge + 1)
            ys_r = by - np.round(ecg_wave(xs_r - right_start, 40.0)).astype(int)
            draw.line(list(zip(xs_r.tolist(), ys_r.tolist())), fill=(0, 0, 0), width=2)

    draw.text((150, height - 65), "25 mm/s   10 mm/mV", font=font, fill=(0, 0, 0))
    return image


class ECGImageDocumentTests(unittest.TestCase):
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

    def test_explicit_calibration_is_reported_but_not_inferred_from_grid(self) -> None:
        image = Image.new("RGB", (240, 160), "white")
        page = ECGImagePage(
            image=image,
            page_number=1,
            embedded_text="Paper speed 25 mm/s; gain 10 mm/mV",
        )

        inspection = inspect_ecg_image_page(page)

        self.assertTrue(inspection.calibration_confirmed)
        self.assertEqual(inspection.paper_speed_mm_s, 25.0)
        self.assertEqual(inspection.gain_mm_per_mv, 10.0)

        unmarked = inspect_ecg_image_page(
            ECGImagePage(image=image, page_number=1, embedded_text="")
        )
        self.assertFalse(unmarked.calibration_confirmed)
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
        self.assertFalse(inspection.calibration_confirmed)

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

    def test_synthetic_12_lead_ecg_image_reconstructs_and_runs_pipeline(self) -> None:
        ecg_image = _synthetic_ecg_image(width=2700)
        buffer = BytesIO()
        ecg_image.save(buffer, format="PNG")
        document = load_ecg_image_document(buffer.getvalue(), "full_10s.png")

        processing = process_ecg_image_page(document.pages[0])

        self.assertEqual(processing.inspection.explicit_leads, MODEL_LEADS)
        self.assertEqual(processing.inspection.inferred_leads, ())
        self.assertTrue(processing.inspection.grid_detected)
        self.assertTrue(processing.inspection.calibration_confirmed)
        self.assertIsNotNone(processing.reconstruction.signal)
        signal = processing.reconstruction.signal
        self.assertEqual(signal.shape, (5000, 12))
        self.assertTrue(np.isfinite(signal).all())

        analysis = analyze_ecg_signal(
            signal,
            500.0,
            MODEL_LEADS,
            record_id="full_10s",
        )
        self.assertEqual(analysis.raw_signal.shape, (5000, 12))
        self.assertTrue(0.0 <= analysis.reliability_score <= 1.0)

        saved_models_dir = Path(__file__).resolve().parents[1] / "saved_models"
        if (saved_models_dir / "xgboost_model.joblib").is_file():
            predictions = ECGModelBundle().predict_all(
                analysis.model_features,
                analysis.raw_signal,
                analysis.sampling_rate,
                reliability_score=analysis.reliability_score,
            )
            self.assertTrue(
                {
                    "xgboost",
                    "reliability_guided_xgboost",
                    "reliability_guided_xgboost_full",
                    "cnn",
                }.issubset(predictions)
            )


if __name__ == "__main__":
    unittest.main()
