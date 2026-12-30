"""Deterministic tests for Phase M1 ECG image preprocessing improvements.

Note: Existing ``ecg_details.png`` and ``ecg_nodetails.png`` are illustrative
pink-grid fixtures, not genuine calibrated clinical ECG photographs. These tests
verify preprocessing behaviour, fallback safety, and invariants—not real-world
diagnostic accuracy.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ui.ecg_image_processing import (
    OCRSpan,
    _detect_waveform_row_baselines,
    _estimate_and_deskew,
    _ink_contrast_legacy,
    _ink_contrast_with_meta,
    detect_ecg_grid,
)

REAL_FIXTURES_DIR = Path(__file__).resolve().parent / "real_ecg_photos"


def _make_synthetic_ecg_bgr(
    *,
    width: int = 1600,
    height: int = 1000,
    with_header: bool = True,
    with_shadow: bool = True,
    with_pink_grid: bool = True,
    rotation_deg: float = 0.0,
) -> np.ndarray:
    bg = (255, 248, 248) if with_pink_grid else (248, 248, 248)
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    if with_pink_grid:
        for x in range(0, width, 4):
            color = (218, 150, 158) if x % 20 == 0 else (245, 212, 216)
            draw.line([(x, 0), (x, height - 1)], fill=color, width=1)
        for y in range(0, height, 4):
            color = (218, 150, 158) if y % 20 == 0 else (245, 212, 216)
            draw.line([(0, y), (width - 1, y)], fill=color, width=1)

    if with_header:
        draw.text(
            (80, 35),
            "PATIENT: SYNTHETIC TEST   ID: 123456   AGE: 54   SEX: M   DATE: 2026-01-01",
            fill=(15, 15, 15),
        )
        draw.text(
            (80, 68),
            "HR: 75 bpm   PR: 160 ms   QRS: 92 ms   QT/QTc: 390/436 ms   Axis: +30 deg",
            fill=(15, 15, 15),
        )
        draw.text(
            (80, 100),
            "Sinus rhythm   Normal ECG   25mm/s  10mm/mV  0.5-40Hz  AC60",
            fill=(15, 15, 15),
        )

    xs = np.arange(140, width - 80)
    for by in (290, 520, 750):
        draw.line([(80, by), (80, by - 40), (100, by - 40), (100, by)], fill=(10, 10, 10), width=2)
        ph = ((xs - 140) % 80) / 80.0
        wave = (
            12.0 * np.exp(-((ph - 0.20) / 0.04) ** 2)
            + 46.0 * np.exp(-((ph - 0.36) / 0.015) ** 2)
            - 10.0 * np.exp(-((ph - 0.40) / 0.014) ** 2)
            + 16.0 * np.exp(-((ph - 0.64) / 0.06) ** 2)
        )
        ys = by - np.round(wave).astype(int)
        draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(10, 10, 10), width=2)

    arr = np.asarray(image, dtype=np.float32)
    if with_shadow:
        yy, xx = np.mgrid[0:height, 0:width]
        shadow = 1.0 - 0.30 * np.clip((xx / width * 0.7 + yy / height * 0.5 - 0.25), 0.0, 1.0)
        arr = np.clip(arr * shadow[..., None], 0.0, 255.0)
    bgr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)
    if rotation_deg != 0.0:
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), rotation_deg, 1.0)
        bgr = cv2.warpAffine(
            bgr,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderValue=(bg[2], bg[1], bg[0]),
        )
    return bgr


def _ink_metrics(bgr: np.ndarray, contrast: np.ndarray) -> dict[str, float]:
    thr = float(np.clip(np.percentile(contrast, 99) * 0.32, 42.0, 78.0))
    mask = contrast >= thr
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    dark_gt = (r < 110) & (g < 110) & (b < 110)
    pink_gt = (r.astype(np.int16) - g.astype(np.int16)) >= 20
    tp = int((mask & dark_gt).sum())
    fn = int((~mask & dark_gt).sum())
    fp_pink = int((mask & pink_gt).sum())
    return {
        "recall": tp / max(tp + fn, 1),
        "fp_pink": float(fp_pink),
        "prec_vs_pink": tp / max(tp + fp_pink, 1),
    }


class M1PreprocessingTests(unittest.TestCase):
    def test_lab_ink_reduces_pink_halos_on_existing_fixtures(self) -> None:
        for filename, expected_rows in (
            ("ecg_details.png", 6),
            ("ecg_nodetails.png", 6),
        ):
            bgr = cv2.imread(str(REAL_FIXTURES_DIR / filename))
            self.assertIsNotNone(bgr)
            legacy = _ink_contrast_legacy(bgr, None)
            lab_map, method, reason = _ink_contrast_with_meta(bgr, None)
            self.assertEqual(method, "lab_chroma")
            self.assertIsNone(reason)

            old_m = _ink_metrics(bgr, legacy)
            new_m = _ink_metrics(bgr, lab_map)
            self.assertGreaterEqual(new_m["recall"], 0.995)
            self.assertLess(new_m["fp_pink"], old_m["fp_pink"] * 0.70)
            self.assertGreater(new_m["prec_vs_pink"], old_m["prec_vs_pink"])

            baselines, bl_meta = _detect_waveform_row_baselines(bgr, None, return_meta=True)
            self.assertEqual(len(baselines), expected_rows, (filename, baselines, bl_meta))
            if filename == "ecg_details.png":
                # Header rows (~72, ~127) must be excluded rather than treated as leads.
                self.assertEqual(bl_meta["method"], "banner_masked")
                self.assertGreater(bl_meta["banner_rows_masked"], 0)
                self.assertTrue(all(y >= 200.0 for y in baselines), baselines)

            # Grid validation thresholds must remain fail-closed on illustrative images.
            grid = detect_ecg_grid(bgr)
            self.assertFalse(grid.detected)

    def test_synthetic_shadowed_header_ecg_excludes_banner_and_keeps_grid(self) -> None:
        bgr = _make_synthetic_ecg_bgr(with_header=True, with_shadow=True, with_pink_grid=True)
        legacy = _ink_contrast_legacy(bgr, None)
        lab_map, method, _ = _ink_contrast_with_meta(bgr, None)
        self.assertEqual(method, "lab_chroma")
        old_m = _ink_metrics(bgr, legacy)
        new_m = _ink_metrics(bgr, lab_map)
        self.assertEqual(new_m["recall"], 1.0)
        self.assertLessEqual(new_m["fp_pink"], old_m["fp_pink"])

        hdr_spans = (
            OCRSpan("PATIENT: SYNTHETIC TEST", 0.95, (80, 32, 420, 52), "page"),
            OCRSpan("HR: 75 bpm PR: 160 ms", 0.95, (80, 64, 420, 84), "page"),
        )
        baselines, bl_meta = _detect_waveform_row_baselines(
            bgr, None, ocr_spans=hdr_spans, return_meta=True
        )
        self.assertEqual(bl_meta["method"], "banner_masked")
        self.assertEqual(len(baselines), 3, baselines)
        for detected_y, expected_y in zip(baselines, (290.0, 520.0, 750.0)):
            self.assertAlmostEqual(detected_y, expected_y, delta=8.0)

        grid = detect_ecg_grid(bgr)
        self.assertTrue(grid.detected)
        self.assertIsNotNone(grid.pixels_per_mm)
        self.assertAlmostEqual(grid.pixels_per_mm, 4.0, delta=0.4)

    def test_wider_deskew_recovers_15_degree_rotation_without_clipping(self) -> None:
        bgr_rot = _make_synthetic_ecg_bgr(
            with_header=True,
            with_shadow=True,
            with_pink_grid=True,
            rotation_deg=15.0,
        )
        # Old 9-degree limit leaves image uncorrected and grid unconfirmed.
        _, old_angle = _estimate_and_deskew(bgr_rot, max_angle_deg=9.0)
        self.assertEqual(old_angle, 0.0)
        self.assertFalse(detect_ecg_grid(bgr_rot).detected)

        # Improved 35-degree limit recovers the tilt on expanded canvas and restores grid.
        deskewed, new_angle = _estimate_and_deskew(bgr_rot, max_angle_deg=35.0)
        self.assertAlmostEqual(abs(new_angle), 15.0, delta=1.5)
        self.assertGreater(deskewed.shape[1], bgr_rot.shape[1])
        self.assertGreater(deskewed.shape[0], bgr_rot.shape[0])
        grid_after = detect_ecg_grid(deskewed)
        self.assertTrue(grid_after.detected, grid_after.failure_reason)
        self.assertAlmostEqual(grid_after.pixels_per_mm, 4.0, delta=0.5)

    def test_fallbacks_preserve_legacy_on_grayscale_and_blank_images(self) -> None:
        # Grayscale (no pink chroma) must cleanly fall back to legacy ink contrast.
        gray_ecg = _make_synthetic_ecg_bgr(with_pink_grid=False, with_header=False)
        _, method, reason = _ink_contrast_with_meta(gray_ecg, None)
        self.assertEqual(method, "legacy")
        self.assertEqual(reason, "no_significant_pink_chroma")

        # Blank/flat image must never trigger speculative deskew.
        blank = np.full((600, 900, 3), 245, dtype=np.uint8)
        out, angle = _estimate_and_deskew(blank, max_angle_deg=35.0)
        self.assertEqual(angle, 0.0)
        self.assertEqual(out.shape, blank.shape)

    def test_raster_full_signal_none_invariant_remains_intact(self) -> None:
        src = Path("ui/ecg_image_processing.py").read_text(encoding="utf-8")
        self.assertIn("full_signal = None", src)
        self.assertNotIn("full_signal = np.", src)


if __name__ == "__main__":
    unittest.main()
