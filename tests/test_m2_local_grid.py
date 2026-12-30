"""Deterministic tests for Phase M2 local, distortion-aware ECG grid detection.

Note: Existing ``ecg_details.png`` and ``ecg_nodetails.png`` are illustrative
pink-grid fixtures, not genuine calibrated clinical ECG photographs.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ui.ecg_image_processing import (
    _detect_ecg_grid_global,
    _estimate_and_deskew,
    detect_ecg_grid,
    detect_local_ecg_grid,
)

REAL_FIXTURES_DIR = Path(__file__).resolve().parent / "real_ecg_photos"


def _make_grid_bgr(
    *,
    width: int = 1600,
    height: int = 1000,
    minor_px: int = 4,
    major_factor: int = 5,
    with_waveforms: bool = True,
) -> np.ndarray:
    image = Image.new("RGB", (width, height), (255, 248, 248))
    draw = ImageDraw.Draw(image)
    major_px = minor_px * major_factor
    for x in range(0, width, minor_px):
        is_maj = (x % major_px == 0)
        color = (212, 138, 148) if is_maj else (244, 206, 212)
        draw.line([(x, 0), (x, height - 1)], fill=color, width=2 if is_maj else 1)
    for y in range(0, height, minor_px):
        is_maj = (y % major_px == 0)
        color = (212, 138, 148) if is_maj else (244, 206, 212)
        draw.line([(0, y), (width - 1, y)], fill=color, width=2 if is_maj else 1)
    if with_waveforms:
        xs = np.arange(80, width - 60)
        for by in (250, 500, 750):
            ph = ((xs - 80) % 80) / 80.0
            wave = 42.0 * np.exp(-((ph - 0.35) / 0.015) ** 2) + 14.0 * np.exp(-((ph - 0.62) / 0.06) ** 2)
            ys = by - np.round(wave).astype(int)
            draw.line(list(zip(xs.tolist(), ys.tolist())), fill=(12, 12, 12), width=2)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _apply_perspective(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[0, 0], [w * 0.72, h * 0.14], [w * 0.72, h * 0.86], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(248, 248, 255))


def _apply_page_curl(bgr: np.ndarray, amplitude_px: float = 18.0) -> np.ndarray:
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Mild horizontal compression/stretch simulating a gentle vertical page fold.
    map_x = xx + amplitude_px * np.sin(2.0 * np.pi * xx / float(w))
    map_y = yy + (amplitude_px * 0.6) * np.sin(np.pi * xx / float(w))
    return cv2.remap(bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _apply_shadow(bgr: np.ndarray, *, uneven: bool = False, hard_band: bool = False) -> np.ndarray:
    arr = bgr.astype(np.float32)
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    factor = np.ones((h, w), dtype=np.float32)
    if uneven:
        factor *= 1.0 - 0.38 * np.clip((xx / w * 0.8 + yy / h * 0.4 - 0.2), 0.0, 1.0)
    if hard_band:
        band = (xx >= w * 0.15) & (xx <= w * 0.52)
        factor[band] *= 0.52
    return np.clip(arr * factor[..., None], 0.0, 255.0).astype(np.uint8)


class M2LocalGridTests(unittest.TestCase):
    def test_uniform_calibrated_grid_passes_global_and_local(self) -> None:
        bgr = _make_grid_bgr(minor_px=4, major_factor=5)
        res = detect_ecg_grid(bgr, include_local_overlay=True)
        self.assertTrue(res.detected, res.failure_reason)
        self.assertAlmostEqual(res.pixels_per_mm, 4.0, delta=0.35)
        self.assertFalse(res.distortion_detected)
        self.assertGreaterEqual(res.local_accepted_tiles, 9)
        self.assertIsNotNone(res.local_grid_diagnostics)
        self.assertIsNotNone(res.local_grid_diagnostics["overlay"])

    def test_rotated_15_and_30_degree_grids_recover_with_deskew(self) -> None:
        base = _make_grid_bgr(minor_px=4, major_factor=5)
        h, w = base.shape[:2]
        for angle in (15.0, 30.0):
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            rot = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(248, 248, 255))
            deskewed, recovered = _estimate_and_deskew(rot, max_angle_deg=35.0)
            self.assertAlmostEqual(abs(recovered), angle, delta=2.0, msg=f"angle={angle}")
            res = detect_ecg_grid(deskewed)
            self.assertTrue(res.detected, f"angle={angle}: {res.failure_reason}")
            self.assertAlmostEqual(res.pixels_per_mm, 4.0, delta=0.5)

    def test_perspective_distortion_withholds_single_global_pixels_per_mm(self) -> None:
        base = _make_grid_bgr(minor_px=5, major_factor=5)
        warped = _apply_perspective(base)
        res = detect_ecg_grid(warped, include_local_overlay=True)
        self.assertFalse(res.detected)
        self.assertIsNone(res.pixels_per_mm)
        self.assertIsNotNone(res.local_grid_diagnostics)
        # Either local tiles detect significant spacing variation OR fail closed safely.
        self.assertTrue(
            res.distortion_detected or res.detector_method == "global_fallback",
            res,
        )

    def test_mild_curved_page_distortion_is_flagged_or_safely_handled(self) -> None:
        base = _make_grid_bgr(minor_px=5, major_factor=5)
        curled = _apply_page_curl(base, amplitude_px=18.0)
        res = detect_ecg_grid(curled, include_local_overlay=True)
        # Under significant curl, we must either detect distortion and withhold
        # global px/mm, or only accept if spacing CV stayed genuinely low.
        if res.detected:
            self.assertFalse(res.distortion_detected)
            self.assertIsNotNone(res.local_spacing_cv)
            self.assertLessEqual(res.local_spacing_cv, 0.08)
        else:
            self.assertIsNone(res.pixels_per_mm)

    def test_uneven_illumination_and_shadowed_grid_remain_detectable(self) -> None:
        base = _make_grid_bgr(minor_px=4, major_factor=5)
        for label, img in (
            ("uneven", _apply_shadow(base, uneven=True)),
            ("shadow_band", _apply_shadow(base, hard_band=True)),
        ):
            res = detect_ecg_grid(img)
            self.assertTrue(res.detected, f"{label}: {res.failure_reason}")
            self.assertAlmostEqual(res.pixels_per_mm, 4.0, delta=0.45)

    def test_non_five_to_one_misleading_grid_is_strictly_rejected(self) -> None:
        misleading = _make_grid_bgr(minor_px=5, major_factor=4)
        local = detect_local_ecg_grid(misleading)
        res = detect_ecg_grid(misleading)
        self.assertEqual(local.accepted_count, 0, local.tiles)
        self.assertFalse(res.detected)
        self.assertIsNone(res.pixels_per_mm)

    def test_missing_grid_sections_still_detected_via_local_tiles(self) -> None:
        bgr = _make_grid_bgr(minor_px=4, major_factor=5)
        # Blank out left 58% of the grid to simulate heavily faded/missing left section.
        bgr[:, : int(bgr.shape[1] * 0.58)] = (250, 248, 248)
        global_res = _detect_ecg_grid_global(bgr)
        local_res = detect_local_ecg_grid(bgr)
        combined = detect_ecg_grid(bgr)
        self.assertGreaterEqual(local_res.accepted_count, 3)
        self.assertFalse(local_res.distortion_detected)
        # Local tiles must maintain strict 5:1 & 0.45 gates and recover scale safely.
        self.assertTrue(combined.detected or global_res.detected, combined.failure_reason)
        if combined.detected:
            self.assertAlmostEqual(combined.pixels_per_mm, 4.0, delta=0.4)

    def test_existing_illustrative_fixtures_stay_fail_closed(self) -> None:
        for filename in ("ecg_details.png", "ecg_nodetails.png"):
            bgr = cv2.imread(str(REAL_FIXTURES_DIR / filename))
            self.assertIsNotNone(bgr)
            res = detect_ecg_grid(bgr, include_local_overlay=True)
            self.assertFalse(res.detected, filename)
            self.assertIsNone(res.pixels_per_mm, filename)
            self.assertIsNotNone(res.local_grid_diagnostics)
            self.assertEqual(res.local_accepted_tiles, 0, filename)
            self.assertIsNotNone(res.local_grid_diagnostics["overlay"])


if __name__ == "__main__":
    unittest.main()
