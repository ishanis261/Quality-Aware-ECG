"""Automated tests for M7 PTB-XL rendered 12-lead ECG image dataset generation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd

from deployment.inference_pipeline import MODEL_LEADS
from preprocessing.prepare_labels import DIAGNOSTIC_CLASSES
from src.ecg_loader import DEFAULT_PTBXL_DATASET_DIR
from training.generate_ecg_image_dataset import (
    RenderConfig,
    SOURCE_TYPE,
    _classify_load_error,
    build_ecg_template,
    generate_dataset,
    render_12_lead_ecg_image,
    reorder_and_validate_signal,
    verify_no_patient_leakage,
)


def _synthetic_12_lead(seed: int = 42, amplitude: float = 0.8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(5000, dtype=np.float64) / 500.0
    sig = np.zeros((5000, 12), dtype=np.float64)
    for col in range(12):
        phase = t % 0.85
        r_peak = amplitude * np.exp(-((phase - 0.30) / 0.018) ** 2)
        t_wave = 0.22 * amplitude * np.exp(-((phase - 0.56) / 0.055) ** 2)
        sig[:, col] = r_peak + t_wave + rng.normal(0.0, 0.005, size=5000)
    return sig


class M7ECGImageDatasetTests(unittest.TestCase):
    def test_template_dimensions_scale_pulses_and_zero_label_leakage(self) -> None:
        config = RenderConfig()
        template = build_ecg_template(config)
        self.assertEqual(template.shape, (1140, 864, 3))
        self.assertEqual(template.dtype, np.uint8)
        self.assertEqual(config.waveform_width_px, 750)  # 10 s * 25 mm/s * 3 px/mm
        self.assertAlmostEqual(config.px_per_mv, 30.0)  # 10 mm/mV * 3 px/mm
        self.assertEqual(config.baseline_y(0) - config.header_height_px, 126)  # +4.2 mV headroom
        self.assertEqual(
            (config.canvas_height_px - config.footer_height_px) - config.baseline_y(11),
            126,  # -4.2 mV footroom
        )

        # Verify dark calibration pulse ink exists on every single one of the 12 rows.
        pulse_x0 = config.left_margin_px - int(round(config.pulse_width_mm * config.pixels_per_mm)) - 12
        pulse_w = int(round(config.pulse_width_mm * config.pixels_per_mm))
        pulse_h = int(round(config.pulse_height_mm * config.pixels_per_mm))
        for idx in range(12):
            base_y = config.baseline_y(idx)
            patch = template[base_y - pulse_h - 1 : base_y + 2, pulse_x0 - 2 : pulse_x0 + pulse_w + 2]
            dark_pixels = int((patch.max(axis=2) < 60).sum())
            self.assertGreater(dark_pixels, 30, f"Missing calibration pulse ink on row {idx}")

    def test_canonical_lead_reordering_and_reproducible_rendering(self) -> None:
        config = RenderConfig()
        template = build_ecg_template(config)
        canonical_sig = _synthetic_12_lead(seed=7)
        shuffled_leads = tuple(reversed(MODEL_LEADS))
        shuffled_sig = canonical_sig[:, ::-1]

        reordered = reorder_and_validate_signal(shuffled_sig, 500.0, shuffled_leads, config)
        np.testing.assert_array_equal(reordered, canonical_sig)

        img_a, clipped_a = render_12_lead_ecg_image(canonical_sig, 500.0, MODEL_LEADS, config=config, template=template)
        img_b, clipped_b = render_12_lead_ecg_image(shuffled_sig, 500.0, shuffled_leads, config=config, template=template)
        self.assertEqual(clipped_a, 0)
        self.assertEqual(clipped_b, 0)
        self.assertEqual(img_a.shape, (1140, 864, 3))
        np.testing.assert_array_equal(img_a, img_b)

        # Verify dark waveform ink was rendered across all 12 rows (not blank template).
        diff_mask = np.any(img_a != template, axis=2)
        for idx in range(12):
            base_y = config.baseline_y(idx)
            row_diff = diff_mask[base_y - 30 : base_y + 15, config.left_margin_px : config.left_margin_px + config.waveform_width_px]
            self.assertGreater(int(row_diff.sum()), 200, f"Missing waveform ink on row {idx}")

    def test_dc_offset_invariance_and_high_amplitude_peaks_without_clipping(self) -> None:
        config = RenderConfig()
        template = build_ecg_template(config)
        base_sig = _synthetic_12_lead(seed=11, amplitude=0.8)
        # Add +3.5 mV peak on row 0 (I) and -3.5 mV peak on row 11 (V6).
        base_sig[500:520, 0] = 3.5
        base_sig[1500:1520, 11] = -3.5
        shifted_sig = base_sig.copy()
        shifted_sig[:, 0] += 5.0
        shifted_sig[:, 11] -= 4.0

        img_base, clip_base = render_12_lead_ecg_image(base_sig, 500.0, MODEL_LEADS, config=config, template=template)
        img_shifted, clip_shifted = render_12_lead_ecg_image(shifted_sig, 500.0, MODEL_LEADS, config=config, template=template)
        self.assertEqual(clip_base, 0)
        self.assertEqual(clip_shifted, 0)
        np.testing.assert_array_equal(img_base, img_shifted)

        # Verify fixed 10 mm/mV scale (1.0 mV step == 30 px vertically, never rescaled per lead).
        step_sig = np.zeros((5000, 12), dtype=np.float64)
        step_sig[2500:, 0] = 1.0  # 1 mV square step on lead I
        step_sig[2500:, 6] = 1.0  # same 1 mV step on lead V1 (identical vertical shift)
        img_step, clip_step = render_12_lead_ecg_image(step_sig, 500.0, MODEL_LEADS, config=config, template=template)
        self.assertEqual(clip_step, 0)
        x_low = config.left_margin_px + 200
        x_high = config.left_margin_px + 550
        for row_idx in (0, 6):
            by = config.baseline_y(row_idx)
            low_y = int(np.argmin(img_step[by - 50 : by + 40, x_low].max(axis=1))) + (by - 50)
            high_y = int(np.argmin(img_step[by - 50 : by + 40, x_high].max(axis=1))) + (by - 50)
            self.assertAlmostEqual(float(low_y - high_y), 30.0, delta=1.5)

    def test_corrupted_missing_or_invalid_signals_raise_cleanly(self) -> None:
        config = RenderConfig()
        good = _synthetic_12_lead(seed=1)

        with self.assertRaisesRegex(ValueError, "non-finite"):
            bad_nan = good.copy()
            bad_nan[100, 3] = np.nan
            reorder_and_validate_signal(bad_nan, 500.0, MODEL_LEADS, config)
        self.assertEqual(
            _classify_load_error(ValueError("Signal contains 1 non-finite sample(s)")),
            "corrupted_nonfinite_signal",
        )

        with self.assertRaisesRegex(ValueError, "sampling rate"):
            reorder_and_validate_signal(good, 100.0, MODEL_LEADS, config)
        with self.assertRaisesRegex(ValueError, "Expected shape"):
            reorder_and_validate_signal(good[:2500, :], 500.0, MODEL_LEADS, config)
        with self.assertRaisesRegex(ValueError, "Missing canonical lead"):
            reorder_and_validate_signal(good, 500.0, (*MODEL_LEADS[:-1], "EXTRA"), config)

    def test_patient_leakage_verification_catches_overlap(self) -> None:
        clean = pd.DataFrame(
            {
                "split": ["train", "train", "validation", "test"],
                "patient_id": [1, 2, 3, 4],
            }
        )
        res = verify_no_patient_leakage(clean)
        self.assertTrue(res["leakage_free"])

        leaked = pd.DataFrame(
            {
                "split": ["train", "validation", "test"],
                "patient_id": [1, 1, 3],
            }
        )
        with self.assertRaisesRegex(ValueError, "Patient leakage detected"):
            verify_no_patient_leakage(leaked)

    def test_end_to_end_generation_preserves_labels_splits_and_metadata(self) -> None:
        if not (DEFAULT_PTBXL_DATASET_DIR / "ptbxl_database.csv").is_file():
            self.skipTest("PTB-XL dataset not present.")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ecg_image_dataset"
            manifest = generate_dataset(
                dataset_dir=DEFAULT_PTBXL_DATASET_DIR,
                output_dir=out_dir,
                limit_per_split=2,
                workers=2,
            )
            self.assertEqual(manifest["source_type"], SOURCE_TYPE)
            self.assertTrue(manifest["not_clinical_photographs"])
            self.assertEqual(manifest["total_images"], 6)
            self.assertEqual(manifest["splits"]["train"]["image_count"], 2)
            self.assertEqual(manifest["splits"]["validation"]["image_count"], 2)
            self.assertEqual(manifest["splits"]["test"]["image_count"], 2)
            self.assertTrue(manifest["patient_leakage_verification"]["leakage_free"])
            self.assertTrue((out_dir / "dataset_manifest.json").is_file())
            self.assertTrue((out_dir / "metadata" / "skipped_records.csv").is_file())

            all_df = pd.read_csv(out_dir / "metadata" / "all_records.csv")
            self.assertEqual(len(all_df), 6)
            for cls in DIAGNOSTIC_CLASSES:
                self.assertIn(cls, all_df.columns)
                self.assertTrue(set(all_df[cls].unique()).issubset({0, 1}))
            for _, row in all_df.iterrows():
                img_path = out_dir / str(row["image_rel_path"])
                self.assertTrue(img_path.is_file())
                img = cv2.imread(str(img_path))
                self.assertIsNotNone(img)
                self.assertEqual(img.shape, (1140, 864, 3))
                self.assertEqual(row["source_type"], SOURCE_TYPE)
                labels = json.loads(str(row["diagnostic_superclasses"]))
                self.assertGreaterEqual(len(labels), 1)


if __name__ == "__main__":
    unittest.main()
