"""Tests for Phase B refined Q/S/T matching and additive research measurements."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.interval_extraction import (
    RESEARCH_MEASUREMENT_COLUMNS,
    add_research_measurements,
)
from src.waveform_delineation import (
    _nearest_candidate_in_window,
    _window_matched_wave_samples,
)


class WindowMatchingTests(unittest.TestCase):
    def test_nearest_candidate_in_window(self) -> None:
        self.assertEqual(
            _nearest_candidate_in_window([100, 130, 160], 90, 170, 125), 130
        )
        self.assertIsNone(_nearest_candidate_in_window([], 0, 170, 125))
        self.assertIsNone(_nearest_candidate_in_window([100], 170, 90, 125))
        self.assertIsNone(
            _nearest_candidate_in_window([100], 0, 170, float("nan"))
        )

    def test_window_matching_is_not_index_aligned(self) -> None:
        matched = _window_matched_wave_samples(
            [1960, 965],
            [1000, 2000],
            [950, 1950],
            [1050, 2050],
            500.0,
            5000,
            "Q",
        )
        self.assertEqual(matched, [965, 1960])

    def test_s_candidate_outside_qrs_window_is_missing_not_forced(self) -> None:
        matched = _window_matched_wave_samples(
            [1200],
            [1000],
            [950],
            [1050],
            500.0,
            5000,
            "S",
        )
        self.assertEqual(matched, [None])

    def test_t_window_and_missing_onset_fallback(self) -> None:
        matched_t = _window_matched_wave_samples(
            [1250, 2240],
            [1000, 2000],
            [950, None],
            [1050, None],
            500.0,
            5000,
            "T",
        )
        self.assertEqual(matched_t[0], 1250)
        self.assertEqual(matched_t[1], 2240)

        matched_q = _window_matched_wave_samples(
            [965],
            [1000],
            [None],
            [None],
            500.0,
            5000,
            "Q",
        )
        self.assertEqual(matched_q, [965])


def _synthetic_signal() -> np.ndarray:
    signal = np.zeros(3000, dtype=np.float64)
    signal[440:455] = 0.02
    signal[400] = 0.10
    signal[470] = -0.20
    signal[500] = 1.00
    signal[520] = -0.30
    signal[700] = 0.25
    signal[570] = 0.17
    signal[580] = 0.12
    return signal


def _per_beat(rows: list[dict]) -> pd.DataFrame:
    base = {
        "r_peak_sample": np.nan,
        "p_peak_sample": np.nan,
        "qrs_onset_sample": np.nan,
        "qrs_offset_sample": np.nan,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def _delineation_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"wave_name": "Q", "sample_index": 470, "matched_r_peak_sample": 500},
            {"wave_name": "S", "sample_index": 520, "matched_r_peak_sample": 500},
            {"wave_name": "T", "sample_index": 700, "matched_r_peak_sample": 500},
        ]
    )


class ResearchMeasurementTests(unittest.TestCase):
    def test_amplitudes_and_st_levels(self) -> None:
        per_beat = _per_beat(
            [
                {
                    "r_peak_sample": 500,
                    "p_peak_sample": 400,
                    "qrs_onset_sample": 460,
                    "qrs_offset_sample": 540,
                }
            ]
        )

        enriched = add_research_measurements(
            per_beat, _synthetic_signal(), 500.0, _delineation_table()
        )

        row = enriched.iloc[0]
        self.assertAlmostEqual(row["p_amplitude_mv"], 0.10)
        self.assertAlmostEqual(row["q_amplitude_mv"], -0.20)
        self.assertAlmostEqual(row["r_amplitude_mv"], 1.00)
        self.assertAlmostEqual(row["s_amplitude_mv"], -0.30)
        self.assertAlmostEqual(row["t_amplitude_mv"], 0.25)
        self.assertAlmostEqual(row["st_j60_mv"], 0.15)
        self.assertAlmostEqual(row["st_j80_mv"], 0.10)
        self.assertEqual(row["st_measurement_status"], "measured")

    def test_missing_landmarks_yield_nan_not_fabricated_values(self) -> None:
        per_beat = _per_beat(
            [
                {
                    "r_peak_sample": 500,
                    "p_peak_sample": np.nan,
                    "qrs_onset_sample": np.nan,
                    "qrs_offset_sample": 540,
                }
            ]
        )

        enriched = add_research_measurements(
            per_beat, _synthetic_signal(), 500.0, None
        )

        row = enriched.iloc[0]
        self.assertTrue(np.isnan(row["p_amplitude_mv"]))
        self.assertTrue(np.isnan(row["q_amplitude_mv"]))
        self.assertAlmostEqual(row["r_amplitude_mv"], 1.00)
        self.assertTrue(np.isnan(row["st_j60_mv"]))
        self.assertTrue(np.isnan(row["st_j80_mv"]))
        self.assertEqual(row["st_measurement_status"], "missing_boundary")

    def test_invalid_boundary_order_blocks_st_but_not_amplitudes(self) -> None:
        per_beat = _per_beat(
            [
                {
                    "r_peak_sample": 500,
                    "p_peak_sample": 400,
                    "qrs_onset_sample": 460,
                    "qrs_offset_sample": 490,
                }
            ]
        )

        enriched = add_research_measurements(
            per_beat, _synthetic_signal(), 500.0, _delineation_table()
        )

        row = enriched.iloc[0]
        self.assertEqual(row["st_measurement_status"], "invalid_boundary_order")
        self.assertTrue(np.isnan(row["st_j60_mv"]))
        self.assertAlmostEqual(row["q_amplitude_mv"], -0.20)

    def test_j80_beyond_signal_end_is_nan_while_j60_measured(self) -> None:
        signal = np.zeros(2985, dtype=np.float64)
        signal[2905:2920] = 0.02
        per_beat = _per_beat(
            [
                {
                    "r_peak_sample": 2950,
                    "p_peak_sample": 2900,
                    "qrs_onset_sample": 2925,
                    "qrs_offset_sample": 2950,
                }
            ]
        )

        enriched = add_research_measurements(per_beat, signal, 500.0, None)

        row = enriched.iloc[0]
        self.assertEqual(row["st_measurement_status"], "measured")
        self.assertFalse(np.isnan(row["st_j60_mv"]))
        self.assertTrue(np.isnan(row["st_j80_mv"]))

    def test_existing_columns_unchanged_and_research_columns_appended(self) -> None:
        per_beat = _per_beat(
            [
                {
                    "r_peak_sample": 500,
                    "p_peak_sample": 400,
                    "qrs_onset_sample": 460,
                    "qrs_offset_sample": 540,
                }
            ]
        )

        enriched = add_research_measurements(
            per_beat, _synthetic_signal(), 500.0, _delineation_table()
        )

        pd.testing.assert_frame_equal(
            per_beat, enriched[list(per_beat.columns)], check_dtype=False
        )
        self.assertEqual(
            list(enriched.columns[-len(RESEARCH_MEASUREMENT_COLUMNS) :]),
            RESEARCH_MEASUREMENT_COLUMNS,
        )

    def test_invalid_signal_and_fs_raise(self) -> None:
        per_beat = _per_beat([{"r_peak_sample": 500}])
        with self.assertRaises(ValueError):
            add_research_measurements(per_beat, np.zeros((10, 2)), 500.0)
        with self.assertRaises(ValueError):
            add_research_measurements(per_beat, np.zeros(10), 0.0)


if __name__ == "__main__":
    unittest.main()
