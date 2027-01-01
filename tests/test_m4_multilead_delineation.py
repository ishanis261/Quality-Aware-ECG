"""M4 checks for calibrated, gap-aware image-derived waveform delineation."""

from __future__ import annotations

from dataclasses import replace
import json
from unittest.mock import patch
import unittest

import numpy as np

from deployment.inference_pipeline import MODEL_LEADS
from src.multilead_delineation import (
    LeadDelineationInput,
    _make_beat,
    delineate_all_leads,
    delineate_lead,
    delineation_as_dict,
)


def _input(
    lead: str = "II",
    signal: np.ndarray | None = None,
    **overrides,
) -> LeadDelineationInput:
    if signal is None:
        signal = np.zeros(1200, dtype=np.float64)
    values = {
        "lead": lead,
        "signal_mv": signal,
        "sampling_rate_hz": 500.0,
        "pixels_per_mm": 4.0,
        "paper_speed_mm_s": 25.0,
        "gain_mm_per_mv": 10.0,
        "calibration_confidence": 0.98,
        "calibration_status": "calibrated",
        "calibration_confirmed": True,
        "extraction_confidence": 0.93,
        "processing_status": "success",
        "pixel_coverage": 0.96,
        "duration_seconds": float(signal.size / 500.0),
        "missing_segments_seconds": (),
        "warning": None,
    }
    values.update(overrides)
    return LeadDelineationInput(**values)


def _fake_peaks(signal: np.ndarray, fs: float) -> dict[str, list[int | None]]:
    """Return two complete, deterministic beat landmark sets within each run."""
    del fs
    r_peaks = [300, 700] if signal.size >= 900 else [300]
    return {
        "P": [r - 100 for r in r_peaks],
        "Q": [r - 20 for r in r_peaks],
        "R": r_peaks,
        "S": [r + 20 for r in r_peaks],
        "T": [r + 150 for r in r_peaks],
    }


def _fake_boundaries(
    signal: np.ndarray, fs: float, r_peaks: np.ndarray, **kwargs
) -> dict[str, list[int | None]]:
    del signal, fs, kwargs
    return {
        "p_onset": [int(r) - 130 for r in r_peaks],
        "p_offset": [int(r) - 70 for r in r_peaks],
        "qrs_onset": [int(r) - 40 for r in r_peaks],
        "qrs_offset": [int(r) + 35 for r in r_peaks],
        "t_onset": [int(r) + 90 for r in r_peaks],
        "t_offset": [int(r) + 230 for r in r_peaks],
    }


class M4CalibrationTests(unittest.TestCase):
    def test_unverified_calibration_and_low_confidence_withhold_measurements(self) -> None:
        cases = (
            (replace(_input(), calibration_confirmed=False), "not confirmed"),
            (replace(_input(), calibration_confirmed="false"), "not confirmed"),
            (replace(_input(), calibration_status="partial"), "not calibrated"),
            (replace(_input(), paper_speed_mm_s=None), "paper speed"),
            (replace(_input(), gain_mm_per_mv=None), "voltage gain"),
            (replace(_input(), sampling_rate_hz=None), "sampling rate"),
            (replace(_input(), sampling_rate_hz="invalid"), "sampling rate"),
            (replace(_input(), extraction_confidence=0.549), "below 0.55"),
            (replace(_input(), extraction_confidence=1.01), "outside its valid 0 to 1 range"),
            (replace(_input(), extraction_confidence=None), "confidence is missing or invalid"),
            (replace(_input(), extraction_confidence="invalid"), "confidence is missing or invalid"),
            (replace(_input(), processing_status="low_confidence"), "not eligible"),
        )
        for item, expected in cases:
            with self.subTest(expected=expected):
                result = delineate_lead(item)
                self.assertEqual(result.status, "unavailable")
                self.assertIn(expected, result.reason or "")
                self.assertEqual(result.calibration_status, item.calibration_status)
                if isinstance(item.extraction_confidence, (int, float)):
                    self.assertEqual(result.extraction_confidence, item.extraction_confidence)
                else:
                    self.assertIsNone(result.extraction_confidence)

        malformed_signal = delineate_lead(replace(_input(), signal_mv=["not numeric"]))
        self.assertEqual(malformed_signal.status, "unavailable")
        self.assertIn("could not be converted", malformed_signal.reason or "")

    def test_noisy_low_confidence_trace_is_rejected_with_reason(self) -> None:
        rng = np.random.default_rng(417)
        noisy = rng.normal(0.0, 0.8, 1200)
        result = delineate_lead(_input(signal=noisy, extraction_confidence=0.54))
        self.assertEqual(result.status, "unavailable")
        self.assertIn("extraction confidence", result.reason or "")


class M4DelineationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.peaks_patch = patch(
            "src.multilead_delineation.delineate_pqrst", side_effect=_fake_peaks
        )
        self.boundaries_patch = patch(
            "src.multilead_delineation.delineate_boundaries",
            side_effect=_fake_boundaries,
        )
        self.peaks_patch.start()
        self.boundaries_patch.start()
        self.addCleanup(self.peaks_patch.stop)
        self.addCleanup(self.boundaries_patch.stop)

    def test_all_twelve_leads_keep_identity_order_and_per_lead_metadata(self) -> None:
        inputs = {
            lead: _input(
                lead=lead,
                sampling_rate_hz=500.0 + index,
                duration_seconds=1200 / (500.0 + index),
            )
            for index, lead in enumerate(MODEL_LEADS)
        }
        result = delineate_all_leads(inputs)

        self.assertEqual(tuple(item.lead for item in result.leads), MODEL_LEADS)
        self.assertEqual(result.available_lead_count, 12)
        for index, item in enumerate(result.leads):
            with self.subTest(lead=item.lead):
                self.assertEqual(item.beats[0].lead, MODEL_LEADS[index])
                self.assertEqual(item.sampling_rate_hz, 500.0 + index)
                self.assertEqual(item.pixels_per_mm, 4.0)
                self.assertEqual(item.paper_speed_mm_s, 25.0)
                self.assertEqual(item.gain_mm_per_mv, 10.0)

    def test_landmarks_intervals_qtc_and_original_sample_positions(self) -> None:
        result = delineate_lead(_input())
        beat = result.beats[0]

        self.assertEqual(beat.sample_indices["p_onset"], 170)
        self.assertEqual(beat.sample_indices["p_peak"], 200)
        self.assertEqual(beat.sample_indices["p_offset"], 230)
        self.assertEqual(beat.sample_indices["q_peak"], 280)
        self.assertEqual(beat.sample_indices["r_peak"], 300)
        self.assertEqual(beat.sample_indices["s_peak"], 320)
        self.assertEqual(beat.sample_indices["qrs_onset"], 260)
        self.assertEqual(beat.sample_indices["qrs_offset"], 335)
        self.assertEqual(beat.sample_indices["st_start"], 335)
        self.assertEqual(beat.sample_indices["st_end"], 390)
        self.assertEqual(beat.sample_indices["t_peak"], 450)
        self.assertEqual(beat.sample_indices["t_offset"], 530)
        self.assertAlmostEqual(beat.timestamps_seconds["r_peak"], 0.6)
        self.assertAlmostEqual(beat.intervals_ms["pr_interval_ms"], 180.0)
        self.assertAlmostEqual(beat.intervals_ms["qrs_duration_ms"], 150.0)
        self.assertAlmostEqual(beat.intervals_ms["qt_interval_ms"], 540.0)
        self.assertAlmostEqual(
            beat.intervals_ms["qtc_bazett_ms"], 540.0 / np.sqrt(0.8)
        )
        self.assertAlmostEqual(
            beat.intervals_ms["qtc_fridericia_ms"], 540.0 / np.cbrt(0.8)
        )
        self.assertEqual(beat.measurement_statuses["st_segment"], "valid")
        self.assertEqual(beat.measurement_statuses["st_j60_mv"], "research_estimate")
        self.assertEqual(beat.measurement_statuses["st_j80_mv"], "research_estimate")
        self.assertNotIn("st_j60_mv", result.summary_intervals_ms)
        self.assertIn("st_j60_mv", result.summary_st_measurements_mv)

    def test_qtc_correction_statuses_are_independent(self) -> None:
        waves = {
            "P": [200],
            "Q": [280],
            "R": [300],
            "S": [320],
            "T": [450],
        }
        boundaries = {
            "p_onset": [170],
            "p_offset": [230],
            "qrs_onset": [260],
            "qrs_offset": [335],
            "t_onset": [390],
            "t_offset": [530],
        }
        interval_row = {
            "pr_interval_ms": 180.0,
            "pr_status": "valid",
            "qrs_duration_ms": 150.0,
            "qrs_status": "valid",
            "qt_interval_ms": 600.0,
            "qt_status": "valid",
            "rr_interval_ms": 300.0,
            "rr_status": "available",
            "qtc_bazett_ms": 600.0 / np.sqrt(0.3),
            "qtc_fridericia_ms": 600.0 / np.cbrt(0.3),
        }
        beat = _make_beat(
            lead="II",
            beat_number=1,
            segment_number=1,
            run_start=0,
            fs=500.0,
            run_length=1200,
            wave_values=waves,
            boundaries=boundaries,
            beat_index=0,
            interval_row=interval_row,
            st_row=None,
            edge_reasons={},
            trace_confidence=0.93,
        )

        self.assertIsNone(beat.intervals_ms["qtc_bazett_ms"])
        self.assertEqual(beat.measurement_statuses["qtc_bazett_ms"], "unavailable")
        self.assertAlmostEqual(beat.intervals_ms["qtc_fridericia_ms"], 600.0 / np.cbrt(0.3))
        self.assertEqual(beat.measurement_statuses["qtc_fridericia_ms"], "valid")
        self.assertIn("qtc_bazett_ms", beat.unavailable_reasons)

    def test_gaps_split_runs_and_qtc_does_not_pair_across_gap(self) -> None:
        signal = np.zeros(2600, dtype=np.float64)
        signal[1000:1100] = np.nan
        item = _input(
            signal=signal,
            processing_status="partial",
            missing_segments_seconds=((2.0, 2.2),),
        )
        def gap_peaks(run, fs):
            del fs
            r_peaks = [300, 600] if run.size == 1000 else [300, 700]
            return {
                "P": [r - 100 for r in r_peaks],
                "Q": [r - 20 for r in r_peaks],
                "R": r_peaks,
                "S": [r + 20 for r in r_peaks],
                "T": [r + 150 for r in r_peaks],
            }

        with patch("src.multilead_delineation.delineate_pqrst", side_effect=gap_peaks):
            result = delineate_lead(item)

        self.assertEqual(result.beat_count, 4)
        self.assertEqual([beat.segment_number for beat in result.beats], [1, 1, 2, 2])
        self.assertEqual([beat.sample_indices["r_peak"] for beat in result.beats], [300, 600, 1400, 1800])
        self.assertAlmostEqual(result.beats[2].timestamps_seconds["r_peak"], 2.8)
        self.assertIsNone(result.beats[1].intervals_ms["rr_interval_ms"])
        self.assertIn("No following R peak", result.beats[1].unavailable_reasons["rr_interval_ms"])
        self.assertIsNone(result.beats[1].intervals_ms["qtc_bazett_ms"])
        self.assertIn("following R peak", result.beats[1].unavailable_reasons["qtc_bazett_ms"])
        self.assertAlmostEqual(result.beats[2].intervals_ms["qtc_bazett_ms"], 540.0 / np.sqrt(0.8))
        self.assertTrue(np.isnan(signal[1000:1100]).all())

    def test_reported_gap_metadata_masks_finite_samples_without_mutating_input(self) -> None:
        signal = np.zeros(2600, dtype=np.float64)
        item = _input(
            signal=signal,
            processing_status="partial",
            missing_segments_seconds=((2.0, 2.2),),
        )
        result = delineate_lead(item)

        self.assertEqual(result.beat_count, 4)
        self.assertEqual([beat.segment_number for beat in result.beats], [1, 1, 2, 2])
        self.assertTrue(np.isfinite(signal).all())

    def test_missing_or_malformed_gap_metadata_is_handled_explicitly(self) -> None:
        no_gap_metadata = delineate_lead(
            replace(_input(), missing_segments_seconds=None)
        )
        self.assertEqual(no_gap_metadata.status, "available")
        self.assertEqual(no_gap_metadata.missing_segments_seconds, ())

        malformed = delineate_lead(
            replace(
                _input(),
                missing_segments_seconds=(None, ("bad", 2.0), (2.0, 2.0)),
            )
        )
        self.assertEqual(malformed.status, "available")
        self.assertTrue(
            any("invalid M3 missing-segment" in warning for warning in malformed.warnings)
        )
        self.assertEqual(malformed.missing_segments_seconds, ())

    def test_landmark_search_windows_touching_gap_are_withheld(self) -> None:
        signal = np.zeros(2000, dtype=np.float64)
        signal[1000:1100] = np.nan

        def edge_peaks(run, fs):
            del fs
            r_peak = 150 if run.size == 900 else 300
            return {
                "P": [r_peak - 100],
                "Q": [r_peak - 20],
                "R": [r_peak],
                "S": [r_peak + 20],
                "T": [r_peak + 150],
            }

        with patch("src.multilead_delineation.delineate_pqrst", side_effect=edge_peaks):
            result = delineate_lead(
                _input(signal=signal, processing_status="partial")
            )

        after_gap = next(beat for beat in result.beats if beat.segment_number == 2)
        self.assertIsNone(after_gap.sample_indices["p_onset"])
        self.assertIsNone(after_gap.intervals_ms["pr_interval_ms"])
        self.assertIn("P-wave search window", after_gap.unavailable_reasons["p_onset_landmark"])

    def test_j_plus_measurements_must_remain_before_t_onset(self) -> None:
        def short_st_boundaries(signal, fs, r_peaks, **kwargs):
            result = _fake_boundaries(signal, fs, r_peaks, **kwargs)
            result["t_onset"] = [int(r) + 70 for r in r_peaks]
            return result

        with patch(
            "src.multilead_delineation.delineate_boundaries",
            side_effect=short_st_boundaries,
        ):
            result = delineate_lead(_input())
        beat = result.beats[0]

        self.assertEqual(beat.measurement_statuses["st_j60_mv"], "research_estimate")
        self.assertIsNone(beat.st_measurements_mv["st_j80_mv"])
        self.assertEqual(beat.measurement_statuses["st_j80_mv"], "unavailable")
        self.assertIn("outside the identified ST segment", beat.unavailable_reasons["st_j80_mv"])

    def test_short_run_and_missing_landmarks_are_explicitly_unavailable(self) -> None:
        short = delineate_lead(_input(signal=np.zeros(300)))
        self.assertEqual(short.status, "unavailable")
        self.assertIn("shorter than", short.reason or "")

        def missing_boundaries(signal, fs, r_peaks, **kwargs):
            result = _fake_boundaries(signal, fs, r_peaks, **kwargs)
            result["p_onset"][0] = None
            result["qrs_offset"][0] = None
            result["t_onset"][0] = None
            result["t_offset"][0] = None
            return result

        with patch(
            "src.multilead_delineation.delineate_boundaries",
            side_effect=missing_boundaries,
        ):
            missing = delineate_lead(_input())
        beat = missing.beats[0]
        self.assertIsNone(beat.intervals_ms["pr_interval_ms"])
        self.assertIsNone(beat.intervals_ms["qt_interval_ms"])
        self.assertIsNone(beat.intervals_ms["qtc_bazett_ms"])
        self.assertIn("pr_interval_ms", beat.unavailable_reasons)
        self.assertIn("t_onset_landmark", beat.unavailable_reasons)

    def test_partial_wave_landmarks_are_rejected_when_pairwise_order_is_invalid(self) -> None:
        beat = _make_beat(
            lead="II",
            beat_number=1,
            segment_number=1,
            run_start=0,
            fs=500.0,
            run_length=1200,
            wave_values={
                "P": [200],
                "Q": [320],
                "R": [300],
                "S": [290],
                "T": [450],
            },
            boundaries={
                "p_onset": [210],
                "p_offset": [None],
                "qrs_onset": [260],
                "qrs_offset": [335],
                "t_onset": [470],
                "t_offset": [None],
            },
            beat_index=0,
            interval_row={},
            st_row=None,
            edge_reasons={},
            trace_confidence=0.93,
        )

        for name in (
            "p_onset",
            "p_peak",
            "q_peak",
            "s_peak",
            "t_onset",
            "t_peak",
        ):
            self.assertIsNone(beat.sample_indices[name])
            self.assertIn(f"{name}_landmark", beat.unavailable_reasons)

    def test_missing_leads_get_canonical_unavailable_rows(self) -> None:
        result = delineate_all_leads({"II": _input()})
        self.assertEqual(tuple(item.lead for item in result.leads), MODEL_LEADS)
        lead_i = result.leads[0]
        self.assertEqual(lead_i.lead, "I")
        self.assertEqual(lead_i.status, "unavailable")
        self.assertIn("did not provide a digitization record", lead_i.reason or "")
        json.dumps(delineation_as_dict(result))

    def test_mismatched_lead_identity_is_not_used_for_another_lead(self) -> None:
        result = delineate_all_leads({"I": _input(lead="II")})
        lead_i = result.leads[0]
        lead_ii = result.leads[1]

        self.assertEqual(lead_i.lead, "I")
        self.assertEqual(lead_i.status, "unavailable")
        self.assertIn("does not match canonical lead", lead_i.reason or "")
        self.assertEqual(lead_ii.lead, "II")
        self.assertIn("did not provide a digitization record", lead_ii.reason or "")


if __name__ == "__main__":
    unittest.main()
