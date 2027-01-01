"""Regression checks for beat-wise ECG delineation matching and QT correction."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from src.interval_extraction import calculate_per_beat_intervals, delineate_boundaries


def test_sparse_markers_match_their_r_peak_and_prominence_fills_missing_beat():
    dwt = {
        "ECG_P_Onsets": [50, 450],
        "ECG_R_Onsets": [80, 480],
        "ECG_R_Offsets": [120, 320, 520],
        "ECG_T_Offsets": [180, 380, 580],
    }
    prominence = {
        "ECG_P_Onsets": [],
        "ECG_R_Onsets": [80, 280, 480],
        "ECG_R_Offsets": [],
        "ECG_T_Offsets": [],
    }

    with patch(
        "src.interval_extraction.nk.ecg_delineate",
        side_effect=[(None, dwt), (None, prominence)],
    ):
        boundaries = delineate_boundaries(
            np.zeros(700, dtype=float), 500.0, np.array([100, 300, 500])
        )

    assert boundaries["p_onset"] == [50, None, 450]
    assert boundaries["qrs_onset"] == [80, 280, 480]


def test_p_offset_and_t_onset_boundaries_are_aligned_to_r_peaks():
    delineation = {
        "ECG_P_Onsets": [50, 250],
        "ECG_P_Offsets": [80, 280],
        "ECG_R_Onsets": [80, 280],
        "ECG_R_Offsets": [120, 320],
        "ECG_T_Onsets": [140, 340],
        "ECG_T_Offsets": [180, 380],
    }
    with patch(
        "src.interval_extraction.nk.ecg_delineate",
        side_effect=[(None, delineation), (None, {})],
    ):
        boundaries = delineate_boundaries(
            np.zeros(500, dtype=float), 500.0, np.array([100, 300])
        )

    assert boundaries["p_offset"] == [80, 280]
    assert boundaries["t_onset"] == [140, 340]


def test_m4_can_leave_missing_dwt_boundaries_unavailable_without_fallback():
    dwt = {"ECG_R_Onsets": [], "ECG_R_Offsets": [], "ECG_T_Offsets": []}
    prominence = {
        "ECG_R_Onsets": [80],
        "ECG_R_Offsets": [120],
        "ECG_T_Offsets": [180],
    }
    with patch(
        "src.interval_extraction.nk.ecg_delineate",
        side_effect=[(None, dwt), (None, prominence)],
    ) as delineate:
        boundaries = delineate_boundaries(
            np.zeros(250, dtype=float),
            500.0,
            np.array([100]),
            allow_prominence_fallback=False,
        )

    assert boundaries["qrs_onset"] == [None]
    assert boundaries["qrs_offset"] == [None]
    assert boundaries["t_offset"] == [None]
    assert delineate.call_count == 1


def test_fridericia_qtc_is_calculated_from_valid_qt_and_following_rr():
    r_peaks = np.array([500, 1250])
    boundaries = {
        "p_onset": [400, 900],
        "qrs_onset": [480, 980],
        "qrs_offset": [520, 1020],
        "t_offset": [650, 1150],
    }

    intervals = calculate_per_beat_intervals(r_peaks, boundaries, 500.0)

    assert np.isclose(intervals.loc[0, "qt_interval_ms"], 340.0)
    assert np.isclose(intervals.loc[0, "qtc_bazett_ms"], 340.0 / np.sqrt(1.5))
    assert np.isclose(intervals.loc[0, "qtc_fridericia_ms"], 340.0 / np.cbrt(1.5))
    assert np.isnan(intervals.loc[1, "qtc_fridericia_ms"])
