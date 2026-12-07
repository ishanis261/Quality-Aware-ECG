"""Tests for strict JSON sanitization of research report values."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import json
import unittest

import numpy as np
import pandas as pd

from ui.report_serialization import _json_safe


class ReportSerializationTests(unittest.TestCase):
    def test_nested_non_finite_python_floats_become_null(self) -> None:
        sanitized = _json_safe(
            {
                "nested": [
                    {"missing": float("nan")},
                    {"positive_infinity": float("inf")},
                    {"negative_infinity": float("-inf")},
                ]
            }
        )

        self.assertEqual(
            sanitized,
            {
                "nested": [
                    {"missing": None},
                    {"positive_infinity": None},
                    {"negative_infinity": None},
                ]
            },
        )

    def test_numpy_scalars_and_arrays_are_recursively_converted(self) -> None:
        sanitized = _json_safe(
            {
                "float_nan": np.float32(np.nan),
                "positive_infinity": np.float32(np.inf),
                "negative_infinity": np.float64(-np.inf),
                "finite_float": np.float64(1.25),
                "integer": np.int64(7),
                "boolean": np.bool_(True),
                "array": np.array([np.nan, 2.5, 3], dtype=object),
                "tuple": (np.int32(4), np.nan),
            }
        )

        self.assertEqual(sanitized["float_nan"], None)
        self.assertIsNone(sanitized["positive_infinity"])
        self.assertIsNone(sanitized["negative_infinity"])
        self.assertEqual(sanitized["finite_float"], 1.25)
        self.assertIs(type(sanitized["finite_float"]), float)
        self.assertEqual(sanitized["integer"], 7)
        self.assertIs(type(sanitized["integer"]), int)
        self.assertIs(sanitized["boolean"], True)
        self.assertEqual(sanitized["array"], [None, 2.5, 3])
        self.assertEqual(sanitized["tuple"], [4, None])

    def test_pandas_missing_values_and_supported_dates_are_converted(self) -> None:
        sanitized = _json_safe(
            {
                "pd_na": pd.NA,
                "pd_nat": pd.NaT,
                "timestamp": pd.Timestamp("2025-01-02T03:04:05"),
                "date": date(2025, 1, 2),
                "datetime": datetime(2025, 1, 2, 3, 4, 5),
                "time": time(3, 4, 5),
                "timedelta": timedelta(seconds=2),
                "pandas_timedelta": pd.Timedelta(seconds=2),
            }
        )

        self.assertIsNone(sanitized["pd_na"])
        self.assertIsNone(sanitized["pd_nat"])
        self.assertEqual(sanitized["timestamp"], "2025-01-02T03:04:05")
        self.assertEqual(sanitized["date"], "2025-01-02")
        self.assertEqual(sanitized["datetime"], "2025-01-02T03:04:05")
        self.assertEqual(sanitized["time"], "03:04:05")
        self.assertEqual(sanitized["timedelta"], "0:00:02")
        self.assertEqual(sanitized["pandas_timedelta"], "0 days 00:00:02")

    def test_valid_numerical_values_are_preserved(self) -> None:
        values = {
            "integer": 3,
            "float": 0.125,
            "zero": 0.0,
            "boolean": False,
            "text": "valid",
        }

        self.assertEqual(_json_safe(values), values)

    def test_nested_report_serializes_with_nan_disallowed(self) -> None:
        report = {
            "record": {"metadata": {"height": np.nan}},
            "summary_features": {"qtc_bazett_ms": None},
            "interval_measurements": [
                {"lead": "I", "pr_interval_ms": np.float64(np.nan)}
            ],
        }

        serialized = json.dumps(_json_safe(report), allow_nan=False)
        exported = json.loads(serialized)

        self.assertIsNone(exported["record"]["metadata"]["height"])
        self.assertIsNone(exported["interval_measurements"][0]["pr_interval_ms"])


if __name__ == "__main__":
    unittest.main()
