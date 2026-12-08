"""Helpers for producing strict JSON-compatible research reports."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
import json
import math
from typing import Any

import numpy as np
import pandas as pd


def _json_safe(value: Any) -> Any:
    """Recursively convert report values to strict JSON-compatible values."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        sanitized = {}
        for key, item in value.items():
            safe_key = _json_safe(key)
            if not isinstance(safe_key, (str, int, float, bool, type(None))):
                safe_key = str(safe_key)
            sanitized[safe_key] = _json_safe(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


def serialize_research_report(report: Any) -> bytes:
    """Serialize a report with strict JSON and nulls for missing numeric values."""
    return json.dumps(
        _json_safe(report),
        indent=2,
        allow_nan=False,
        default=str,
    ).encode("utf-8")
