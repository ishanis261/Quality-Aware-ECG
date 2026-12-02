"""Independent tests for the rule-based Stage 5 reliability scoring.

Simulated inputs are written only to a temporary directory. The report file
created by this script is separate from the original quality and Stage 4 CSVs.
"""

from __future__ import annotations

import hashlib
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src import reliability

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = PROCESSED_DIR / "00001_hr_reliability_validation.txt"
SOURCE_CSV_PATHS = (
    reliability.QUALITY_REPORT_PATH,
    reliability.INTERVALS_PATH,
    reliability.FEATURE_DATASET_PATH,
    PROCESSED_DIR / "00001_hr_features.csv",
    PROCESSED_DIR / "00001_hr_frequency_features.csv",
    PROCESSED_DIR / "00001_hr_interval_summary.csv",
    PROCESSED_DIR / "00001_hr_waveform_delineation.csv",
)


class Validation:
    """Collect test outcomes for both terminal output and a text report."""

    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def check(self, name: str, passed: bool, detail: str) -> None:
        self.results.append((name, bool(passed), detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    def run(self, name: str, test: Callable[[], tuple[bool, str]]) -> None:
        try:
            passed, detail = test()
        except Exception as exc:  # Keep later independent checks running.
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        self.check(name, passed, detail)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_source_csvs() -> dict[Path, str]:
    return {path: _sha256(path) for path in SOURCE_CSV_PATHS if path.is_file()}


def _load_actual_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(reliability.QUALITY_REPORT_PATH),
        pd.read_csv(reliability.LEAD_OUTPUT_PATH),
        pd.read_csv(reliability.FEATURE_OUTPUT_PATH),
        pd.read_csv(reliability.RECORD_OUTPUT_PATH),
    )


def _build_temporary_case(
    temporary_directory: Path,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Write and reload minimal synthetic Stage 4 inputs under a temp folder."""
    quality_path = temporary_directory / "synthetic_quality.csv"
    feature_path = temporary_directory / "synthetic_features.csv"
    interval_path = temporary_directory / "synthetic_intervals.csv"

    pd.DataFrame(
        {
            "lead": ["I", "II"],
            "quality_score": [0.4, 0.8],
        }
    ).to_csv(quality_path, index=False)
    synthetic_quality = pd.read_csv(quality_path)
    synthetic_leads = reliability.build_lead_reliability(synthetic_quality)
    quality_scores = dict(
        zip(
            synthetic_leads["lead"].astype(str),
            synthetic_leads["normalized_lead_reliability_score"].astype(float),
        )
    )

    record: dict[str, object] = {
        "record_id": "synthetic_record",
        "hrv_status": "available",
        "mean_rr_interval_ms": 900.0,
        "sdnn_ms": 10.0,
        "rmssd_ms": np.nan,
        "pnn50_percent": 5.0,
        "heart_rate_bpm": 66.7,
    }
    for lead in quality_scores:
        for feature in reliability.AMPLITUDE_FEATURES:
            record[f"lead_{lead}_{feature}"] = 1.0
        for feature in reliability.FREQUENCY_FEATURES:
            record[f"lead_{lead}_{feature}"] = 1.0
        record[f"lead_{lead}_spectral_status"] = "available"

    # Exercise both an explicit NaN and a non-numeric feature value.
    record["lead_I_mean_amplitude_mv"] = np.nan
    record["lead_I_dominant_frequency_hz"] = "not-a-number"
    record["lead_II_minimum_amplitude_mv"] = pd.NA
    pd.DataFrame([record]).to_csv(feature_path, index=False)
    synthetic_features = pd.read_csv(feature_path)

    interval_rows = [
        {
            "lead": "II",
            "beat_number": 1,
            "beat_status": "complete",
            "rr_interval_ms": 900.0,
            "rr_status": "available",
            "pr_interval_ms": 120.0,
            "pr_status": "suspicious_test_case",
            "pr_confidence": "low",
            "qrs_duration_ms": 90.0,
            "qrs_status": "valid",
            "qrs_confidence": "high",
            "qt_interval_ms": 400.0,
            "qt_status": "valid",
            "qt_confidence": "high",
            "qt_low_confidence": False,
            "p_wave_r_match_status": "matched_to_r_peak",
            "qrs_r_match_status": "confirmed_same_r_peak",
        },
        {
            "lead": "II",
            "beat_number": 2,
            "beat_status": "incomplete_boundaries",
            "rr_interval_ms": 920.0,
            "rr_status": "available",
            "pr_interval_ms": np.nan,
            "pr_status": "missing_boundary",
            "pr_confidence": "unavailable",
            "qrs_duration_ms": np.nan,
            "qrs_status": "missing_boundary",
            "qrs_confidence": "unavailable",
            "qt_interval_ms": np.nan,
            "qt_status": "missing_boundary",
            "qt_confidence": "unavailable",
            "qt_low_confidence": False,
            "p_wave_r_match_status": "no_matched_p_peak",
            "qrs_r_match_status": "missing_qrs_boundary",
        },
    ]
    pd.DataFrame(interval_rows).to_csv(interval_path, index=False)
    synthetic_intervals = pd.read_csv(interval_path)
    return synthetic_features, quality_scores, synthetic_intervals


def _real_lead_monotonicity(
    quality: pd.DataFrame,
    leads: pd.DataFrame,
) -> tuple[bool, str]:
    original_by_lead = quality.set_index("lead")["quality_score"]
    reliability_by_lead = leads.set_index("lead")[
        "normalized_lead_reliability_score"
    ]
    common = original_by_lead.index.intersection(reliability_by_lead.index)
    q = original_by_lead.loc[common].to_numpy(dtype=float)
    r = reliability_by_lead.loc[common].to_numpy(dtype=float)
    monotonic = all(
        q[left] <= q[right] and r[left] <= r[right]
        for left in range(len(q))
        for right in range(len(q))
        if q[left] < q[right]
    )
    preserved = np.array_equal(
        q,
        leads.set_index("lead").loc[common, "original_quality_score"].to_numpy(
            dtype=float
        ),
    )
    return bool(monotonic and preserved), f"checked {len(common)} source leads"


def _real_unavailable(
    features: pd.DataFrame,
) -> tuple[bool, str]:
    unavailable = features["availability_status"].eq("unavailable")
    passed = (
        unavailable.any()
        and features.loc[unavailable, "measurement_value"].isna().all()
        and features.loc[unavailable, "feature_reliability_score"].eq(0.0).all()
    )
    return bool(passed), f"{int(unavailable.sum())} unavailable rows"


def _real_suspicious_penalty(features: pd.DataFrame) -> tuple[bool, str]:
    suspicious = features.loc[
        features["availability_status"].eq("suspicious")
    ]
    expected = (
        suspicious["lead_reliability_score"].to_numpy(dtype=float)
        * reliability.SUSPICIOUS_RELIABILITY_FACTOR
    )
    actual = suspicious["feature_reliability_score"].to_numpy(dtype=float)
    # Reliability CSVs are exported with eight significant digits.
    passed = (
        len(suspicious) > 0
        and suspicious["measurement_value"].notna().all()
        and np.allclose(actual, expected, rtol=0.0, atol=1e-8)
        and suspicious["source_status"]
        .astype(str)
        .str.contains("suspicious|invalid", case=False, regex=True)
        .all()
    )
    return bool(passed), f"{len(suspicious)} suspicious rows checked against 25% rule"


def _real_incomplete_penalty(features: pd.DataFrame) -> tuple[bool, str]:
    incomplete_available = features.loc[
        features["feature_group"].eq("interval_features")
        & features["beat_status"].astype(str).str.lower().ne("complete")
        & features["availability_status"].eq("available")
    ]
    expected = (
        incomplete_available["lead_reliability_score"].to_numpy(dtype=float)
        * reliability.INCOMPLETE_BEAT_RELIABILITY_FACTOR
    )
    actual = incomplete_available["feature_reliability_score"].to_numpy(dtype=float)
    passed = len(incomplete_available) > 0 and np.allclose(
        actual, expected, rtol=0.0, atol=1e-8
    )
    return bool(passed), (
        f"{len(incomplete_available)} available incomplete-beat rows checked "
        "against 80% rule"
    )


def _real_aggregation(
    leads: pd.DataFrame,
    features: pd.DataFrame,
    records: pd.DataFrame,
) -> tuple[bool, str]:
    top_level_sum = (
        reliability.RECORD_LEAD_WEIGHT + reliability.RECORD_FEATURE_WEIGHT
    )
    group_sum = sum(reliability.FEATURE_GROUP_WEIGHTS.values())
    means = {
        group: float(
            features.loc[
                features["feature_group"].eq(group),
                "feature_reliability_score",
            ].mean()
        )
        for group in reliability.FEATURE_GROUP_WEIGHTS
    }
    expected_feature_score = sum(
        reliability.FEATURE_GROUP_WEIGHTS[group] * means[group]
        for group in reliability.FEATURE_GROUP_WEIGHTS
    )
    expected_record_score = (
        reliability.RECORD_LEAD_WEIGHT
        * float(leads["normalized_lead_reliability_score"].mean())
        + reliability.RECORD_FEATURE_WEIGHT * expected_feature_score
    )
    actual = float(records.loc[0, "record_reliability_score"])
    passed = (
        np.isclose(top_level_sum, 1.0)
        and np.isclose(group_sum, 1.0)
        and np.isclose(actual, expected_record_score, rtol=0.0, atol=1e-8)
        and 0.0 <= actual <= 1.0
    )
    return bool(passed), (
        f"top-level={top_level_sum:.2f}, feature groups={group_sum:.2f}, "
        f"record score={actual:.4f}"
    )


def _synthetic_cases(temporary_directory: Path) -> dict[str, tuple[bool, str]]:
    features_source, quality_scores, intervals = _build_temporary_case(
        temporary_directory
    )
    quality = pd.read_csv(temporary_directory / "synthetic_quality.csv")
    leads = reliability.build_lead_reliability(quality)
    features = reliability.build_feature_reliability(
        quality_scores,
        features_source,
        intervals,
    )
    records = reliability.build_record_reliability(
        "synthetic_record",
        leads,
        features,
    )

    def find_row(
        group: str,
        name: str,
        *,
        lead: str | None = None,
        beat: int | None = None,
    ) -> pd.Series:
        selected = features.loc[
            features["feature_group"].eq(group)
            & features["feature_name"].eq(name)
        ]
        if lead is not None:
            selected = selected.loc[selected["lead"].eq(lead)]
        if beat is not None:
            selected = selected.loc[selected["beat_number"].eq(beat)]
        if len(selected) != 1:
            raise AssertionError(
                f"Expected one synthetic {group}/{name} row; found {len(selected)}."
            )
        return selected.iloc[0]

    missing_rows = [
        find_row("per_lead_features", "mean_amplitude_mv", lead="I"),
        find_row("per_lead_features", "dominant_frequency_hz", lead="I"),
        find_row("per_lead_features", "minimum_amplitude_mv", lead="II"),
        find_row("hrv_features", "rmssd_ms"),
    ]
    missing_passed = all(
        row["availability_status"] == "unavailable"
        and pd.isna(row["measurement_value"])
        and row["feature_reliability_score"] == 0.0
        for row in missing_rows
    )

    suspicious_row = find_row(
        "interval_features", "pr_interval_ms", beat=1
    )
    suspicious_passed = (
        suspicious_row["availability_status"] == "suspicious"
        and np.isclose(
            suspicious_row["feature_reliability_score"],
            0.8 * reliability.SUSPICIOUS_RELIABILITY_FACTOR,
        )
        and suspicious_row["source_status"] == "suspicious_test_case"
    )

    incomplete_row = find_row(
        "interval_features", "rr_interval_ms", beat=2
    )
    incomplete_passed = (
        incomplete_row["availability_status"] == "available"
        and np.isclose(
            incomplete_row["feature_reliability_score"],
            0.8 * reliability.INCOMPLETE_BEAT_RELIABILITY_FACTOR,
        )
        and incomplete_row["beat_status"] == "incomplete_boundaries"
    )

    quality_invalid_rejected = False
    try:
        reliability.build_lead_reliability(
            pd.DataFrame({"lead": ["I"], "quality_score": ["invalid"]})
        )
    except ValueError:
        quality_invalid_rejected = True

    empty_group_rejected = False
    try:
        reliability._group_mean(
            pd.DataFrame(
                columns=["feature_group", "feature_reliability_score"]
            ),
            "empty_group",
        )
    except ValueError as exc:
        empty_group_rejected = "No reliability rows" in str(exc)

    empty_record_group_rejected = False
    try:
        reliability.build_record_reliability(
            "synthetic_record",
            leads,
            features.loc[features["feature_group"].ne("interval_features")],
        )
    except ValueError as exc:
        empty_record_group_rejected = "No reliability rows" in str(exc)

    return {
        "Temporary missing and invalid measurements": (
            bool(missing_passed),
            f"{len(missing_rows)} missing/malformed cases stayed unavailable with score 0",
        ),
        "Temporary suspicious measurement penalty": (
            bool(suspicious_passed),
            "synthetic suspicious PR remains flagged and receives 25% factor",
        ),
        "Temporary incomplete-beat penalty": (
            bool(incomplete_passed),
            "synthetic available RR receives 80% factor on incomplete beat",
        ),
        "Invalid quality input rejected safely": (
            quality_invalid_rejected,
            "non-numeric lead quality raises an explicit ValueError",
        ),
        "Empty feature groups rejected safely": (
            bool(empty_group_rejected and empty_record_group_rejected),
            "empty group is rejected instead of silently scoring as zero or NaN",
        ),
        "Synthetic record aggregation bounded": (
            bool(
                0.0
                <= float(records.loc[0, "record_reliability_score"])
                <= 1.0
            ),
            f"synthetic record score={records.loc[0, 'record_reliability_score']:.4f}",
        ),
    }


def _write_report(validation: Validation, source_unchanged: bool) -> None:
    passed_count = sum(passed for _, passed, _ in validation.results)
    failed_count = len(validation.results) - passed_count
    lines = [
        "Independent Stage 5 Reliability Validation",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "Validation checks:",
    ]
    lines.extend(
        f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}"
        for name, passed, detail in validation.results
    )
    lines.extend(
        [
            "",
            f"Result: {'PASS' if failed_count == 0 else 'FAIL'}",
            f"Checks passed: {passed_count}; failed: {failed_count}",
            f"Original quality and Stage 4 CSVs unchanged: {source_unchanged}",
            "",
            "No ML or cardiac abnormality classification was run.",
        ]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("=== Independent Reliability Validation ===")
    validation = Validation()
    missing_sources = [str(path) for path in SOURCE_CSV_PATHS if not path.is_file()]
    source_hashes = _snapshot_source_csvs()

    if missing_sources:
        validation.check(
            "Original quality and Stage 4 CSVs available",
            False,
            "missing: " + ", ".join(missing_sources),
        )
    else:
        validation.check(
            "Original quality and Stage 4 CSVs available",
            True,
            f"{len(source_hashes)} source CSV files identified",
        )

    try:
        quality, lead_scores, feature_scores, record_scores = _load_actual_outputs()
        validation.run(
            "Better lead quality yields equal or higher reliability",
            lambda: _real_lead_monotonicity(quality, lead_scores),
        )
        validation.run(
            "Unavailable measurements score zero and stay unavailable",
            lambda: _real_unavailable(feature_scores),
        )
        validation.run(
            "Suspicious measurements receive the configured 25% penalty",
            lambda: _real_suspicious_penalty(feature_scores),
        )
        validation.run(
            "Incomplete-beat measurements receive the additional 20% penalty",
            lambda: _real_incomplete_penalty(feature_scores),
        )
        validation.run(
            "Aggregation weights sum to one and match the output",
            lambda: _real_aggregation(
                lead_scores,
                feature_scores,
                record_scores,
            ),
        )
        validation.check(
            "Record reliability remains within [0, 1]",
            bool(
                len(record_scores) == 1
                and np.isfinite(
                    float(record_scores.loc[0, "record_reliability_score"])
                )
                and 0.0
                <= float(record_scores.loc[0, "record_reliability_score"])
                <= 1.0
            ),
            (
                f"record score={float(record_scores.loc[0, 'record_reliability_score']):.4f}"
                if len(record_scores) == 1
                else f"expected one record row, found {len(record_scores)}"
            ),
        )
    except (FileNotFoundError, ValueError, KeyError, IndexError) as exc:
        validation.check(
            "Existing reliability outputs load",
            False,
            f"{type(exc).__name__}: {exc}",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="ecg_reliability_validation_") as folder:
            simulated = _synthetic_cases(Path(folder))
        for name, (passed, detail) in simulated.items():
            validation.check(name, passed, detail)
    except Exception as exc:
        validation.check(
            "Temporary simulated reliability cases",
            False,
            f"{type(exc).__name__}: {exc}",
        )

    after_hashes = _snapshot_source_csvs()
    source_unchanged = source_hashes == after_hashes and not missing_sources
    validation.check(
        "Original quality and Stage 4 CSV files unchanged",
        source_unchanged,
        (
            f"{len(source_hashes)} source CSV SHA-256 hashes unchanged"
            if source_unchanged
            else "one or more source files are missing or changed"
        ),
    )

    passed_count = sum(passed for _, passed, _ in validation.results)
    failed_count = len(validation.results) - passed_count
    _write_report(validation, source_unchanged)
    print(f"\nValidation result: {'PASS' if failed_count == 0 else 'FAIL'}")
    print(f"Checks passed: {passed_count}; failed: {failed_count}")
    print(f"Report: {REPORT_PATH}")

    if failed_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
