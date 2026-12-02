
"""Rule-based ECG reliability scores for the existing Stage 4 outputs.

These scores describe signal and measurement reliability only. They are not
clinical assessments and do not classify cardiac abnormalities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUALITY_REPORT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_quality_report.csv"
)
INTERVALS_PATH = PROJECT_ROOT / "data" / "processed" / "00001_hr_intervals.csv"
FEATURE_DATASET_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_complete_feature_dataset.csv"
)
LEAD_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_lead_reliability.csv"
)
FEATURE_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_feature_reliability.csv"
)
RECORD_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "00001_hr_record_reliability.csv"
)
PLOT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "plots" / "lead_reliability_scores.png"

AMPLITUDE_FEATURES = (
    "mean_amplitude_mv",
    "standard_deviation_mv",
    "minimum_amplitude_mv",
    "maximum_amplitude_mv",
    "rms_amplitude_mv",
)
FREQUENCY_FEATURES = (
    "dominant_frequency_hz",
    "spectral_entropy_normalized",
    "total_spectral_power_mv2",
    "power_frequency_range_low_hz",
    "power_frequency_range_high_hz",
    "psd_frequency_resolution_hz",
    "psd_nperseg_samples",
)
HRV_FEATURES = (
    "mean_rr_interval_ms",
    "sdnn_ms",
    "rmssd_ms",
    "pnn50_percent",
    "heart_rate_bpm",
)
INTERVAL_FEATURES = (
    ("rr_interval_ms", "rr_interval_ms", "rr_status", None),
    ("pr_interval_ms", "pr_interval_ms", "pr_status", "pr_confidence"),
    ("qrs_duration_ms", "qrs_duration_ms", "qrs_status", "qrs_confidence"),
    ("qt_interval_ms", "qt_interval_ms", "qt_status", "qt_confidence"),
)

# Fixed weights keep missing measurements in the score denominator.
RECORD_LEAD_WEIGHT = 0.30
RECORD_FEATURE_WEIGHT = 0.70
FEATURE_GROUP_WEIGHTS = {
    "per_lead_features": 0.40,
    "hrv_features": 0.20,
    "interval_features": 0.40,
}
SUSPICIOUS_RELIABILITY_FACTOR = 0.25
INCOMPLETE_BEAT_RELIABILITY_FACTOR = 0.80


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    return pd.read_csv(path)


def _number(value: Any) -> float:
    """Convert CSV values to floats; malformed or missing data remain NaN."""
    converted = pd.to_numeric(value, errors="coerce")
    return float(converted) if converted is not None else float("nan")


def build_lead_reliability(quality_report: pd.DataFrame) -> pd.DataFrame:
    """Preserve the source score and expose it as normalized lead reliability.

    The quality assessment already maps SNR to [0, 1]. Identity normalization
    avoids re-ranking leads or changing the meaning of the original score.
    """
    required = {"lead", "quality_score"}
    missing = required.difference(quality_report.columns)
    if missing:
        raise ValueError(f"Quality report is missing columns: {', '.join(sorted(missing))}")

    report = quality_report.copy()
    report["quality_score"] = pd.to_numeric(report["quality_score"], errors="coerce")
    scores = report["quality_score"].to_numpy(dtype=float)
    if (
        report["lead"].isna().any()
        or report["lead"].duplicated().any()
        or not np.isfinite(scores).all()
        or not report["quality_score"].between(0.0, 1.0).all()
    ):
        raise ValueError("Quality report must have unique leads and finite 0-1 scores.")

    report = report.rename(columns={"quality_score": "original_quality_score"})
    report["normalized_lead_reliability_score"] = report["original_quality_score"]
    report["normalization_method"] = "identity; source quality_score already in [0, 1]"
    return report


def _feature_row(
    *,
    record_id: str,
    feature_name: str,
    feature_group: str,
    lead: str | None,
    lead_reliability: float | None,
    value: float,
    source_status: str,
    confidence_flag: str = "",
    beat_number: int | None = None,
    beat_status: str = "",
    matching_status: str = "",
    reliability_note: str = "",
    incomplete_beat: bool = False,
) -> dict[str, Any]:
    """Apply availability, confidence, matching and beat-completeness rules."""
    status_text = str(source_status).strip().lower()
    confidence_text = str(confidence_flag).strip().lower()
    matching_text = str(matching_status).strip().lower()
    is_suspicious = "suspicious" in status_text or "invalid" in status_text
    if confidence_text == "low":
        is_suspicious = True

    if is_suspicious and np.isfinite(value):
        availability_status = "suspicious"
    elif status_text in {"valid", "available"} and np.isfinite(value):
        availability_status = "available"
    else:
        availability_status = "unavailable"

    # Measurements without the expected same-beat link are not treated as
    # available even if a numeric value is present in the input CSV.
    if matching_text and matching_text not in {
        "matched_to_r_peak",
        "confirmed_same_r_peak",
    }:
        availability_status = "unavailable"

    score = 0.0
    if availability_status != "unavailable" and lead_reliability is not None:
        score = float(lead_reliability)
        if availability_status == "suspicious":
            score *= SUSPICIOUS_RELIABILITY_FACTOR
        if incomplete_beat:
            score *= INCOMPLETE_BEAT_RELIABILITY_FACTOR

    if availability_status == "unavailable":
        score = 0.0
        reliability_note = reliability_note or "measurement or required boundary unavailable"
    elif availability_status == "suspicious":
        reliability_note = reliability_note or (
            f"suspicious measurement; multiplied by {SUSPICIOUS_RELIABILITY_FACTOR:g}"
        )
    elif incomplete_beat:
        reliability_note = reliability_note or (
            "incomplete beat; multiplied by "
            f"{INCOMPLETE_BEAT_RELIABILITY_FACTOR:g}"
        )
    else:
        reliability_note = reliability_note or "lead reliability applied"

    return {
        "record_id": record_id,
        "feature_group": feature_group,
        "feature_name": feature_name,
        "lead": lead or "",
        "beat_number": beat_number if beat_number is not None else "",
        "measurement_value": value if np.isfinite(value) else np.nan,
        "source_status": str(source_status),
        "availability_status": availability_status,
        "confidence_flag": str(confidence_flag),
        "beat_status": str(beat_status),
        "matching_status": str(matching_status),
        "lead_reliability_score": (
            float(lead_reliability) if lead_reliability is not None else np.nan
        ),
        "feature_reliability_score": float(np.clip(score, 0.0, 1.0)),
        "reliability_note": reliability_note,
    }


def _row_value(record: pd.Series, column: str) -> float:
    if column not in record.index:
        return float("nan")
    return _number(record[column])


def build_feature_reliability(
    quality_scores: dict[str, float],
    feature_dataset: pd.DataFrame,
    intervals: pd.DataFrame,
) -> pd.DataFrame:
    """Score lead, HRV and per-beat features from saved outputs only."""
    if len(feature_dataset) != 1:
        raise ValueError(
            "The consolidated Stage 4 dataset must contain exactly one record row."
        )
    record = feature_dataset.iloc[0]
    if "record_id" not in record.index:
        raise ValueError("Stage 4 feature dataset is missing record_id.")
    record_id = str(record["record_id"])
    rows: list[dict[str, Any]] = []

    # Five amplitude and seven spectral features per lead come from Stage 4.
    # Missing values remain NaN and are assigned an explicit unavailable status.
    for lead, lead_score in quality_scores.items():
        for feature_name in AMPLITUDE_FEATURES:
            value = _row_value(record, f"lead_{lead}_{feature_name}")
            rows.append(
                _feature_row(
                    record_id=record_id,
                    feature_name=feature_name,
                    feature_group="per_lead_features",
                    lead=lead,
                    lead_reliability=lead_score,
                    value=value,
                    source_status="available" if np.isfinite(value) else "unavailable",
                )
            )

        spectral_status = str(record.get(f"lead_{lead}_spectral_status", "unavailable"))
        for feature_name in FREQUENCY_FEATURES:
            value = _row_value(record, f"lead_{lead}_{feature_name}")
            source_status = (
                "available"
                if spectral_status.strip().lower() == "available"
                and np.isfinite(value)
                else "unavailable"
            )
            rows.append(
                _feature_row(
                    record_id=record_id,
                    feature_name=feature_name,
                    feature_group="per_lead_features",
                    lead=lead,
                    lead_reliability=lead_score,
                    value=value,
                    source_status=source_status,
                    reliability_note=(
                        f"spectral source status: {spectral_status}"
                        if source_status == "unavailable"
                        else ""
                    ),
                )
            )

    # HRV features are based on the saved, validated lead-II beat series.
    hrv_status = str(record.get("hrv_status", "unavailable"))
    lead_ii_score = quality_scores.get("II")
    if lead_ii_score is None:
        raise ValueError("Lead II quality score is required for HRV feature reliability.")
    for feature_name in HRV_FEATURES:
        value = _row_value(record, feature_name)
        rows.append(
            _feature_row(
                record_id=record_id,
                feature_name=feature_name,
                feature_group="hrv_features",
                lead="II",
                lead_reliability=lead_ii_score,
                value=value,
                source_status=hrv_status,
                reliability_note=(
                    "exploratory HRV from a 10-second record; not clinically validated"
                ),
            )
        )

    # Reuse the saved interval statuses, confidence flags and beat matches.
    required_columns = {
        "beat_number",
        "beat_status",
        "lead",
        "p_wave_r_match_status",
        "qrs_r_match_status",
    }
    for _feature_name, value_column, status_column, confidence_column in INTERVAL_FEATURES:
        required_columns.update((value_column, status_column))
        if confidence_column:
            required_columns.add(confidence_column)
    if "qt_low_confidence" in intervals.columns:
        required_columns.add("qt_low_confidence")
    missing_columns = required_columns.difference(intervals.columns)
    if missing_columns:
        raise ValueError(
            f"Interval report is missing columns: {', '.join(sorted(missing_columns))}"
        )

    for _, interval in intervals.iterrows():
        lead = str(interval["lead"])
        lead_score = quality_scores.get(lead)
        if lead_score is None:
            raise ValueError(f"No lead quality score found for interval lead {lead!r}.")
        beat_number = int(interval["beat_number"])
        beat_status = str(interval["beat_status"])
        incomplete = beat_status.strip().lower() != "complete"
        for feature_name, value_column, status_column, confidence_column in INTERVAL_FEATURES:
            source_status = str(interval[status_column])
            confidence = str(interval[confidence_column]) if confidence_column else ""
            if (
                feature_name == "qt_interval_ms"
                and bool(interval.get("qt_low_confidence", False))
            ):
                confidence = "low"

            matching_status = ""
            if feature_name == "pr_interval_ms":
                matching_status = str(interval["p_wave_r_match_status"])
            elif feature_name in {"qrs_duration_ms", "qt_interval_ms"}:
                matching_status = str(interval["qrs_r_match_status"])

            rows.append(
                _feature_row(
                    record_id=record_id,
                    feature_name=feature_name,
                    feature_group="interval_features",
                    lead=lead,
                    lead_reliability=lead_score,
                    value=_number(interval[value_column]),
                    source_status=source_status,
                    confidence_flag=confidence,
                    beat_number=beat_number,
                    beat_status=beat_status,
                    matching_status=matching_status,
                    incomplete_beat=incomplete,
                )
            )

    return pd.DataFrame(rows)


def _group_mean(features: pd.DataFrame, group: str) -> float:
    """Average every expected row, including zeros for unavailable measurements."""
    values = features.loc[
        features["feature_group"] == group, "feature_reliability_score"
    ].to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError(f"No reliability rows found for feature group {group!r}.")
    return float(np.mean(values))


def build_record_reliability(
    record_id: str,
    lead_reliability: pd.DataFrame,
    feature_reliability: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate lead and feature scores using fixed, documented weights."""
    lead_mean = float(lead_reliability["normalized_lead_reliability_score"].mean())
    group_means = {
        group: _group_mean(feature_reliability, group)
        for group in FEATURE_GROUP_WEIGHTS
    }
    feature_mean = sum(
        FEATURE_GROUP_WEIGHTS[group] * group_means[group]
        for group in FEATURE_GROUP_WEIGHTS
    )
    record_score = (
        RECORD_LEAD_WEIGHT * lead_mean + RECORD_FEATURE_WEIGHT * feature_mean
    )
    status_counts = (
        feature_reliability["availability_status"]
        .value_counts()
        .reindex(["available", "suspicious", "unavailable"], fill_value=0)
    )

    return pd.DataFrame(
        [
            {
                "record_id": record_id,
                "record_reliability_score": record_score,
                "mean_lead_reliability_score": lead_mean,
                "lead_component_weight": RECORD_LEAD_WEIGHT,
                "feature_component_score": feature_mean,
                "feature_component_weight": RECORD_FEATURE_WEIGHT,
                "per_lead_feature_mean": group_means["per_lead_features"],
                "per_lead_feature_weight_within_features": FEATURE_GROUP_WEIGHTS[
                    "per_lead_features"
                ],
                "hrv_feature_mean": group_means["hrv_features"],
                "hrv_feature_weight_within_features": FEATURE_GROUP_WEIGHTS[
                    "hrv_features"
                ],
                "interval_feature_mean": group_means["interval_features"],
                "interval_feature_weight_within_features": FEATURE_GROUP_WEIGHTS[
                    "interval_features"
                ],
                "expected_feature_count": int(len(feature_reliability)),
                "available_feature_count": int(status_counts["available"]),
                "suspicious_feature_count": int(status_counts["suspicious"]),
                "unavailable_feature_count": int(status_counts["unavailable"]),
                "aggregation_method": (
                    "0.30*mean lead reliability + 0.70*feature composite; "
                    "feature composite = 0.40*per-lead + 0.20*HRV + "
                    "0.40*interval; unavailable=0; suspicious=lead score*0.25"
                ),
            }
        ]
    )


def plot_lead_reliability(
    lead_reliability: pd.DataFrame,
    output_path: str | Path = PLOT_OUTPUT_PATH,
) -> Path:
    """Save a horizontal bar plot on a fixed 0-1 scale."""
    plot_path = Path(output_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    scores = lead_reliability["normalized_lead_reliability_score"].to_numpy()
    figure, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    bars = axis.barh(
        lead_reliability["lead"],
        scores,
        color=plt.get_cmap("viridis")(scores),
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Normalized lead reliability (0-1)")
    axis.set_ylabel("ECG lead")
    axis.set_title("Quality-Aware Lead Reliability")
    axis.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.invert_yaxis()
    axis.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)
    return plot_path


def validate_outputs(
    quality_report: pd.DataFrame,
    lead_reliability: pd.DataFrame,
    feature_reliability: pd.DataFrame,
    record_reliability: pd.DataFrame,
) -> list[tuple[str, bool, str]]:
    """Check preservation, status handling, score bounds and expected coverage."""
    checks: list[tuple[str, bool, str]] = []
    original = pd.to_numeric(quality_report["quality_score"], errors="coerce").to_numpy(
        dtype=float
    )
    preserved = lead_reliability["original_quality_score"].to_numpy(dtype=float)
    checks.append(
        (
            "Original quality scores preserved",
            bool(
                len(original) == len(preserved)
                and np.array_equal(original, preserved)
            ),
            f"{len(preserved)} source lead scores retained",
        )
    )

    lead_scores = lead_reliability[
        "normalized_lead_reliability_score"
    ].to_numpy(dtype=float)
    checks.append(
        (
            "Lead reliability range",
            bool(
                np.isfinite(lead_scores).all()
                and ((lead_scores >= 0.0) & (lead_scores <= 1.0)).all()
            ),
            f"min={lead_scores.min():.4f}, max={lead_scores.max():.4f}",
        )
    )
    feature_scores = feature_reliability[
        "feature_reliability_score"
    ].to_numpy(dtype=float)
    checks.append(
        (
            "Feature reliability range",
            bool(
                np.isfinite(feature_scores).all()
                and ((feature_scores >= 0.0) & (feature_scores <= 1.0)).all()
            ),
            f"{len(feature_scores)} scores are finite and in [0, 1]",
        )
    )

    unavailable = feature_reliability["availability_status"].eq("unavailable")
    unavailable_correct = (
        feature_reliability.loc[unavailable, "measurement_value"].isna().all()
        and feature_reliability.loc[
            unavailable, "feature_reliability_score"
        ].eq(0.0).all()
    )
    checks.append(
        (
            "Unavailable measurements remain identified",
            bool(unavailable_correct and unavailable.any()),
            f"{int(unavailable.sum())} unavailable rows retain NaN and score 0",
        )
    )

    suspicious = feature_reliability["availability_status"].eq("suspicious")
    suspicious_rows = feature_reliability.loc[suspicious]
    suspicious_correct = (
        len(suspicious_rows) > 0
        and suspicious_rows["measurement_value"].notna().all()
        and suspicious_rows["source_status"]
        .astype(str)
        .str.contains("suspicious|invalid", case=False, regex=True)
        .all()
        and (
            suspicious_rows["feature_reliability_score"].to_numpy(dtype=float)
            <= suspicious_rows["lead_reliability_score"].to_numpy(dtype=float)
            * SUSPICIOUS_RELIABILITY_FACTOR
            + 1e-12
        ).all()
    )
    checks.append(
        (
            "Suspicious features remain flagged and penalized",
            bool(suspicious_correct),
            f"{len(suspicious_rows)} suspicious measurements retained",
        )
    )

    expected_groups = {
        "per_lead_features": 12 * (len(AMPLITUDE_FEATURES) + len(FREQUENCY_FEATURES)),
        "hrv_features": len(HRV_FEATURES),
        "interval_features": len(INTERVAL_FEATURES) * 11,
    }
    group_counts_valid = all(
        int(feature_reliability["feature_group"].eq(group).sum()) == count
        for group, count in expected_groups.items()
    )
    checks.append(
        (
            "Expected feature and beat coverage",
            group_counts_valid,
            f"per-lead={expected_groups['per_lead_features']}, "
            f"HRV={expected_groups['hrv_features']}, "
            f"interval={expected_groups['interval_features']}",
        )
    )

    record_score = float(record_reliability.loc[0, "record_reliability_score"])
    component_weights = (
        float(record_reliability.loc[0, "lead_component_weight"])
        + float(record_reliability.loc[0, "feature_component_weight"])
    )
    group_weights = sum(FEATURE_GROUP_WEIGHTS.values())
    checks.append(
        (
            "Record aggregation is bounded and weights sum to one",
            bool(
                np.isfinite(record_score)
                and 0.0 <= record_score <= 1.0
                and np.isclose(component_weights, 1.0)
                and np.isclose(group_weights, 1.0)
            ),
            f"record score={record_score:.4f}, top-level weights={component_weights:.2f}",
        )
    )
    return checks


def main() -> None:
    """Create reliability reports and print a validation summary."""
    print("=== Rule-Based ECG Reliability Scoring ===")
    try:
        quality_report = _read_csv(QUALITY_REPORT_PATH, "Quality report")
        intervals = _read_csv(INTERVALS_PATH, "Interval report")
        feature_dataset = _read_csv(FEATURE_DATASET_PATH, "Stage 4 feature dataset")
        lead_reliability = build_lead_reliability(quality_report)
        quality_scores = dict(
            zip(
                lead_reliability["lead"].astype(str),
                lead_reliability["normalized_lead_reliability_score"].astype(float),
            )
        )
        feature_reliability = build_feature_reliability(
            quality_scores,
            feature_dataset,
            intervals,
        )
        record_id = str(feature_dataset.iloc[0]["record_id"])
        record_reliability = build_record_reliability(
            record_id,
            lead_reliability,
            feature_reliability,
        )
    except (FileNotFoundError, ValueError, KeyError, IndexError) as exc:
        print(f"[FAIL] Could not calculate reliability: {exc}")
        raise SystemExit(1) from exc

    LEAD_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lead_reliability.to_csv(LEAD_OUTPUT_PATH, index=False, float_format="%.8g")
    feature_reliability.to_csv(
        FEATURE_OUTPUT_PATH,
        index=False,
        float_format="%.8g",
    )
    record_reliability.to_csv(
        RECORD_OUTPUT_PATH,
        index=False,
        float_format="%.8g",
    )
    plot_path = plot_lead_reliability(lead_reliability)

    checks = validate_outputs(
        quality_report,
        lead_reliability,
        feature_reliability,
        record_reliability,
    )
    for name, passed, detail in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    record = record_reliability.iloc[0]
    print("\nScoring method:")
    print(
        "  Lead reliability = original quality_score (already normalized to [0, 1])."
    )
    print(
        "  Feature reliability = source lead reliability; unavailable=0; "
        "suspicious=25% of lead reliability."
    )
    print(
        "  Record reliability = 30% mean lead reliability + 70% feature composite."
    )
    print(
        "  Feature composite weights: 40% per-lead features, 20% HRV, "
        "40% per-beat intervals."
    )
    print(
        "  Incomplete beats with available measurements receive an additional "
        "20% penalty; missing measurements remain unavailable."
    )
    print(f"\nRecord reliability: {record['record_reliability_score']:.4f}")
    print(
        "Feature rows: "
        f"{int(record['available_feature_count'])} available, "
        f"{int(record['suspicious_feature_count'])} suspicious, "
        f"{int(record['unavailable_feature_count'])} unavailable."
    )
    all_passed = all(passed for _, passed, _ in checks)
    print(
        "Validation result: "
        f"{'PASS' if all_passed else 'FAIL'} "
        f"({sum(passed for _, passed, _ in checks)}/{len(checks)} checks passed)"
    )
    print("\nOutputs:")
    print(f"  Lead-level:    {LEAD_OUTPUT_PATH}")
    print(f"  Feature-level: {FEATURE_OUTPUT_PATH}")
    print(f"  Record-level:  {RECORD_OUTPUT_PATH}")
    print(f"  Plot:          {plot_path}")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
