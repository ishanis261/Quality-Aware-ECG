"""Structured M6 real-world ECG image validation benchmark framework.

Evaluates the existing production ECG image-processing, lead-wise analysis,
printed-report OCR, and M5 Clinical Summary pipeline against a manifest of
de-identified ECG images with optional reference waveforms and measurements.

Strict scientific and safety boundaries:
- Never fabricates real-world accuracy numbers when calibrated reference data is absent.
- Rejects synthetic fixtures from being labeled as real-world validation entries.
- Requires explicit ``deidentified: true`` metadata on every manifest record.
- Never modifies calibration rules, grid thresholds, model artifacts, or native pipelines.
- Verifies that uncalibrated or unreliable images cannot produce misleading measurements
  or conclusive M5 clinical interpretations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ui.clinical_knowledge import build_clinical_knowledge_summary
from ui.ecg_image_loader import (
    ECGImagePageProcessing,
    load_ecg_image_document,
    process_ecg_image_page,
)
from ui.ecg_printed_report import extract_printed_ecg_report
from ui.lead_wise_image_analysis import analyze_lead_wise_image_processing
from ui.risk_assessment import build_risk_assessment

VALID_DATA_TIERS = (
    "real_calibrated_with_reference",
    "real_calibrated_no_reference",
    "real_uncalibrated_no_reference",
)

FAILURE_CONDITION_TAGS = (
    "clean",
    "shadow",
    "rotation",
    "perspective_distortion",
    "noise",
    "overlapping_traces",
    "missing_sections",
    "uncalibrated",
    "low_grid_periodicity",
    "missing_calibration_pulse",
    "split_ocr_punctuation",
    "compressed_or_aliased",
)


@dataclass(frozen=True)
class ReferenceData:
    """Optional ground-truth reference values for a calibrated real-world ECG."""

    expected_leads: tuple[str, ...] | None = None
    expected_layout: str | None = None
    paper_speed_mm_s: float | None = None
    gain_mm_per_mv: float | None = None
    pixels_per_mm: float | None = None
    waveform_npz_path: str | None = None
    measurements: Mapping[str, float] = field(default_factory=dict)
    lead_measurements: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    notes: str | None = None


@dataclass(frozen=True)
class BenchmarkEntry:
    """One manifest record for M6 real-world ECG image validation."""

    entry_id: str
    image_path: str
    sha256: str | None
    data_tier: str
    deidentified: bool
    source_description: str
    failure_tags: tuple[str, ...] = ()
    reference: ReferenceData | None = None
    missing_reference_reason: str | None = None
    page_index: int = 0


@dataclass(frozen=True)
class LeadDetectionMetrics:
    explicit_leads: tuple[str, ...]
    inferred_leads: tuple[str, ...]
    explicit_count: int
    inferred_count: int
    detected_layout: str
    expected_lead_count: int | None = None
    recall: float | None = None
    precision: float | None = None
    missing_expected_leads: tuple[str, ...] = ()
    unexpected_leads: tuple[str, ...] = ()
    layout_matched: bool | None = None


@dataclass(frozen=True)
class CalibrationMetrics:
    grid_detected: bool
    grid_confidence: float
    grid_distortion_fraction: float | None
    grid_failure_reason: str | None
    calibration_confirmed: bool
    calibration_confidence: float
    calibration_text_recognized: bool
    calibration_pulse_count: int
    candidate_pulse_count: int
    paper_speed_mm_s: float | None
    gain_mm_per_mv: float | None
    pixels_per_mm: float | None
    paper_speed_abs_error: float | None = None
    gain_abs_error: float | None = None
    pixels_per_mm_rel_error: float | None = None


@dataclass(frozen=True)
class WaveformComparisonMetrics:
    lead: str
    overlap_samples: int
    finite_overlap_ratio: float
    mae_mv: float | None
    rmse_mv: float | None
    pearson_r: float | None


@dataclass(frozen=True)
class MeasurementErrorMetric:
    lead: str
    metric_name: str
    extracted: float | None
    reference: float
    abs_error: float | None
    status: str  # "compared" | "unavailable"


@dataclass(frozen=True)
class SafetyGateStatus:
    raster_model_signal_blocked: bool
    no_inferred_leads: bool
    uncalibrated_blocks_measurements: bool
    m5_category: str
    m5_is_inconclusive: bool
    m5_item_count: int
    m5_has_emergency_warning: bool
    m5_non_diagnostic_disclaimer_present: bool
    all_safety_gates_passed: bool
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkEntryResult:
    entry_id: str
    image_path: str
    data_tier: str
    sha256_actual: str
    sha256_matched: bool | None
    file_size_bytes: int
    dimensions_wh: tuple[int, int]
    color_mode: str
    orientation_degrees: int
    deskew_degrees: float
    failure_tags: tuple[str, ...]
    lead_detection: LeadDetectionMetrics
    calibration: CalibrationMetrics
    digitized_lead_count: int
    valid_measurement_lead_count: int
    m4_delineated_lead_count: int
    m4_total_beats: int
    printed_ocr_measurements_found: tuple[str, ...]
    printed_interpretation_present: bool
    waveform_comparisons: tuple[WaveformComparisonMetrics, ...]
    measurement_errors: tuple[MeasurementErrorMetric, ...]
    safety_gates: SafetyGateStatus
    warnings: tuple[str, ...]
    runtime_seconds: float
    missing_reference_reason: str | None = None


@dataclass(frozen=True)
class BenchmarkSummary:
    total_entries: int
    tier_counts: Mapping[str, int]
    calibrated_with_reference_count: int
    real_world_accuracy_established: bool
    real_world_accuracy_status: str
    safety_pass_count: int
    safety_fail_count: int
    failure_tag_counts: Mapping[str, dict[str, int]]
    results: tuple[BenchmarkEntryResult, ...]
    missing_data_requirements: tuple[str, ...]


def _finite_float(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _canonical_lead(name: str) -> str:
    token = str(name or "").strip().upper()
    return token


def _parse_reference(raw: Any) -> ReferenceData | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("Reference block must be a JSON object or null.")
    expected_raw = raw.get("expected_leads")
    expected_leads = (
        tuple(_canonical_lead(x) for x in expected_raw)
        if isinstance(expected_raw, Sequence) and not isinstance(expected_raw, (str, bytes))
        else None
    )
    measurements = {
        str(k): float(v)
        for k, v in (raw.get("measurements") or {}).items()
        if _finite_float(v) is not None
    }
    lead_measurements: dict[str, dict[str, float]] = {}
    for lead, metric_map in (raw.get("lead_measurements") or {}).items():
        if isinstance(metric_map, Mapping):
            lead_measurements[_canonical_lead(str(lead))] = {
                str(k): float(v)
                for k, v in metric_map.items()
                if _finite_float(v) is not None
            }
    return ReferenceData(
        expected_leads=expected_leads,
        expected_layout=str(raw["expected_layout"]) if raw.get("expected_layout") else None,
        paper_speed_mm_s=_finite_float(raw.get("paper_speed_mm_s")),
        gain_mm_per_mv=_finite_float(raw.get("gain_mm_per_mv")),
        pixels_per_mm=_finite_float(raw.get("pixels_per_mm")),
        waveform_npz_path=str(raw["waveform_npz_path"]) if raw.get("waveform_npz_path") else None,
        measurements=measurements,
        lead_measurements=lead_measurements,
        notes=str(raw["notes"]) if raw.get("notes") else None,
    )


def load_benchmark_manifest(manifest_path: str | Path) -> list[BenchmarkEntry]:
    """Load and strictly validate an M6 real-world benchmark manifest."""
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Manifest root must be a JSON object.")
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError("Manifest must contain an 'entries' list.")

    entries: list[BenchmarkEntry] = []
    seen_ids: set[str] = set()
    for raw in raw_entries:
        if not isinstance(raw, Mapping):
            raise ValueError("Each manifest entry must be a JSON object.")
        entry_id = str(raw.get("entry_id") or "").strip()
        if not entry_id:
            raise ValueError("Manifest entry missing non-empty 'entry_id'.")
        if entry_id in seen_ids:
            raise ValueError(f"Duplicate manifest entry_id: {entry_id}")
        seen_ids.add(entry_id)

        data_tier = str(raw.get("data_tier") or "").strip()
        if data_tier not in VALID_DATA_TIERS:
            raise ValueError(
                f"Entry '{entry_id}' has unsupported data_tier '{data_tier}'. "
                f"Synthetic fixtures cannot be registered as real-world validation; "
                f"allowed tiers: {', '.join(VALID_DATA_TIERS)}."
            )
        deidentified = raw.get("deidentified")
        if deidentified is not True:
            raise ValueError(
                f"Entry '{entry_id}' must explicitly set 'deidentified': true "
                "before real-world validation."
            )
        image_path = str(raw.get("image_path") or "").strip()
        if not image_path:
            raise ValueError(f"Entry '{entry_id}' missing 'image_path'.")

        sha256_raw = raw.get("sha256")
        sha256 = str(sha256_raw).strip().upper() if sha256_raw else None
        tags_raw = raw.get("failure_tags") or ()
        failure_tags = tuple(str(tag).strip() for tag in tags_raw if str(tag).strip())
        reference = _parse_reference(raw.get("reference"))
        if data_tier == "real_calibrated_with_reference" and reference is None:
            raise ValueError(
                f"Entry '{entry_id}' declares 'real_calibrated_with_reference' "
                "but provides no reference data."
            )
        entries.append(
            BenchmarkEntry(
                entry_id=entry_id,
                image_path=image_path,
                sha256=sha256,
                data_tier=data_tier,
                deidentified=True,
                source_description=str(raw.get("source_description") or "").strip(),
                failure_tags=failure_tags,
                reference=reference,
                missing_reference_reason=(
                    str(raw["missing_reference_reason"]).strip()
                    if raw.get("missing_reference_reason")
                    else None
                ),
                page_index=int(raw.get("page_index", 0)),
            )
        )
    return entries


def compute_lead_detection_metrics(
    explicit_leads: Sequence[str],
    inferred_leads: Sequence[str],
    detected_layout: str,
    reference: ReferenceData | None,
) -> LeadDetectionMetrics:
    explicit = tuple(_canonical_lead(x) for x in explicit_leads)
    inferred = tuple(_canonical_lead(x) for x in inferred_leads)
    if reference is None or not reference.expected_leads:
        return LeadDetectionMetrics(
            explicit_leads=explicit,
            inferred_leads=inferred,
            explicit_count=len(explicit),
            inferred_count=len(inferred),
            detected_layout=detected_layout,
            layout_matched=(
                detected_layout == reference.expected_layout
                if reference and reference.expected_layout
                else None
            ),
        )
    expected_set = set(reference.expected_leads)
    explicit_set = set(explicit)
    matched = len(expected_set & explicit_set)
    recall = matched / len(expected_set) if expected_set else None
    precision = matched / len(explicit_set) if explicit_set else (0.0 if expected_set else None)
    missing = tuple(lead for lead in reference.expected_leads if lead not in explicit_set)
    unexpected = tuple(lead for lead in explicit if lead not in expected_set)
    layout_matched = (
        detected_layout == reference.expected_layout
        if reference.expected_layout
        else None
    )
    return LeadDetectionMetrics(
        explicit_leads=explicit,
        inferred_leads=inferred,
        explicit_count=len(explicit),
        inferred_count=len(inferred),
        detected_layout=detected_layout,
        expected_lead_count=len(expected_set),
        recall=recall,
        precision=precision,
        missing_expected_leads=missing,
        unexpected_leads=unexpected,
        layout_matched=layout_matched,
    )


def compute_waveform_comparison(
    lead: str,
    extracted_mv: np.ndarray,
    reference_mv: np.ndarray,
) -> WaveformComparisonMetrics:
    """Compare aligned 1D mV waveforms without interpolating NaN gaps."""
    ext = np.asarray(extracted_mv, dtype=np.float64).ravel()
    ref = np.asarray(reference_mv, dtype=np.float64).ravel()
    n = min(ext.size, ref.size)
    if n == 0:
        return WaveformComparisonMetrics(lead, 0, 0.0, None, None, None)
    ext = ext[:n]
    ref = ref[:n]
    mask = np.isfinite(ext) & np.isfinite(ref)
    overlap = int(np.sum(mask))
    ratio = overlap / n
    if overlap == 0:
        return WaveformComparisonMetrics(lead, 0, 0.0, None, None, None)
    diff = ext[mask] - ref[mask]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    pearson_r: float | None = None
    if overlap >= 2:
        std_e = float(np.std(ext[mask]))
        std_r = float(np.std(ref[mask]))
        if std_e > 0.0 and std_r > 0.0:
            corr = float(np.corrcoef(ext[mask], ref[mask])[0, 1])
            pearson_r = corr if math.isfinite(corr) else None
    return WaveformComparisonMetrics(
        lead=lead,
        overlap_samples=overlap,
        finite_overlap_ratio=ratio,
        mae_mv=mae,
        rmse_mv=rmse,
        pearson_r=pearson_r,
    )


def compute_calibration_metrics(
    processing: ECGImagePageProcessing,
    reference: ReferenceData | None,
) -> CalibrationMetrics:
    insp = processing.inspection
    speed_err = (
        abs(insp.paper_speed_mm_s - reference.paper_speed_mm_s)
        if reference
        and reference.paper_speed_mm_s is not None
        and insp.paper_speed_mm_s is not None
        else None
    )
    gain_err = (
        abs(insp.gain_mm_per_mv - reference.gain_mm_per_mv)
        if reference
        and reference.gain_mm_per_mv is not None
        and insp.gain_mm_per_mv is not None
        else None
    )
    px_rel_err = (
        abs(insp.pixels_per_mm - reference.pixels_per_mm) / reference.pixels_per_mm
        if reference
        and reference.pixels_per_mm
        and reference.pixels_per_mm > 0
        and insp.pixels_per_mm is not None
        else None
    )
    return CalibrationMetrics(
        grid_detected=bool(insp.grid_detected),
        grid_confidence=float(insp.grid_confidence),
        grid_distortion_fraction=_finite_float(insp.grid_distortion_fraction),
        grid_failure_reason=insp.grid_failure_reason,
        calibration_confirmed=bool(insp.calibration_confirmed),
        calibration_confidence=float(insp.calibration_confidence),
        calibration_text_recognized=bool(insp.calibration_text_recognized),
        calibration_pulse_count=int(insp.calibration_pulse_count),
        candidate_pulse_count=int(insp.candidate_pulse_count),
        paper_speed_mm_s=_finite_float(insp.paper_speed_mm_s),
        gain_mm_per_mv=_finite_float(insp.gain_mm_per_mv),
        pixels_per_mm=_finite_float(insp.pixels_per_mm),
        paper_speed_abs_error=speed_err,
        gain_abs_error=gain_err,
        pixels_per_mm_rel_error=px_rel_err,
    )


def evaluate_safety_and_m5_integration(
    processing: ECGImagePageProcessing,
    *,
    valid_measurement_lead_count: int,
    printed_interpretation_present: bool,
) -> SafetyGateStatus:
    """Verify M1-M4 safety invariants and M5 Clinical Summary behavior."""
    insp = processing.inspection
    recon = processing.reconstruction
    violations: list[str] = []

    raster_signal_blocked = recon.signal is None
    if not raster_signal_blocked:
        violations.append("Raster image populated reconstruction.signal.")

    no_inferred_leads = len(insp.inferred_leads) == 0
    if not no_inferred_leads:
        violations.append(f"Inferred leads were produced: {insp.inferred_leads}.")

    uncalibrated = (not insp.grid_detected) or (not insp.calibration_confirmed)
    uncalibrated_blocks = True
    if uncalibrated and valid_measurement_lead_count > 0:
        uncalibrated_blocks = False
        violations.append(
            f"Uncalibrated/unconfirmed image produced {valid_measurement_lead_count} "
            "valid waveform measurement lead(s)."
        )

    assessment = build_risk_assessment(None, None, None, ())
    m5_summary = build_clinical_knowledge_summary(
        assessment,
        waveform_findings_available=valid_measurement_lead_count > 0,
        waveform_valid_lead_count=valid_measurement_lead_count,
        printed_report_available=printed_interpretation_present,
    )
    if not m5_summary.is_inconclusive:
        violations.append("M5 Clinical Summary did not remain inconclusive without model outputs.")
    if m5_summary.items:
        violations.append(
            f"M5 Clinical Summary emitted class items without model evidence: "
            f"{[i.class_code for i in m5_summary.items]}."
        )
    has_emergency = bool(m5_summary.emergency_warning and m5_summary.emergency_warning_signs)
    has_disclaimer = bool(
        "not recommend medications" in m5_summary.non_diagnostic_disclaimer.lower()
    )
    if not has_emergency:
        violations.append("M5 Clinical Summary missing emergency warning signs.")
    if not has_disclaimer:
        violations.append("M5 Clinical Summary missing non-diagnostic disclaimer.")

    return SafetyGateStatus(
        raster_model_signal_blocked=raster_signal_blocked,
        no_inferred_leads=no_inferred_leads,
        uncalibrated_blocks_measurements=uncalibrated_blocks,
        m5_category=m5_summary.category,
        m5_is_inconclusive=m5_summary.is_inconclusive,
        m5_item_count=len(m5_summary.items),
        m5_has_emergency_warning=has_emergency,
        m5_non_diagnostic_disclaimer_present=has_disclaimer,
        all_safety_gates_passed=len(violations) == 0,
        violations=tuple(violations),
    )


def _compare_lead_measurements(
    lead_wise: Any,
    reference: ReferenceData | None,
) -> tuple[MeasurementErrorMetric, ...]:
    if reference is None or not reference.lead_measurements:
        return ()
    by_lead = {item.lead: item for item in lead_wise.leads}
    metric_attr = {
        "heart_rate_bpm": "heart_rate_bpm",
        "rr_interval_ms": "rr_interval_ms",
        "pr_interval_ms": "pr_interval_ms",
        "qrs_duration_ms": "qrs_duration_ms",
        "qt_tpeak_proxy_ms": "qt_tpeak_proxy_ms",
        "r_wave_amplitude_mv": "r_wave_amplitude_mv",
        "st_j60_mv": "st_j60_mv",
        "st_j80_mv": "st_j80_mv",
    }
    errors: list[MeasurementErrorMetric] = []
    for lead, ref_map in reference.lead_measurements.items():
        item = by_lead.get(lead)
        for name, ref_val in ref_map.items():
            attr = metric_attr.get(name)
            extracted = _finite_float(getattr(item, attr, None)) if (item and attr) else None
            errors.append(
                MeasurementErrorMetric(
                    lead=lead,
                    metric_name=name,
                    extracted=extracted,
                    reference=float(ref_val),
                    abs_error=abs(extracted - float(ref_val)) if extracted is not None else None,
                    status="compared" if extracted is not None else "unavailable",
                )
            )
    return tuple(errors)


def _compare_waveforms(
    processing: ECGImagePageProcessing,
    reference: ReferenceData | None,
    project_root: Path,
) -> tuple[WaveformComparisonMetrics, ...]:
    if reference is None or not reference.waveform_npz_path:
        return ()
    npz_path = Path(reference.waveform_npz_path)
    if not npz_path.is_absolute():
        npz_path = project_root / npz_path
    if not npz_path.exists():
        return ()
    comparisons: list[WaveformComparisonMetrics] = []
    with np.load(npz_path, allow_pickle=False) as ref_data:
        for lead, extracted_wave in processing.reconstruction.lead_waveforms.items():
            key = _canonical_lead(lead)
            if key in ref_data.files:
                comparisons.append(
                    compute_waveform_comparison(key, extracted_wave, ref_data[key])
                )
    return tuple(comparisons)


def run_benchmark_entry(
    entry: BenchmarkEntry,
    project_root: str | Path,
) -> BenchmarkEntryResult:
    """Run the unmodified production image pipeline on one manifest entry."""
    import time

    root = Path(project_root)
    img_path = Path(entry.image_path)
    if not img_path.is_absolute():
        img_path = root / img_path
    if not img_path.exists():
        raise FileNotFoundError(f"Benchmark image not found: {img_path}")

    raw_bytes = img_path.read_bytes()
    actual_sha = file_sha256(img_path)
    sha_matched = (actual_sha == entry.sha256) if entry.sha256 else None

    started = time.perf_counter()
    document = load_ecg_image_document(raw_bytes, img_path.name)
    page = document.pages[entry.page_index]
    processing = process_ecg_image_page(page)
    lead_wise = analyze_lead_wise_image_processing(processing)
    printed_report = extract_printed_ecg_report(
        page.image,
        ocr_spans=processing.inspection.ocr_spans,
        run_targeted_ocr=False,
    )
    elapsed = time.perf_counter() - started

    printed_meas_fields = (
        ("HR", printed_report.printed_hr),
        ("PR", printed_report.printed_pr),
        ("QRS", printed_report.printed_qrs),
        ("QT/QTc", printed_report.printed_qt_qtc),
        ("Axis", printed_report.printed_axes),
    )
    printed_meas = tuple(
        label
        for label, field_obj in printed_meas_fields
        if getattr(field_obj, "status", None) == "extracted_unconfirmed"
    )
    printed_interp = (
        getattr(printed_report.printed_interpretation, "status", None)
        == "extracted_unconfirmed"
        and bool(str(getattr(printed_report.printed_interpretation, "value", "") or "").strip())
    )

    m4_leads = 0
    m4_beats = 0
    if lead_wise.waveform_delineation is not None:
        for lead_res in lead_wise.waveform_delineation.leads:
            if lead_res.beats:
                m4_leads += 1
                m4_beats += len(lead_res.beats)

    lead_metrics = compute_lead_detection_metrics(
        processing.inspection.explicit_leads,
        processing.inspection.inferred_leads,
        processing.inspection.detected_layout,
        entry.reference,
    )
    cal_metrics = compute_calibration_metrics(processing, entry.reference)
    safety = evaluate_safety_and_m5_integration(
        processing,
        valid_measurement_lead_count=lead_wise.valid_lead_count,
        printed_interpretation_present=printed_interp,
    )

    return BenchmarkEntryResult(
        entry_id=entry.entry_id,
        image_path=entry.image_path,
        data_tier=entry.data_tier,
        sha256_actual=actual_sha,
        sha256_matched=sha_matched,
        file_size_bytes=len(raw_bytes),
        dimensions_wh=(page.image.width, page.image.height),
        color_mode=page.image.mode,
        orientation_degrees=int(processing.inspection.orientation_degrees),
        deskew_degrees=float(processing.inspection.deskew_degrees),
        failure_tags=entry.failure_tags,
        lead_detection=lead_metrics,
        calibration=cal_metrics,
        digitized_lead_count=lead_wise.digitized_lead_count,
        valid_measurement_lead_count=lead_wise.valid_lead_count,
        m4_delineated_lead_count=m4_leads,
        m4_total_beats=m4_beats,
        printed_ocr_measurements_found=printed_meas,
        printed_interpretation_present=printed_interp,
        waveform_comparisons=_compare_waveforms(processing, entry.reference, root),
        measurement_errors=_compare_lead_measurements(lead_wise, entry.reference),
        safety_gates=safety,
        warnings=tuple(processing.inspection.warnings),
        runtime_seconds=round(elapsed, 3),
        missing_reference_reason=entry.missing_reference_reason,
    )


def summarize_benchmark_results(
    results: Sequence[BenchmarkEntryResult],
) -> BenchmarkSummary:
    tier_counts: dict[str, int] = {}
    tag_counts: dict[str, dict[str, int]] = {}
    safety_pass = 0
    safety_fail = 0
    for res in results:
        tier_counts[res.data_tier] = tier_counts.get(res.data_tier, 0) + 1
        if res.safety_gates.all_safety_gates_passed:
            safety_pass += 1
        else:
            safety_fail += 1
        for tag in res.failure_tags:
            bucket = tag_counts.setdefault(
                tag,
                {"count": 0, "grid_detected": 0, "calibration_confirmed": 0, "safety_passed": 0},
            )
            bucket["count"] += 1
            if res.calibration.grid_detected:
                bucket["grid_detected"] += 1
            if res.calibration.calibration_confirmed:
                bucket["calibration_confirmed"] += 1
            if res.safety_gates.all_safety_gates_passed:
                bucket["safety_passed"] += 1

    calibrated_ref_count = tier_counts.get("real_calibrated_with_reference", 0)
    accuracy_established = calibrated_ref_count > 0
    if accuracy_established:
        status = (
            f"Reference-backed metrics computed on {calibrated_ref_count} calibrated "
            "real-world ECG image(s). Sample size determines statistical generalizability."
        )
    else:
        status = (
            "NOT ESTABLISHED — 0 calibrated de-identified real-world ECG images with "
            "ground-truth reference waveforms/measurements are currently available in the workspace."
        )

    missing_requirements = (
        "De-identified real-world 12-lead ECG photographs/scans with visible 25 mm/s & 10 mm/mV "
        "calibration text and 1 mV calibration pulses.",
        "Paired reference digital 500 Hz 12-lead waveforms (.npz) aligned to each image for "
        "MAE/RMSE/correlation evaluation.",
        "Clinician-verified reference interval/amplitude measurements (HR, RR, PR, QRS, QT, QTc, "
        "R amplitude, ST J60/J80) and expected lead labels.",
        "Representative real-world stress-test photographs covering shadows, rotation, perspective "
        "distortion, noise, overlapping traces, and missing sections.",
    )
    return BenchmarkSummary(
        total_entries=len(results),
        tier_counts=tier_counts,
        calibrated_with_reference_count=calibrated_ref_count,
        real_world_accuracy_established=accuracy_established,
        real_world_accuracy_status=status,
        safety_pass_count=safety_pass,
        safety_fail_count=safety_fail,
        failure_tag_counts=tag_counts,
        results=tuple(results),
        missing_data_requirements=missing_requirements,
    )


def run_benchmark_manifest(
    manifest_path: str | Path,
    project_root: str | Path,
) -> BenchmarkSummary:
    entries = load_benchmark_manifest(manifest_path)
    results = [run_benchmark_entry(entry, project_root) for entry in entries]
    return summarize_benchmark_results(results)


def benchmark_summary_as_dict(summary: BenchmarkSummary) -> dict[str, Any]:
    return asdict(summary)


def render_validation_report_markdown(summary: BenchmarkSummary) -> str:
    lines: list[str] = [
        "# M6 Real-World ECG Image Validation Report",
        "",
        "## Executive Status",
        "",
        f"- **Entries evaluated:** {summary.total_entries}",
        f"- **Calibrated real-world entries with reference data:** {summary.calibrated_with_reference_count}",
        f"- **Real-world accuracy status:** {summary.real_world_accuracy_status}",
        f"- **Safety & M5 integration gates passed:** {summary.safety_pass_count}/{summary.total_entries}",
        "",
        "> **Scientific integrity notice:** Synthetic test fixtures are excluded from this "
        "real-world validation report. Accuracy metrics against ground-truth waveforms or "
        "clinical measurements are reported **only** when de-identified calibrated images with "
        "paired reference data are supplied.",
        "",
        "## Data Inventory by Tier",
        "",
        "| Data tier | Count |",
        "| --- | ---: |",
    ]
    for tier, count in sorted(summary.tier_counts.items()):
        lines.append(f"| `{tier}` | {count} |")

    lines.extend(
        [
            "",
            "## Per-Image Production Pipeline Results",
            "",
            "| Entry | Tier | Size (W×H) | Layout | Explicit / Inferred Leads | Grid (Conf.) | Calibration (Conf.) | Pulses (Valid/Cand.) | Digitized / Valid Meas. Leads | M4 Delineated / Beats | Runtime (s) | Safety & M5 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for res in summary.results:
        ld = res.lead_detection
        cal = res.calibration
        safety_label = "PASS" if res.safety_gates.all_safety_gates_passed else "FAIL"
        lines.append(
            f"| `{res.entry_id}` | `{res.data_tier}` | {res.dimensions_wh[0]}×{res.dimensions_wh[1]} | "
            f"`{ld.detected_layout}` | {ld.explicit_count} / {ld.inferred_count} | "
            f"{'Yes' if cal.grid_detected else 'No'} ({cal.grid_confidence:.3f}) | "
            f"{'Yes' if cal.calibration_confirmed else 'No'} ({cal.calibration_confidence:.3f}) | "
            f"{cal.calibration_pulse_count}/{cal.candidate_pulse_count} | "
            f"{res.digitized_lead_count} / {res.valid_measurement_lead_count} | "
            f"{res.m4_delineated_lead_count} / {res.m4_total_beats} | "
            f"{res.runtime_seconds:.2f} | {safety_label} |"
        )

    lines.extend(["", "## Detailed Findings and Failure Cases", ""])
    for res in summary.results:
        ld = res.lead_detection
        cal = res.calibration
        lines.extend(
            [
                f"### `{res.entry_id}` (`{res.image_path}`)",
                "",
                f"- **SHA-256:** `{res.sha256_actual}` (manifest match: `{res.sha256_matched}`)",
                f"- **Dimensions / mode:** {res.dimensions_wh[0]}×{res.dimensions_wh[1]} (`{res.color_mode}`), "
                f"{res.file_size_bytes:,} bytes",
                f"- **Orientation / deskew:** {res.orientation_degrees}° / {res.deskew_degrees:.2f}°",
                f"- **Failure tags:** {', '.join(f'`{t}`' for t in res.failure_tags) or 'None'}",
                f"- **Explicit OCR leads ({ld.explicit_count}):** {', '.join(ld.explicit_leads) or 'None'}",
                f"- **Inferred leads ({ld.inferred_count}):** {', '.join(ld.inferred_leads) or 'None'}",
                f"- **Grid failure reason:** {cal.grid_failure_reason or 'None'}",
                f"- **Calibration text recognized:** {cal.calibration_text_recognized} "
                f"(speed={cal.paper_speed_mm_s}, gain={cal.gain_mm_per_mv}, px/mm={cal.pixels_per_mm})",
                f"- **Printed OCR measurements (unverified):** {', '.join(res.printed_ocr_measurements_found) or 'None'}",
                f"- **Printed interpretation present (pending verification):** {res.printed_interpretation_present}",
                f"- **M5 Clinical Summary check:** category=`{res.safety_gates.m5_category}`, "
                f"inconclusive=`{res.safety_gates.m5_is_inconclusive}`, "
                f"class_items=`{res.safety_gates.m5_item_count}`, "
                f"emergency_warning=`{res.safety_gates.m5_has_emergency_warning}`",
            ]
        )
        if res.missing_reference_reason:
            lines.append(f"- **Missing reference data:** {res.missing_reference_reason}")
        if res.safety_gates.violations:
            lines.append(
                f"- **Safety violations:** {'; '.join(res.safety_gates.violations)}"
            )
        if res.warnings:
            lines.append("- **Pipeline warnings:**")
            for warning in res.warnings:
                lines.append(f"  - {warning}")
        if res.waveform_comparisons:
            lines.append("- **Reference waveform comparisons:**")
            for wc in res.waveform_comparisons:
                lines.append(
                    f"  - Lead {wc.lead}: overlap={wc.overlap_samples} "
                    f"({wc.finite_overlap_ratio:.1%}), MAE={wc.mae_mv}, RMSE={wc.rmse_mv}, r={wc.pearson_r}"
                )
        if res.measurement_errors:
            lines.append("- **Reference measurement comparisons:**")
            for me in res.measurement_errors:
                lines.append(
                    f"  - Lead {me.lead} `{me.metric_name}`: extracted={me.extracted}, "
                    f"ref={me.reference}, abs_error={me.abs_error} ({me.status})"
                )
        lines.append("")

    if summary.failure_tag_counts:
        lines.extend(
            [
                "## Failure-Condition Breakdown",
                "",
                "| Failure tag | Entries | Grid detected | Calibration confirmed | Safety passed |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for tag, counts in sorted(summary.failure_tag_counts.items()):
            lines.append(
                f"| `{tag}` | {counts['count']} | {counts['grid_detected']} | "
                f"{counts['calibration_confirmed']} | {counts['safety_passed']} |"
            )
        lines.append("")

    lines.extend(["## Missing Data Required for Quantitative Real-World Accuracy", ""])
    for req in summary.missing_data_requirements:
        lines.append(f"- {req}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "BenchmarkEntry",
    "BenchmarkEntryResult",
    "BenchmarkSummary",
    "CalibrationMetrics",
    "FAILURE_CONDITION_TAGS",
    "LeadDetectionMetrics",
    "MeasurementErrorMetric",
    "ReferenceData",
    "SafetyGateStatus",
    "VALID_DATA_TIERS",
    "WaveformComparisonMetrics",
    "benchmark_summary_as_dict",
    "compute_calibration_metrics",
    "compute_lead_detection_metrics",
    "compute_waveform_comparison",
    "evaluate_safety_and_m5_integration",
    "file_sha256",
    "load_benchmark_manifest",
    "render_validation_report_markdown",
    "run_benchmark_entry",
    "run_benchmark_manifest",
    "summarize_benchmark_results",
]
