"""Conservative, standalone Lead II analysis for clear ECG paper images.

This workflow is intentionally separate from the application's digital 12-lead
model pipeline. It produces only a single-lead measurement result and never calls
the saved models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass(frozen=True)
class GridEvidence:
    detected: bool
    pixels_per_mm: float | None
    horizontal_spacing_px: float | None
    vertical_spacing_px: float | None
    confidence: float
    horizontal_lines: tuple[int, ...]
    vertical_lines: tuple[int, ...]
    reason: str | None = None


@dataclass(frozen=True)
class LeadIIImageAnalysis:
    original_rgb: np.ndarray
    grid_overlay_rgb: np.ndarray
    waveform_overlay_rgb: np.ndarray
    waveform_x_px: np.ndarray
    waveform_y_px: np.ndarray
    signal_mv: np.ndarray | None
    filtered_signal_mv: np.ndarray | None
    sampling_rate_hz: float
    r_peak_samples: tuple[int, ...]
    rr_intervals_seconds: tuple[float, ...]
    heart_rate_bpm: float | None
    grid: GridEvidence
    blur_score: float
    trace_coverage: float
    quality_status: str
    calibration_validated: bool
    duration_seconds: float | None
    reason: str | None
    # Additive confidence indicators (C3). Defaults keep the dataclass compatible
    # with existing positional/kwarg construction and prior consumers.
    grid_confidence: float = 0.0
    calibration_confidence: float | None = None
    tracing_confidence: float | None = None
    overall_status: str | None = None
    calibration_reasons: tuple[str, ...] = ()


def _cluster_positions(mask: np.ndarray, minimum_gap: int = 2) -> tuple[int, ...]:
    positions = np.flatnonzero(mask)
    if positions.size == 0:
        return ()
    clusters: list[list[int]] = [[int(positions[0])]]
    for position in positions[1:]:
        value = int(position)
        if value - clusters[-1][-1] <= minimum_gap:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return tuple(int(round(float(np.mean(cluster)))) for cluster in clusters)


def _estimate_grid_spacing(lines: Sequence[int]) -> float | None:
    if len(lines) < 8:
        return None
    gaps = np.diff(np.asarray(lines, dtype=np.float64))
    positive = gaps[gaps >= 2.0]
    if positive.size < 6:
        return None
    spacing = float(np.median(positive))
    inliers = positive[(positive >= 0.72 * spacing) & (positive <= 1.38 * spacing)]
    if inliers.size < 0.65 * positive.size:
        return None
    return float(np.median(inliers))


def _grid_consistency_evidence(
    horizontal_lines: Sequence[int],
    vertical_lines: Sequence[int],
) -> tuple[float | None, float | None, float | None]:
    """Return (h_spacing, v_spacing, agreement) from detected grid lines.

    ``agreement`` is the relative difference |h-v| / max(h,v); None when either
    spacing cannot be estimated. This is a measured (not heuristic) indicator.
    """
    h_spacing = _estimate_grid_spacing(list(horizontal_lines))
    v_spacing = _estimate_grid_spacing(list(vertical_lines))
    if h_spacing is None or v_spacing is None:
        return h_spacing, v_spacing, None
    agreement = abs(h_spacing - v_spacing) / max(h_spacing, v_spacing)
    return h_spacing, v_spacing, float(agreement)


# Calibration plausibility thresholds (heuristic; documented for review).
# Physically possible bounds used to reject clearly invalid input.
_PAPER_SPEED_MIN_MM_S = 10.0
_PAPER_SPEED_MAX_MM_S = 100.0
_GAIN_MIN_MM_PER_MV = 1.0
_GAIN_MAX_MM_PER_MV = 100.0
# Commonly used ECG settings (for atypical-flagging, not silent substitution).
_STANDARD_PAPER_SPEEDS_MM_S = (25.0, 50.0)
_STANDARD_GAINS_MM_PER_MV = (5.0, 10.0)
# Tolerance (relative) for treating a value as one of the standard settings.
_STANDARD_VALUE_TOLERANCE = 0.05


def _calibration_plausibility(
    paper_speed_mm_s: float | None,
    gain_mm_per_mv: float | None,
) -> tuple[bool, tuple[str, ...]]:
    """Check physical plausibility and classify calibration as standard/atypical.

    Returns (plausible, reasons). Physical bounds reject clearly invalid input;
    they do NOT certify that a value is correct. ``reasons`` includes
    "atypical" entries when the value is within physical bounds but not one of
    the commonly used settings (25/50 mm/s or 5/10 mm/mV). Callers must treat
    atypical calibration as requiring explicit additional confirmation and must
    not silently substitute standard values.
    """
    reasons: list[str] = []
    plausible = True

    if paper_speed_mm_s is None or not np.isfinite(paper_speed_mm_s) or paper_speed_mm_s <= 0:
        plausible = False
        reasons.append("paper speed must be a positive finite value")
    elif not (_PAPER_SPEED_MIN_MM_S <= paper_speed_mm_s <= _PAPER_SPEED_MAX_MM_S):
        plausible = False
        reasons.append(
            f"paper speed {paper_speed_mm_s:g} mm/s is outside the physical range "
            f"[{_PAPER_SPEED_MIN_MM_S:g}, {_PAPER_SPEED_MAX_MM_S:g}]"
        )
    elif not any(
        abs(paper_speed_mm_s - standard) <= _STANDARD_VALUE_TOLERANCE * standard
        for standard in _STANDARD_PAPER_SPEEDS_MM_S
    ):
        # Physically possible but not a common ECG paper speed (e.g. 100 mm/s).
        reasons.append(
            f"paper speed {paper_speed_mm_s:g} mm/s is atypical (common: "
            f"{_STANDARD_PAPER_SPEEDS_MM_S} mm/s)"
        )

    if gain_mm_per_mv is None or not np.isfinite(gain_mm_per_mv) or gain_mm_per_mv <= 0:
        plausible = False
        reasons.append("gain must be a positive finite value")
    elif not (_GAIN_MIN_MM_PER_MV <= gain_mm_per_mv <= _GAIN_MAX_MM_PER_MV):
        plausible = False
        reasons.append(
            f"gain {gain_mm_per_mv:g} mm/mV is outside the physical range "
            f"[{_GAIN_MIN_MM_PER_MV:g}, {_GAIN_MAX_MM_PER_MV:g}]"
        )
    elif not any(
        abs(gain_mm_per_mv - standard) <= _STANDARD_VALUE_TOLERANCE * standard
        for standard in _STANDARD_GAINS_MM_PER_MV
    ):
        reasons.append(
            f"gain {gain_mm_per_mv:g} mm/mV is atypical (common: "
            f"{_STANDARD_GAINS_MM_PER_MV} mm/mV)"
        )

    return plausible, tuple(reasons)


@dataclass(frozen=True)
class SingleLeadConfidence:
    """Measurable confidence indicators for single-lead image analysis.

    All values are derived from measurable image/calibration evidence. They are
    not probabilities and are not a single medical confidence score.
    """

    grid_confidence: float | None
    calibration_confidence: float | None
    tracing_confidence: float | None
    overall_status: str


def _compute_single_lead_confidence(
    *,
    grid: GridEvidence,
    calibration_confirmed: bool,
    paper_speed_mm_s: float | None,
    gain_mm_per_mv: float | None,
    trace_coverage: float,
    trace_error: str | None,
    signal: np.ndarray | None,
    fs: float,
    calibration_plausible: bool = True,
    calibration_atypical: bool = False,
) -> SingleLeadConfidence:
    """Compute measurable confidence indicators for the single-lead pipeline.

    - grid_confidence: from ``GridEvidence.confidence`` (measured support x H/V
      agreement), already computed by the grid detector.
    - calibration_confidence: HEURISTIC evidence blend combining user confirmation,
      physical plausibility, and horizontal/vertical grid agreement (via a 0.6/0.4
      blend of the measured agreement term with a constant 0.4).
      IMPORTANT: Calibration confidence is a heuristic evidence blend, NOT a
      probability and NOT a diagnostic confidence. It is None when calibration
      cannot be established or is atypical (requiring extra confirmation).
    - tracing_confidence: Measured trace column coverage/continuity (fraction of
      image columns with a finite traced y).
      IMPORTANT: Tracing confidence measures trace column coverage and continuity
      ONLY; it is NOT waveform accuracy, clinical correctness, or landmark
      accuracy. A high value means the trace is complete and continuous, not
      that the reconstructed morphology is correct. 0.0 when the trace is rejected.
    - overall_status: coarse, transparent status string (not a score).

    Confidence values are evidence indicators, not probabilities and not a
    single medical confidence score.
    """
    grid_confidence = float(np.clip(grid.confidence, 0.0, 1.0)) if grid.detected else 0.0

    # Calibration confidence: measured H/V agreement blended with explicit
    # confirmation and physical plausibility. Conservative: require all.
    h_spacing, v_spacing, agreement = _grid_consistency_evidence(
        grid.horizontal_lines, grid.vertical_lines
    )
    plausible, plausibility_reasons = _calibration_plausibility(
        paper_speed_mm_s, gain_mm_per_mv
    )
    if not (grid.detected and calibration_confirmed and calibration_plausible and agreement is not None):
        calibration_confidence: float | None = None
    elif calibration_atypical:
        # Atypical but physically plausible: not treated as ordinary calibration.
        calibration_confidence = None
    else:
        agreement_component = 1.0 - min(agreement, 1.0)
        # Require agreement to be tight to count as consistent calibration.
        agreement_ok = agreement <= 0.18
        # Confirmation/plausibility are binary evidence; combine multiplicatively
        # with measured agreement (still a graded evidence score, not a probability).
        calibration_confidence = (
            float(np.clip(agreement_component * 0.6 + 0.4, 0.0, 1.0))
            if agreement_ok
            else None
        )

    # Tracing confidence from measured coverage and completeness.
    if trace_error is not None or trace_coverage < 1.0:
        tracing_confidence: float | None = 0.0
    else:
        # trace_coverage is the fraction of image columns with finite traced y.
        tracing_confidence = float(np.clip(trace_coverage, 0.0, 1.0))

    if signal is None:
        overall_status = "unavailable: calibration or tracing not validated"
    elif calibration_confidence is None or tracing_confidence is None or tracing_confidence < 1.0:
        overall_status = "degraded: calibration or tracing not fully consistent"
    else:
        overall_status = "complete: calibration and tracing validated"

    return SingleLeadConfidence(
        grid_confidence=grid_confidence,
        calibration_confidence=calibration_confidence,
        tracing_confidence=tracing_confidence,
        overall_status=overall_status,
    )


def detect_lead_ii_grid(image_rgb: np.ndarray) -> tuple[GridEvidence, np.ndarray]:
    """Detect repeated horizontal and vertical ECG-paper lines without guessing pitch."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected a three-channel RGB image.")
    height, width = image_rgb.shape[:2]
    if height < 160 or width < 320:
        blank = np.zeros((height, width), dtype=np.uint8)
        return (
            GridEvidence(False, None, None, None, 0.0, (), (), "Image is too small to establish ECG grid spacing."),
            blank,
        )

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=max(8.0, min(height, width) * 0.025),
        sigmaY=max(8.0, min(height, width) * 0.025),
    )
    local_contrast = cv2.subtract(background, gray)
    local_mask = (local_contrast >= 7).astype(np.uint8) * 255

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    red_paper_grid = (
        (hsv[:, :, 1] >= 18)
        & (image_rgb[:, :, 0].astype(np.int16) >= image_rgb[:, :, 1].astype(np.int16) + 5)
    )
    line_mask = np.maximum(local_mask, red_paper_grid.astype(np.uint8) * 255)

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(24, width // 8), 1)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(24, height // 8))
    )
    horizontal = cv2.morphologyEx(line_mask, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(line_mask, cv2.MORPH_OPEN, vertical_kernel)
    horizontal_support = np.count_nonzero(horizontal, axis=1) / float(width)
    vertical_support = np.count_nonzero(vertical, axis=0) / float(height)
    horizontal_lines = _cluster_positions(horizontal_support >= 0.68)
    vertical_lines = _cluster_positions(vertical_support >= 0.68)
    h_spacing = _estimate_grid_spacing(horizontal_lines)
    v_spacing = _estimate_grid_spacing(vertical_lines)
    agreement = (
        abs(h_spacing - v_spacing) / max(h_spacing, v_spacing)
        if h_spacing is not None and v_spacing is not None
        else None
    )
    support = min(
        float(np.median(horizontal_support[list(horizontal_lines)])) if horizontal_lines else 0.0,
        float(np.median(vertical_support[list(vertical_lines)])) if vertical_lines else 0.0,
    )
    agreement_penalty = min(agreement, 1.0) if agreement is not None else 1.0
    confidence = float(np.clip(support * (1.0 - agreement_penalty), 0.0, 1.0))
    detected = bool(
        h_spacing is not None
        and v_spacing is not None
        and agreement is not None
        and agreement <= 0.18
        and len(horizontal_lines) >= 8
        and len(vertical_lines) >= 8
    )
    reason = None
    if not detected:
        reason = (
            "ECG grid spacing could not be confirmed in both image directions; "
            "use a clear, straight image showing the paper grid."
        )
    evidence = GridEvidence(
        detected=detected,
        pixels_per_mm=float((h_spacing + v_spacing) / 2.0) if detected else None,
        horizontal_spacing_px=h_spacing,
        vertical_spacing_px=v_spacing,
        confidence=confidence,
        horizontal_lines=horizontal_lines,
        vertical_lines=vertical_lines,
        reason=reason,
    )
    overlay = image_rgb.copy()
    for y in horizontal_lines:
        cv2.line(overlay, (0, y), (width - 1, y), (30, 150, 235), 1)
    for x in vertical_lines:
        cv2.line(overlay, (x, 0), (x, height - 1), (30, 150, 235), 1)
    return evidence, overlay


def _trace_component(
    image_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, str | None]:
    """Find one continuous, horizontally oriented dark waveform component."""
    height, width = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray <= 90).astype(np.uint8) * 255
    y0, y1 = int(height * 0.08), int(height * 0.92)
    roi = dark[y0:y1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    candidates: list[tuple[int, int, int, int, int]] = []
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if h >= height * 0.48 and w <= width * 0.42 and area >= height * 0.12:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64), 0.0, (
                "The ECG trace appears rotated; provide an upright horizontal Lead II image."
            )
        if w >= width * 0.55 and h >= 4 and h <= height * 0.60 and area >= width * 0.15:
            candidates.append((label, x, y, w, h))
    if not candidates:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64), 0.0, (
            "A continuous horizontal Lead II trace was not found. Check image orientation and framing."
        )
    label, x0, y_comp, trace_width, trace_height = max(candidates, key=lambda item: item[3])
    component = labels == label
    columns = np.flatnonzero(component.any(axis=0))
    y_values = np.full(trace_width, np.nan, dtype=np.float64)
    for column in columns:
        ys = np.flatnonzero(component[:, column])
        if ys.size:
            y_values[column - x0] = float(y0 + np.median(ys))
    coverage = float(np.isfinite(y_values).mean()) if y_values.size else 0.0
    xs = np.arange(x0, x0 + trace_width, dtype=np.int32)
    if coverage < 1.0:
        return xs, y_values, coverage, (
            "The detected trace has missing image columns; numerical samples are withheld."
        )
    if x0 > width * 0.08 or x0 + trace_width < width * 0.92:
        return xs, y_values, coverage, (
            "The trace does not span enough of the image to establish a complete strip."
        )
    return xs, y_values, coverage, None


def _filter_and_measure(
    native_signal_mv: np.ndarray,
    sampling_rate_hz: float,
    source_sampling_rate_hz: float,
    target_sample_count: int,
) -> tuple[np.ndarray | None, tuple[int, ...], tuple[float, ...], float | None, str | None]:
    if native_signal_mv.size < int(source_sampling_rate_hz * 1.5):
        return None, (), (), None, "The strip is too short for reliable R-peak and RR measurements."
    if not np.isfinite(source_sampling_rate_hz) or source_sampling_rate_hz < 40.0:
        return None, (), (), None, (
            "The image has too few horizontal pixels per second for reliable ECG filtering."
        )
    high_cutoff_hz = min(40.0, source_sampling_rate_hz * 0.40)
    sos = butter(
        3,
        (0.5, high_cutoff_hz),
        btype="bandpass",
        fs=source_sampling_rate_hz,
        output="sos",
    )
    try:
        filtered_native = sosfiltfilt(sos, native_signal_mv)
    except ValueError:
        return None, (), (), None, "The strip is too short for stable ECG noise filtering."
    native_time = np.arange(filtered_native.size, dtype=np.float64) / source_sampling_rate_hz
    target_time = np.arange(target_sample_count, dtype=np.float64) / sampling_rate_hz
    filtered = np.interp(target_time, native_time, filtered_native)
    robust_spread = float(np.percentile(filtered, 95) - np.percentile(filtered, 5))
    prominence = max(0.12, robust_spread * 0.12)
    peaks, _ = find_peaks(
        filtered,
        distance=int(round(sampling_rate_hz * 0.30)),
        prominence=prominence,
    )
    if peaks.size < 2:
        return filtered, tuple(int(p) for p in peaks), (), None, (
            "Fewer than two confident R-peaks were detected; heart rate is unavailable."
        )
    rr = np.diff(peaks).astype(np.float64) / sampling_rate_hz
    if np.any((rr < 0.30) | (rr > 2.0)):
        return filtered, tuple(int(p) for p in peaks), tuple(float(v) for v in rr), None, (
            "Detected peak intervals fall outside the supported 30–200 bpm measurement range."
        )
    heart_rate = float(60.0 / np.median(rr))
    return filtered, tuple(int(p) for p in peaks), tuple(float(v) for v in rr), heart_rate, None


def analyze_lead_ii_image(
    image: Image.Image | np.ndarray,
    *,
    paper_speed_mm_s: float | None = None,
    gain_mm_per_mv: float | None = None,
    calibration_confirmed: bool = False,
    atypical_calibration_confirmed: bool = False,
    sampling_rate_hz: float = 500.0,
) -> LeadIIImageAnalysis:
    """Analyze a clear Lead II image; return mV and measurements only after explicit calibration."""
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image array or PIL image.")
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    original = rgb.copy()
    grid, grid_overlay = detect_lead_ii_grid(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    trace_x, trace_y, coverage, trace_error = _trace_component(rgb)
    waveform_overlay = rgb.copy()
    if trace_x.size and trace_y.size == trace_x.size and np.isfinite(trace_y).all():
        points = np.column_stack((trace_x, np.rint(trace_y))).astype(np.int32)
        cv2.polylines(waveform_overlay, [points], False, (20, 180, 50), 2)

    speed_ok = paper_speed_mm_s is not None and np.isfinite(paper_speed_mm_s) and paper_speed_mm_s > 0
    gain_ok = gain_mm_per_mv is not None and np.isfinite(gain_mm_per_mv) and gain_mm_per_mv > 0
    calibration_ok = bool(calibration_confirmed and speed_ok and gain_ok and grid.detected)
    duration = None
    signal = None
    filtered = None
    peak_samples: tuple[int, ...] = ()
    rr: tuple[float, ...] = ()
    heart_rate = None
    reason = None
    # Plausibility/atypicality defaults so the confidence block is always defined.
    plausible = False
    atypical = False
    plausibility_reasons: tuple[str, ...] = ()

    if blur_score < 20.0:
        reason = "The image is too blurry to trace the ECG reliably."
    elif not grid.detected:
        reason = grid.reason
    elif trace_error:
        reason = trace_error
    elif not calibration_confirmed:
        reason = "Confirm the paper speed and gain from the ECG printout before converting pixels to mV."
    elif not speed_ok or not gain_ok:
        reason = "Enter positive paper-speed and gain values verified from the ECG printout."
    else:
        assert grid.pixels_per_mm is not None
        assert paper_speed_mm_s is not None and gain_mm_per_mv is not None
        # Calibration consistency/plausibility: measured H/V grid agreement and
        # physically plausible speed/gain. Fail closed if inconsistent.
        h_spacing, v_spacing, agreement = _grid_consistency_evidence(
            grid.horizontal_lines, grid.vertical_lines
        )
        plausible, plausibility_reasons = _calibration_plausibility(
            paper_speed_mm_s, gain_mm_per_mv
        )
        # Atypical = physically plausible but not a common ECG setting.
        atypical = bool(plausibility_reasons) and all(
            "atypical" in reason for reason in plausibility_reasons
        )
        if atypical and not atypical_calibration_confirmed:
            reason = (
                "Atypical but physically plausible calibration "
                f"({'; '.join(plausibility_reasons)}); explicit additional "
                "confirmation is required before using mV measurements."
            )
        elif agreement is None or agreement > 0.18 or not plausible:
            reason = (
                "Calibration could not be validated consistently"
                + (f": {'; '.join(plausibility_reasons)}." if plausibility_reasons else "")
                + (
                    " Horizontal and vertical grid spacing disagree."
                    if agreement is not None and agreement > 0.18
                    else ""
                )
            )
        else:
            source_duration = (int(trace_x[-1]) - int(trace_x[0])) / (
                grid.pixels_per_mm * float(paper_speed_mm_s)
            )
            duration = float(source_duration)
            if source_duration <= 0 or sampling_rate_hz <= 0:
                reason = "The calibrated strip duration could not be established."
            else:
                # A complete continuous trace is required before resampling; no gaps are filled.
                source_rate = grid.pixels_per_mm * float(paper_speed_mm_s)
                centered = (float(np.median(trace_y)) - trace_y) / (
                    grid.pixels_per_mm * float(gain_mm_per_mv)
                )
                source_time = (trace_x - trace_x[0]) / (
                    grid.pixels_per_mm * float(paper_speed_mm_s)
                )
                sample_count = int(np.floor(source_duration * sampling_rate_hz)) + 1
                target_time = np.arange(sample_count, dtype=np.float64) / sampling_rate_hz
                signal = np.interp(target_time, source_time, centered).astype(np.float32)
                filtered, peak_samples, rr, heart_rate, measurement_error = _filter_and_measure(
                    centered.astype(np.float64),
                    sampling_rate_hz,
                    source_rate,
                    signal.size,
                )
                if measurement_error:
                    reason = measurement_error
                    if len(peak_samples) < 2:
                        signal = None
                        filtered = None

    confidence = _compute_single_lead_confidence(
        grid=grid,
        calibration_confirmed=calibration_ok,
        paper_speed_mm_s=paper_speed_mm_s,
        gain_mm_per_mv=gain_mm_per_mv,
        trace_coverage=coverage,
        trace_error=trace_error,
        signal=signal,
        fs=sampling_rate_hz,
        calibration_plausible=plausible,
        calibration_atypical=atypical,
    )
    # Surface consistency/plausibility reasons when calibration was withheld.
    h_spacing, v_spacing, agreement = _grid_consistency_evidence(
        grid.horizontal_lines, grid.vertical_lines
    )
    calib_reasons_list: list[str] = list(plausibility_reasons)
    if not grid.detected and grid.reason:
        calib_reasons_list.append(grid.reason)
    if agreement is not None and agreement > 0.18:
        calib_reasons_list.append(f"Horizontal and vertical grid spacing disagree ({agreement:.2%})")
    if trace_error:
        calib_reasons_list.append(trace_error)
    calibration_reasons = tuple(calib_reasons_list)

    if reason is None and confidence.overall_status != "complete: calibration and tracing validated":
        if confidence.calibration_confidence is None:
            reason = "Calibration consistency could not be confirmed; analysis withheld."

    if reason:
        status = "Review required"
    elif signal is not None:
        status = "Image and calibration checks passed"
    else:
        status = "Image checks passed; calibration required"
    return LeadIIImageAnalysis(
        original_rgb=original,
        grid_overlay_rgb=grid_overlay,
        waveform_overlay_rgb=waveform_overlay,
        waveform_x_px=trace_x,
        waveform_y_px=trace_y,
        signal_mv=signal,
        filtered_signal_mv=filtered,
        sampling_rate_hz=float(sampling_rate_hz),
        r_peak_samples=peak_samples,
        rr_intervals_seconds=rr,
        heart_rate_bpm=heart_rate,
        grid=grid,
        blur_score=blur_score,
        trace_coverage=coverage,
        quality_status=status,
        calibration_validated=calibration_ok,
        duration_seconds=duration,
        reason=reason,
        grid_confidence=confidence.grid_confidence,
        calibration_confidence=confidence.calibration_confidence,
        tracing_confidence=confidence.tracing_confidence,
        overall_status=confidence.overall_status,
        calibration_reasons=calibration_reasons,
    )

