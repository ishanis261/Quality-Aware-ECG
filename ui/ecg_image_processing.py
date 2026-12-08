"""Local OpenCV/OCR inspection and conservative ECG paper digitization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from deployment.inference_pipeline import MODEL_LEADS


@dataclass(frozen=True)
class OCRSpan:
    text: str
    confidence: float
    box: tuple[float, float, float, float]
    source: str = "page"


@dataclass(frozen=True)
class GridMetrics:
    detected: bool
    small_horizontal_px: float | None
    small_vertical_px: float | None
    large_horizontal_px: float | None
    large_vertical_px: float | None
    pixels_per_mm: float | None
    horizontal_confidence: float
    vertical_confidence: float
    distortion_fraction: float | None
    horizontal_line_count: int
    vertical_line_count: int


@dataclass(frozen=True)
class LeadRegion:
    lead: str
    label_source: str
    label_confidence: float
    row_index: int
    x_start: int
    x_end: int
    y_start: int
    y_end: int
    baseline_y: float
    duration_seconds: float


@dataclass(frozen=True)
class PulseDetection:
    x: int
    y: int
    width: int
    height: int
    confidence: float

    @property
    def baseline_y(self) -> float:
        return float(self.y + self.height - 1)


@dataclass(frozen=True)
class DigitizationResult:
    signal_mv: np.ndarray | None
    pixel_coverage: float
    duration_seconds: float
    missing_segments_seconds: tuple[tuple[float, float], ...]
    warning: str | None


@dataclass(frozen=True)
class ImageProcessingResult:
    original_image: Image.Image
    enhanced_image: Image.Image
    rotation_degrees: int
    orientation_score: float
    orientation_margin: float
    ocr_text: str
    ocr_confidence: float
    ocr_spans: tuple[OCRSpan, ...]
    explicit_leads: tuple[str, ...]
    inferred_leads: tuple[str, ...]
    lead_confidences: Mapping[str, float]
    paper_speed_mm_s: float | None
    gain_mm_per_mv: float | None
    calibration_confidence: float
    grid: GridMetrics
    calibration_pulses: tuple[PulseDetection, ...]
    lead_regions: tuple[LeadRegion, ...]
    lead_waveforms: Mapping[str, np.ndarray]
    lead_durations: Mapping[str, float]
    lead_trace_confidences: Mapping[str, float]
    lead_missing_segments: Mapping[str, tuple[tuple[float, float], ...]]
    lead_digitization_warnings: Mapping[str, str]
    reconstructed_signal: np.ndarray | None
    warnings: tuple[str, ...]


_LEAD_CANONICAL = {
    "i": "I",
    "ii": "II",
    "iii": "III",
    "avr": "AVR",
    "avl": "AVL",
    "avf": "AVF",
    **{f"v{index}": f"V{index}" for index in range(1, 7)},
}
_LIMB_LEADS = ("I", "II", "III", "AVR", "AVL", "AVF")
_CHEST_LEADS = tuple(f"V{index}" for index in range(1, 7))
_SPEED_PATTERN = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*mm\s*/\s*(?:s|sec(?:ond)?s?)(?![a-z])",
    re.IGNORECASE,
)
_GAIN_PATTERN = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*mm\s*/\s*mv(?![a-z])",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _ocr_engine() -> RapidOCR:
    return RapidOCR()


def _to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _rotate(image: np.ndarray, degrees: int) -> np.ndarray:
    rotations = {
        0: None,
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if degrees == 0:
        return image.copy()
    return cv2.rotate(image, rotations[degrees])


def _ordered_corners(points: np.ndarray) -> np.ndarray:
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def correct_document_perspective(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Warp a dominant four-sided paper boundary; retain input if ambiguous."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 115)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = float(image.shape[0] * image.shape[1])
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < image_area * 0.2:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            candidates.append((area, polygon.reshape(4, 2).astype(np.float32)))
    if not candidates:
        return image.copy(), False

    _, points = max(candidates, key=lambda candidate: candidate[0])
    source = _ordered_corners(points)
    top_left, top_right, bottom_right, bottom_left = source
    width = int(
        round(
            max(
                np.linalg.norm(bottom_right - bottom_left),
                np.linalg.norm(top_right - top_left),
            )
        )
    )
    height = int(
        round(
            max(
                np.linalg.norm(top_right - bottom_right),
                np.linalg.norm(top_left - bottom_left),
            )
        )
    )
    if width < 100 or height < 100:
        return image.copy(), False
    target = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(
        image, transform, (width, height), flags=cv2.INTER_CUBIC
    )
    return warped, True


def enhance_ecg_document(image: np.ndarray) -> np.ndarray:
    """Correct slow illumination variation, apply CLAHE, and denoise locally."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sigma = max(18.0, min(gray.shape) * 0.055)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    corrected = cv2.divide(gray, np.maximum(background, 1), scale=205)
    enhanced = cv2.createCLAHE(
        clipLimit=2.8,
        tileGridSize=(8, 8),
    ).apply(corrected)
    enhanced = cv2.medianBlur(enhanced, 3)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _parse_ocr(raw: Any, source: str = "page", scale: float = 1.0, offset: tuple[int, int] = (0, 0)) -> list[OCRSpan]:
    result = raw[0] if isinstance(raw, tuple) else raw
    spans: list[OCRSpan] = []
    for item in result or []:
        if len(item) < 3:
            continue
        polygon, text, confidence = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        confidence = confidence / 100.0 if confidence > 1.0 else confidence
        points = np.asarray(polygon, dtype=float).reshape(-1, 2)
        x0 = float(points[:, 0].min() / scale + offset[0])
        y0 = float(points[:, 1].min() / scale + offset[1])
        x1 = float(points[:, 0].max() / scale + offset[0])
        y1 = float(points[:, 1].max() / scale + offset[1])
        spans.append(
            OCRSpan(
                text=text,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                box=(x0, y0, x1, y1),
                source=source,
            )
        )
    return spans


def _run_ocr(
    image: np.ndarray,
    *,
    max_side: int | None = None,
    use_cls: bool = True,
) -> list[OCRSpan]:
    if max_side is not None and max(image.shape[:2]) > max_side:
        scale = max_side / float(max(image.shape[:2]))
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return _parse_ocr(_ocr_engine()(resized, use_cls=use_cls), scale=scale)
    return _parse_ocr(_ocr_engine()(image, use_cls=use_cls))


def _orientation_score(
    image: np.ndarray,
    spans: Sequence[OCRSpan],
) -> float:
    upright_spans = [
        span
        for span in spans
        if len(span.text.strip()) < 2
        or (span.box[2] - span.box[0]) >= (span.box[3] - span.box[1])
    ]
    mean_confidence = (
        float(np.mean([span.confidence for span in upright_spans]))
        if upright_spans
        else 0.0
    )
    span_support = min(len(upright_spans) / 4.0, 1.0)
    horizontal_ratio = (
        float(len(upright_spans)) / float(len(spans)) if spans else 0.0
    )
    joined = " ".join(span.text for span in upright_spans)
    lead_count = len(
        _explicit_lead_hits(upright_spans, image.shape[1], image.shape[0])
    )
    speed_hit = bool(_SPEED_PATTERN.search(joined))
    gain_hit = bool(_GAIN_PATTERN.search(joined))
    landscape = image.shape[1] > image.shape[0] * 1.15
    footer_calibration = any(
        (_SPEED_PATTERN.search(span.text) or _GAIN_PATTERN.search(span.text))
        and (span.box[1] + span.box[3]) / 2 >= image.shape[0] * 0.78
        for span in upright_spans
    )
    return float(
        0.24 * mean_confidence * span_support
        + 0.14 * horizontal_ratio
        + 0.40 * min(lead_count / 12.0, 1.0)
        + 0.06 * speed_hit
        + 0.06 * gain_hit
        + 0.05 * landscape
        + 0.05 * footer_calibration
    )


def _spacing_from_profile(profile: np.ndarray) -> tuple[float | None, float, float | None]:
    centered = profile.astype(np.float64) - float(np.mean(profile))
    if len(centered) < 40 or float(np.std(centered)) < 1e-6:
        return None, 0.0, None
    spectrum = np.fft.rfft(centered)
    autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=len(centered))
    autocorrelation /= max(float(autocorrelation[0]), 1e-12)
    maximum = min(12, len(autocorrelation) // 6)
    if maximum <= 4:
        return None, 0.0, None
    candidates = range(3, maximum)
    small = max(
        candidates,
        key=lambda lag: (
            float(autocorrelation[lag])
            + 0.45 * float(autocorrelation[min(5 * lag, len(autocorrelation) - 1)])
        ),
    )
    small_confidence = float(autocorrelation[small])
    large_candidates = range(
        max(4 * small - 1, small + 1),
        min(6 * small + 2, len(autocorrelation) // 3),
    )
    large = (
        max(large_candidates, key=lambda lag: float(autocorrelation[lag]))
        if large_candidates
        else None
    )
    large_confidence = float(autocorrelation[large]) if large is not None else 0.0
    if large is None or large_confidence < 0.25:
        return float(small), small_confidence, None
    return float(small), small_confidence, float(large)


def _local_spacing_variation(
    gray: np.ndarray,
    axis: int,
    threshold: float,
) -> float | None:
    length = gray.shape[axis]
    measurements = []
    for start in np.linspace(0.12, 0.78, 4):
        begin = int(start * length)
        end = min(length, begin + int(length * 0.18))
        crop = gray[:, begin:end] if axis == 1 else gray[begin:end, :]
        binary = (crop < threshold).astype(np.float32)
        profile = binary.mean(axis=0 if axis == 1 else 1)
        spacing, confidence, _ = _spacing_from_profile(profile)
        if spacing is not None and confidence >= 0.25:
            measurements.append(spacing)
    if len(measurements) < 2:
        return None
    return float(np.std(measurements) / np.mean(measurements))


def detect_ecg_grid(image: np.ndarray) -> GridMetrics:
    """Use morphology and periodicity on both axes to qualify ECG grid pitch."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    threshold = float(np.clip(np.percentile(gray, 72), 145, 205))
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        8,
    )
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(12, image.shape[1] // 45), 1)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(12, image.shape[0] // 35))
    )
    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    horizontal_count = int(np.count_nonzero(horizontal_lines.sum(axis=1)))
    vertical_count = int(np.count_nonzero(vertical_lines.sum(axis=0)))

    # Projection profiles are formed from dark grid/trace structure on each axis.
    dark = (gray < threshold).astype(np.float32)
    x_profile = dark.mean(axis=0)
    y_profile = dark.mean(axis=1)
    x_small, x_conf, x_large = _spacing_from_profile(x_profile)
    y_small, y_conf, y_large = _spacing_from_profile(y_profile)
    spacing_consistent = (
        x_small is not None
        and y_small is not None
        and abs(x_small - y_small) / max(x_small, y_small) <= 0.22
    )
    major_consistent = (
        x_large is not None
        and y_large is not None
        and 4.0 <= x_large / x_small <= 6.0
        and 4.0 <= y_large / y_small <= 6.0
    ) if spacing_consistent else False
    morphology_support = min(
        1.0,
        min(horizontal_count, vertical_count) / 80.0,
    )
    confidence = min(x_conf, y_conf) * (0.65 + 0.35 * morphology_support)
    detected = bool(
        spacing_consistent
        and major_consistent
        and confidence >= 0.45
        and horizontal_count >= 20
        and vertical_count >= 20
    )
    distortion_values = [
        value
        for value in (
            _local_spacing_variation(gray, axis=0, threshold=threshold),
            _local_spacing_variation(gray, axis=1, threshold=threshold),
        )
        if value is not None
    ]
    distortion = float(np.mean(distortion_values)) if distortion_values else None
    pixels_per_mm = (
        float((x_small + y_small) / 2.0) if detected and x_small and y_small else None
    )
    return GridMetrics(
        detected=detected,
        small_horizontal_px=y_small,
        small_vertical_px=x_small,
        large_horizontal_px=y_large,
        large_vertical_px=x_large,
        pixels_per_mm=pixels_per_mm,
        horizontal_confidence=float(y_conf),
        vertical_confidence=float(x_conf),
        distortion_fraction=distortion,
        horizontal_line_count=horizontal_count,
        vertical_line_count=vertical_count,
    )


def _detect_document_grid(image: np.ndarray) -> GridMetrics:
    """Search centered page regions so headers and footers do not mask grid pitch."""
    height, width = image.shape[:2]
    candidates = []
    for height_fraction, width_fraction in (
        (1.0, 1.0),
        (1.0, 0.85),
        (0.95, 0.91),
        (0.9, 0.91),
        (0.85, 0.85),
        (0.8, 0.85),
    ):
        crop_height = int(height * height_fraction)
        crop_width = int(width * width_fraction)
        y_start = (height - crop_height) // 2
        x_start = (width - crop_width) // 2
        metrics = detect_ecg_grid(
            image[y_start : y_start + crop_height, x_start : x_start + crop_width]
        )
        candidates.append(metrics)
    return max(
        candidates,
        key=lambda metrics: (
            metrics.detected,
            min(metrics.horizontal_confidence, metrics.vertical_confidence),
            min(metrics.horizontal_line_count, metrics.vertical_line_count),
            -(metrics.distortion_fraction or 0.0),
        ),
    )


def detect_calibration_pulses(
    image: np.ndarray,
    pixels_per_mm: float | None,
) -> tuple[PulseDetection, ...]:
    """Find square 1 mV calibration marks from their physical grid proportions."""
    if pixels_per_mm is None or pixels_per_mm <= 0:
        return ()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    threshold = int(min(155, max(100, np.percentile(gray, 25) - 10)))
    binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    detections = []
    for x, y, width, height, area in stats[1:count]:
        width_mm = width / pixels_per_mm
        height_mm = height / pixels_per_mm
        if (
            3.5 <= width_mm <= 7.5
            and 7.5 <= height_mm <= 12.5
            and area >= pixels_per_mm * pixels_per_mm * 2.0
        ):
            expected_ratio = 0.5
            ratio_score = max(
                0.0,
                1.0 - abs(width_mm / height_mm - expected_ratio) / 0.5,
            )
            size_score = max(
                0.0,
                1.0
                - (
                    abs(width_mm - 5.0) / 5.0
                    + abs(height_mm - 10.0) / 10.0
                )
                / 2.0,
            )
            detections.append(
                PulseDetection(
                    x=int(x),
                    y=int(y),
                    width=int(width),
                    height=int(height),
                    confidence=float(0.5 * ratio_score + 0.5 * size_score),
                )
            )
    detections.sort(key=lambda mark: (mark.y, mark.x))
    return tuple(detections)


def _normalize_lead_token(text: str) -> str | None:
    compact = re.sub(r"[^A-Za-z0-9]", "", text).lower()
    has_lead_prefix = compact.startswith("lead")
    if has_lead_prefix:
        compact = compact[4:]
        roman_ocr_aliases = {
            "l": "I",
            "il": "II",
            "li": "II",
            "ll": "II",
            "ill": "III",
            "lil": "III",
            "lli": "III",
            "lll": "III",
        }
        if compact in roman_ocr_aliases:
            return roman_ocr_aliases[compact]
    if compact in _LEAD_CANONICAL:
        return _LEAD_CANONICAL[compact]
    if compact in {"vi", "v|"}:
        return "V1"
    if compact in {"v2", "v3", "v4", "v5", "v6"}:
        return compact.upper()
    return None


def _explicit_lead_hits(
    spans: Sequence[OCRSpan],
    width: int,
    height: int,
) -> list[tuple[str, float, tuple[float, float, float, float], str]]:
    hits = []
    for span in spans:
        x0, y0, x1, y1 = span.box
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        if not (0.06 * height <= center_y <= 0.94 * height):
            continue
        if not (0.03 * width <= center_x <= 0.96 * width):
            continue
        lead = _normalize_lead_token(span.text)
        confidence = span.confidence
        source = span.source
        if (
            lead is None
            and span.source == "label-column-limb"
            and re.sub(r"[^A-Za-z0-9]", "", span.text).lower() == "vl"
        ):
            lead = "AVL"
            confidence = min(confidence, 0.55)
            source = "ambiguous-layout-anchor"
        if lead is not None:
            hits.append((lead, confidence, span.box, source))
    return hits


def _ocr_label_columns(
    image: np.ndarray,
    calibration_rows: Sequence[PulseDetection] = (),
) -> list[OCRSpan]:
    height, width = image.shape[:2]
    spans: list[OCRSpan] = []
    if calibration_rows:
        pulse_right = max(pulse.x + pulse.width for pulse in calibration_rows[:6])
        left_x0 = max(0, pulse_right + 1)
        left_x1 = min(int(width * 0.26), left_x0 + max(105, int(width * 0.045)))
        y0 = max(
            0,
            min(int(pulse.baseline_y - pulse.height * 1.2) for pulse in calibration_rows[:6]),
        )
        y1 = min(
            height,
            max(int(pulse.baseline_y + pulse.height * 0.5) for pulse in calibration_rows[:6]),
        )
        right_x0 = int(width * 0.49)
        right_x1 = min(width, right_x0 + max(105, int(width * 0.045)))
    else:
        left_x0, left_x1 = int(width * 0.05), int(width * 0.24)
        y0, y1 = int(height * 0.15), int(height * 0.90)
        right_x0, right_x1 = int(width * 0.45), int(width * 0.65)

    columns = (
        ("label-column-limb", left_x0, left_x1),
        ("label-column-chest", right_x0, right_x1),
    )
    scale = 2.0
    for source, x0, x1 in columns:
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        # Max across BGR channels keeps colored grid lines bright while keeping dark ink dark.
        ink = np.max(crop, axis=2)
        enlarged = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        col_spans = _recognized_lead_spans(
            _parse_ocr(
                _ocr_engine()(enlarged),
                source=source,
                scale=scale,
                offset=(x0, y0),
            )
        )
        if len(col_spans) < 6 and calibration_rows:
            for pulse in calibration_rows[:6]:
                row_y0 = max(0, int(pulse.baseline_y - pulse.height * 1.2))
                row_y1 = min(height, int(pulse.baseline_y + pulse.height * 0.5))
                if any(row_y0 <= (s.box[1] + s.box[3]) / 2 <= row_y1 for s in col_spans):
                    continue
                row_crop = image[row_y0:row_y1, x0:x1]
                if row_crop.size == 0:
                    continue
                row_ink = np.max(row_crop, axis=2)
                row_up = cv2.resize(
                    row_ink, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC
                )
                row_spans = _recognized_lead_spans(
                    _parse_ocr(
                        _ocr_engine()(row_up),
                        source=source,
                        scale=3.0,
                        offset=(x0, row_y0),
                    )
                )
                if not row_spans:
                    otsu = cv2.threshold(
                        row_ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                    )[1]
                    otsu_up = cv2.resize(
                        otsu, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC
                    )
                    row_spans = _recognized_lead_spans(
                        _parse_ocr(
                            _ocr_engine()(otsu_up),
                            source=source,
                            scale=3.0,
                            offset=(x0, row_y0),
                        )
                    )
                col_spans.extend(row_spans)
        spans.extend(col_spans)
    return spans


def _recognized_lead_spans(spans: Sequence[OCRSpan]) -> list[OCRSpan]:
    return [
        span
        for span in spans
        if _normalize_lead_token(span.text) is not None
        or re.sub(r"[^A-Za-z0-9]", "", span.text).lower() in {"vl", "vi", "v|"}
    ]


def _parse_calibration(
    text: str,
    spans: Sequence[OCRSpan],
    embedded_text: str,
) -> tuple[float | None, float | None, float]:
    speed_matches = list(_SPEED_PATTERN.finditer(text))
    gain_matches = list(_GAIN_PATTERN.finditer(text))
    speed = float(speed_matches[0].group(1)) if speed_matches else None
    gain = float(gain_matches[0].group(1)) if gain_matches else None
    if speed is None and _SPEED_PATTERN.search(embedded_text):
        speed = float(_SPEED_PATTERN.search(embedded_text).group(1))
    if gain is None and _GAIN_PATTERN.search(embedded_text):
        gain = float(_GAIN_PATTERN.search(embedded_text).group(1))
    if speed is None or gain is None:
        return speed, gain, 0.0
    if _SPEED_PATTERN.search(embedded_text) and _GAIN_PATTERN.search(embedded_text):
        return speed, gain, 1.0
    relevant = [
        span.confidence
        for span in spans
        if _SPEED_PATTERN.search(span.text) or _GAIN_PATTERN.search(span.text)
    ]
    return speed, gain, float(max(relevant, default=0.0))


def digitize_lead_region(
    image: np.ndarray,
    region: LeadRegion,
    *,
    pixels_per_mm: float,
    paper_speed_mm_s: float,
    gain_mm_per_mv: float,
    baseline_y: float,
    sampling_rate_hz: float = 500.0,
) -> DigitizationResult:
    """Trace a lead and retain untraceable time spans as missing, never as samples."""
    if pixels_per_mm <= 0 or paper_speed_mm_s <= 0 or gain_mm_per_mv <= 0:
        raise ValueError("Grid pitch, paper speed, and gain must be positive.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x0, x1 = region.x_start, region.x_end
    y0, y1 = region.y_start, region.y_end
    duration = max(0, x1 - x0) / (pixels_per_mm * paper_speed_mm_s)
    if x1 <= x0 or y1 <= y0:
        return DigitizationResult(None, 0.0, duration, (), "Invalid lead region bounds.")
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return DigitizationResult(None, 0.0, duration, (), "Lead region is empty.")

    threshold = int(np.clip(np.percentile(crop, 18), 85, 150))
    trace_mask = crop < threshold
    pixel_y = np.full(x1 - x0, np.nan, dtype=np.float64)
    for column in range(trace_mask.shape[1]):
        ys = np.flatnonzero(trace_mask[:, column]) + y0
        if ys.size:
            pixel_y[column] = float(np.median(ys))
    valid = np.isfinite(pixel_y)
    if not valid.any():
        return DigitizationResult(
            None, 0.0, duration, (), "No waveform trace candidates were detected."
        )
    valid_indices = np.flatnonzero(valid)
    first_col = int(valid_indices[0])
    last_col = int(valid_indices[-1])
    # Trim leading/trailing blank margin columns outside the observed trace span.
    pixel_y = pixel_y[first_col : last_col + 1]
    x0 = x0 + first_col
    x1 = x0 + len(pixel_y)
    duration = len(pixel_y) / (pixels_per_mm * paper_speed_mm_s)
    valid = np.isfinite(pixel_y)
    coverage = float(valid.mean())
    missing = np.flatnonzero(~valid)
    groups = []
    if missing.size:
        group_breaks = np.flatnonzero(np.diff(missing) > 1)
        groups = np.split(missing, group_breaks + 1)
    missing_segments = tuple(
        (
            float(group[0] / (pixels_per_mm * paper_speed_mm_s)),
            float((group[-1] + 1) / (pixels_per_mm * paper_speed_mm_s)),
        )
        for group in groups
        if len(group) > 2
    )
    warning = None
    if valid.sum() < max(10, len(pixel_y) * 0.5):
        return DigitizationResult(
            None,
            coverage,
            duration,
            missing_segments,
            "Fewer than half of the image columns contain a trace candidate.",
        )

    if missing.size:
        pixel_y[missing] = np.interp(missing, np.flatnonzero(valid), pixel_y[valid])
    sample_count = int(np.floor(duration * sampling_rate_hz))
    if sample_count < 2:
        return DigitizationResult(
            None, coverage, duration, missing_segments, "Lead strip is too short to sample."
        )
    target_time = np.arange(sample_count, dtype=np.float64) / sampling_rate_hz
    target_x = x0 + target_time * paper_speed_mm_s * pixels_per_mm
    trace_y = np.interp(target_x, np.arange(x0, x1), pixel_y)
    signal_mv = (baseline_y - trace_y) / (pixels_per_mm * gain_mm_per_mv)
    missing_sample_mask = np.zeros(sample_count, dtype=bool)
    for start_seconds, end_seconds in missing_segments:
        missing_sample_mask |= (target_time >= start_seconds) & (
            target_time < end_seconds
        )
    signal_mv[missing_sample_mask] = np.nan
    if missing_segments:
        warning = (
            f"{len(missing_segments)} waveform segment(s) remain missing; "
            "samples in those intervals were not interpolated."
        )
    if np.isfinite(signal_mv).sum() < sample_count * 0.5:
        return DigitizationResult(
            None,
            coverage,
            duration,
            missing_segments,
            "Fewer than half of the requested samples could be traced.",
        )
    return DigitizationResult(
        signal_mv.astype(np.float64),
        coverage,
        duration,
        missing_segments,
        warning,
    )


def _infer_layout_labels(
    hits: Sequence[tuple[str, float, tuple[float, float, float, float], str]],
    row_baselines: Sequence[float],
    image_width: int,
) -> tuple[dict[tuple[int, str], tuple[str, float]], set[str]]:
    assigned: dict[tuple[int, str], tuple[str, float]] = {}
    left_rows: dict[int, tuple[str, float]] = {}
    right_rows: dict[int, tuple[str, float]] = {}
    for lead, confidence, box, source in hits:
        x0, y0, x1, y1 = box
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        row = int(np.argmin(np.abs(np.asarray(row_baselines) - center_y)))
        if abs(row_baselines[row] - center_y) > 0.55 * np.median(np.diff(row_baselines)):
            continue
        target = left_rows if center_x < image_width * 0.5 else right_rows
        expected = _LIMB_LEADS if target is left_rows else _CHEST_LEADS
        if row < len(expected) and expected[row] == lead:
            if row not in target or confidence > target[row][1]:
                target[row] = (lead, confidence)

    inferred: set[str] = set()
    if left_rows and right_rows:
        for row, expected in enumerate(_LIMB_LEADS):
            if row not in left_rows:
                left_rows[row] = (expected, 0.45)
                inferred.add(expected)
        for row, expected in enumerate(_CHEST_LEADS):
            if row not in right_rows:
                right_rows[row] = (expected, 0.45)
                inferred.add(expected)
    for row, (lead, confidence) in left_rows.items():
        assigned[(row, "left")] = (lead, confidence)
    for row, (lead, confidence) in right_rows.items():
        assigned[(row, "right")] = (lead, confidence)
    return assigned, inferred


def _select_calibration_rows(
    pulses: Sequence[PulseDetection],
) -> list[PulseDetection]:
    """Keep row-aligned calibration marks rather than arbitrary waveform peaks."""
    if not pulses:
        return []
    median_width = float(np.median([pulse.width for pulse in pulses]))
    x_tolerance = max(3.0, median_width * 1.5)
    candidates = []
    for anchor in pulses:
        aligned = [
            pulse for pulse in pulses if abs(pulse.x - anchor.x) <= x_tolerance
        ]
        row_clusters: list[list[PulseDetection]] = []
        for pulse in sorted(aligned, key=lambda mark: (mark.baseline_y, mark.x)):
            cluster = next(
                (
                    candidate
                    for candidate in row_clusters
                    if abs(
                        pulse.baseline_y
                        - float(np.median([item.baseline_y for item in candidate]))
                    )
                    <= max(
                        pulse.height,
                        float(np.median([item.height for item in candidate])),
                    )
                ),
                None,
            )
            if cluster is None:
                row_clusters.append([pulse])
            else:
                cluster.append(pulse)
        representatives = [
            max(
                cluster,
                key=lambda mark: (
                    mark.confidence,
                    -abs(mark.x - float(np.median([item.x for item in aligned]))),
                ),
            )
            for cluster in row_clusters
        ]
        candidates.append(representatives)
    best = max(candidates, key=lambda rows: (len(rows), sum(row.confidence for row in rows)))
    return best if len(best) >= 6 else []


def analyze_ecg_image(
    image: Image.Image,
    embedded_text: str = "",
) -> ImageProcessingResult:
    """Correct orientation, inspect OCR/grid evidence, and digitize only observed strips."""
    original = image.convert("RGB")
    source = _to_bgr(original)
    paper, boundary_corrected = correct_document_perspective(source)

    candidates = []
    for angle in (0, 90, 180, 270):
        rotated = _rotate(paper, angle)
        spans = _run_ocr(rotated, max_side=1280, use_cls=False)
        score = _orientation_score(rotated, spans)
        candidates.append((score, angle, rotated, spans))
    candidates.sort(key=lambda entry: (entry[0], entry[1] == 0), reverse=True)
    best_score, rotation, oriented, page_spans = candidates[0]
    if max(oriented.shape[:2]) > 1280:
        page_spans = _run_ocr(oriented)
    second_score = candidates[1][0]
    enhanced = enhance_ecg_document(oriented)
    grid = _detect_document_grid(enhanced)
    detected_pulses = detect_calibration_pulses(oriented, grid.pixels_per_mm)
    row_pulses = _select_calibration_rows(detected_pulses)
    pulses = tuple(row_pulses)
    extra_spans = _ocr_label_columns(oriented, row_pulses)
    all_spans = tuple(page_spans) + tuple(extra_spans)
    text = " ".join(span.text for span in all_spans)
    speed, gain, calibration_confidence = _parse_calibration(
        text, all_spans, embedded_text
    )
    if speed is not None and gain is not None and len(pulses) >= 6:
        calibration_confidence = min(
            calibration_confidence,
            float(np.mean([pulse.confidence for pulse in pulses])),
        )
    hits = _explicit_lead_hits(extra_spans, oriented.shape[1], oriented.shape[0])
    if not hits:
        hits = _explicit_lead_hits(page_spans, oriented.shape[1], oriented.shape[0])

    row_pulses = row_pulses[:6]
    row_baselines = [pulse.baseline_y for pulse in row_pulses]
    layout_labels, inferred = _infer_layout_labels(
        hits,
        row_baselines,
        oriented.shape[1],
    ) if len(row_baselines) == 6 else ({}, set())

    explicit_by_lead: dict[str, float] = {}
    hits_by_lead_box: dict[str, tuple[float, float, float, float]] = {}
    for lead, confidence, box, source in hits:
        if source != "ambiguous-layout-anchor" and confidence >= 0.75:
            if lead not in explicit_by_lead or confidence > explicit_by_lead[lead]:
                explicit_by_lead[lead] = confidence
                hits_by_lead_box[lead] = box
    inferred.update(
        lead
        for lead, _ in layout_labels.values()
        if lead not in explicit_by_lead
    )
    lead_confidences = dict(explicit_by_lead)
    for lead in inferred:
        lead_confidences[lead] = 0.55

    regions: list[LeadRegion] = []
    waveforms: dict[str, np.ndarray] = {}
    durations: dict[str, float] = {}
    trace_confidences: dict[str, float] = {}
    missing_segments: dict[str, tuple[tuple[float, float], ...]] = {}
    digitization_warnings: dict[str, str] = {}
    height, width = oriented.shape[:2]
    if len(row_baselines) == 6 and grid.pixels_per_mm and speed:
        split_x = int(width * 0.5)
        left_edge = int(width * 0.065)
        right_edge = int(width * 0.94)
        for row, pulse in enumerate(row_pulses):
            previous_gap = (
                row_baselines[row] - row_baselines[row - 1] if row else None
            )
            next_gap = (
                row_baselines[row + 1] - row_baselines[row]
                if row < len(row_baselines) - 1
                else None
            )
            half_height = int(
                max(
                    12 * grid.pixels_per_mm,
                    min(
                        value for value in (previous_gap, next_gap) if value is not None
                    )
                    * 0.46,
                )
            )
            y0 = max(0, int(pulse.baseline_y) - half_height)
            y1 = min(height, int(pulse.baseline_y) + half_height)
            for side, x0, x1 in (
                (
                    "left",
                    max(pulse.x + pulse.width + int(6 * grid.pixels_per_mm), left_edge),
                    split_x - int(2 * grid.pixels_per_mm),
                ),
                (
                    "right",
                    split_x + int(6 * grid.pixels_per_mm),
                    right_edge - int(2 * grid.pixels_per_mm),
                ),
            ):
                label_info = layout_labels.get((row, side))
                if label_info is None:
                    continue
                lead, label_confidence = label_info
                label_box = hits_by_lead_box.get(lead)
                region_x0 = x0
                if (
                    label_box is not None
                    and label_box[0] < x0 + 25 * grid.pixels_per_mm
                    and label_box[2] < x1 - 10 * grid.pixels_per_mm
                ):
                    region_x0 = max(x0, int(np.ceil(label_box[2])) + 2)
                region = LeadRegion(
                    lead=lead,
                    label_source="OCR" if lead in explicit_by_lead else "layout-inferred",
                    label_confidence=label_confidence,
                    row_index=row,
                    x_start=region_x0,
                    x_end=x1,
                    y_start=y0,
                    y_end=y1,
                    baseline_y=pulse.baseline_y,
                    duration_seconds=(x1 - region_x0)
                    / (grid.pixels_per_mm * speed),
                )
                regions.append(region)
                if gain is None:
                    continue
                attempt = digitize_lead_region(
                    oriented,
                    region,
                    pixels_per_mm=grid.pixels_per_mm,
                    paper_speed_mm_s=speed,
                    gain_mm_per_mv=gain,
                    baseline_y=region.baseline_y,
                )
                durations[lead] = attempt.duration_seconds
                trace_confidences[lead] = attempt.pixel_coverage
                missing_segments[lead] = attempt.missing_segments_seconds
                if attempt.warning is not None:
                    digitization_warnings[lead] = attempt.warning
                if attempt.signal_mv is not None:
                    waveforms[lead] = attempt.signal_mv

    warnings: list[str] = []
    if not boundary_corrected:
        warnings.append(
            "A reliable four-corner page boundary was not found; perspective correction was skipped."
        )
    if best_score - second_score < 0.025:
        warnings.append(
            "Orientation scores were close; inspect the original and corrected previews."
        )
    if not grid.detected:
        warnings.append(
            "Grid periodicity did not pass the two-axis small/large-square consistency checks."
        )
    if speed is None:
        warnings.append("Paper speed was not confirmed by OCR or embedded PDF text.")
    if gain is None:
        warnings.append("Voltage gain was not confirmed by OCR or embedded PDF text.")
    if len(pulses) < 6:
        warnings.append(
            f"Only {len(pulses)} row-aligned calibration pulse candidates were confirmed; "
            "six lead rows are required."
        )
    if len(explicit_by_lead) < 12:
        warnings.append(
            f"OCR explicitly verified {len(explicit_by_lead)} unique lead labels; "
            f"{len(inferred)} additional labels were inferred from the six-by-two layout."
        )
    short_leads = [
        f"{region.lead} ({region.duration_seconds:.2f} s)"
        for region in regions
        if region.duration_seconds < 10.0
    ]
    if short_leads:
        warnings.append(
            "The printed lead strips do not each contain 10 seconds: "
            + ", ".join(short_leads)
            + ". Missing samples are not repeated or fabricated."
        )
    if len(waveforms) != 12:
        warnings.append(
            f"Digitized waveform coverage is available for {len(waveforms)} of all twelve standard leads."
        )
    for lead, gaps in missing_segments.items():
        if gaps:
            warnings.append(
                f"{lead}: {len(gaps)} waveform gap(s) remain missing; "
                "their samples were not interpolated."
            )

    full_signal = None
    complete_regions = len(regions) == 12 and set(durations) == set(MODEL_LEADS)
    exact_ten_seconds = complete_regions and all(
        durations[lead] >= 10.0 and len(waveforms.get(lead, ())) >= 5000
        for lead in MODEL_LEADS
    )
    explicit_labels = (
        len(explicit_by_lead) == 12
        and all(explicit_by_lead.get(lead, 0.0) >= 0.75 for lead in MODEL_LEADS)
    )
    confirmed_calibration = (
        speed == 25.0
        and gain == 10.0
        and calibration_confidence >= 0.8
        and len(pulses) >= 6
    )
    if (
        exact_ten_seconds
        and explicit_labels
        and confirmed_calibration
        and grid.detected
        and set(waveforms) == set(MODEL_LEADS)
        and all(np.isfinite(waveforms[lead]).all() for lead in MODEL_LEADS)
        and all(trace_confidences.get(lead, 0.0) >= 0.95 for lead in MODEL_LEADS)
    ):
        full_signal = np.column_stack([waveforms[lead][:5000] for lead in MODEL_LEADS])
    else:
        warnings.append(
            "Complete automated model inference is disabled: a validated 5000-sample, "
            "500 Hz, 12-lead, 10-second, finite mV signal was not reconstructed."
        )

    return ImageProcessingResult(
        original_image=original,
        enhanced_image=Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)),
        rotation_degrees=rotation,
        orientation_score=best_score,
        orientation_margin=float(best_score - second_score),
        ocr_text="\n".join(span.text for span in all_spans),
        ocr_confidence=(
            float(np.mean([span.confidence for span in all_spans]))
            if all_spans
            else 0.0
        ),
        ocr_spans=all_spans,
        explicit_leads=tuple(
            lead for lead in MODEL_LEADS if lead in explicit_by_lead
        ),
        inferred_leads=tuple(lead for lead in MODEL_LEADS if lead in inferred),
        lead_confidences=lead_confidences,
        paper_speed_mm_s=speed,
        gain_mm_per_mv=gain,
        calibration_confidence=calibration_confidence,
        grid=grid,
        calibration_pulses=pulses,
        lead_regions=tuple(regions),
        lead_waveforms=waveforms,
        lead_durations=durations,
        lead_trace_confidences=trace_confidences,
        lead_missing_segments=missing_segments,
        lead_digitization_warnings=digitization_warnings,
        reconstructed_signal=full_signal,
        warnings=tuple(warnings),
    )
