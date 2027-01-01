"""Local OpenCV/OCR inspection and conservative ECG paper digitization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
    confidence: float = 0.0
    failure_reason: str | None = None
    major_grid_px: float | None = None
    major_grid_confidence: float = 0.0
    detector_method: str = "global"
    distortion_detected: bool = False
    local_accepted_tiles: int = 0
    local_total_tiles: int = 0
    local_spacing_cv: float | None = None
    local_grid_diagnostics: Mapping[str, Any] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class LocalGridTile:
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    small_x_px: float | None
    small_y_px: float | None
    large_x_px: float | None
    large_y_px: float | None
    conf_x: float
    conf_y: float
    axis_conf: float
    ratio_x: float | None
    ratio_y: float | None
    is_five_to_one: bool
    accepted: bool
    reject_reason: str | None


@dataclass(frozen=True)
class LocalGridAnalysis:
    tiles: tuple[LocalGridTile, ...]
    grid_rows: int
    grid_cols: int
    accepted_count: int
    rejected_count: int
    local_pixels_per_mm_median: float | None
    spacing_cv_x: float | None
    spacing_cv_y: float | None
    distortion_fraction: float | None
    distortion_detected: bool
    confidence_map: np.ndarray
    spatial_confidence: float
    diagnostic_overlay: Image.Image | None = None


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
    is_rhythm_strip: bool = False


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
    trace_x_start: int = 0
    trace_pixel_y: np.ndarray | None = None
    extraction_method: str = "greedy"
    extraction_confidence: float = 0.0
    diagnostics: Mapping[str, Any] | None = field(default=None, compare=False)
    region: LeadRegion | None = None
    trace_pixel_x: np.ndarray | None = None
    signal_pixels: np.ndarray | None = None
    signal_mv_per_column: np.ndarray | None = None
    sampling_rate_hz: float | None = None
    pixels_per_mm: float | None = None
    paper_speed_mm_s: float | None = None
    gain_mm_per_mv: float | None = None
    calibration_confidence: float | None = None
    calibration_status: str = "unavailable"
    processing_status: str = "failed"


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
    boundary_corrected: bool = False
    detected_layout: str = "unconfirmed"
    explicit_lead_confidences: Mapping[str, float] = None  # type: ignore[assignment]
    inferred_lead_confidences: Mapping[str, float] = None  # type: ignore[assignment]
    rhythm_strips: tuple[str, ...] = ()
    rhythm_durations: Mapping[str, float] = None  # type: ignore[assignment]
    rhythm_waveforms: Mapping[str, np.ndarray] = None  # type: ignore[assignment]
    orientation_confirmed: bool = False
    deskew_degrees: float = 0.0
    candidate_pulses: tuple[PulseDetection, ...] = ()
    diagnostic_images: Mapping[str, Image.Image] = None  # type: ignore[assignment]
    printed_measurements: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    preprocessing_diagnostics: Mapping[str, Any] = field(default_factory=dict)
    lead_digitizations: Mapping[str, DigitizationResult] = field(default_factory=dict)
    lead_extraction_confidences: Mapping[str, float] = field(default_factory=dict)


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
_LAYOUT_6X2_ROW_PAIRED_COLS = (
    ("I", "II", "III", "V1", "V2", "V3"),
    ("AVR", "AVL", "AVF", "V4", "V5", "V6"),
)
_LAYOUT_3X4_COLS = (
    ("I", "II", "III"),
    ("AVR", "AVL", "AVF"),
    ("V1", "V2", "V3"),
    ("V4", "V5", "V6"),
)
_SPEED_PATTERN = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*m\s*m(?:\s*[/\\|:!lI]\s*|\s+(?:per|1)\s+|\s+)(?:s|sec(?:ond)?s?)(?![a-z])",
    re.IGNORECASE,
)
_GAIN_PATTERN = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*m\s*m(?:\s*[/\\|:!lI1]\s*1?|\s+(?:per\s+)?1?\s*)\s*m\s*v(?![a-z])",
    re.IGNORECASE,
)
_PRINTED_MEASUREMENT_PATTERNS = {
    "HR_bpm": re.compile(
        r"\b(?:HEART\s*RATE|H\s*R)\b\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:BPM)?",
        re.IGNORECASE,
    ),
    "PR_ms": re.compile(
        r"\bP\s*R\b\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:MS)?",
        re.IGNORECASE,
    ),
    "QRS_ms": re.compile(
        r"\bQ\s*R\s*S\b\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:MS)?",
        re.IGNORECASE,
    ),
    # Check QTc before QT so a corrected value is not read as an uncorrected QT.
    "QTc_ms": re.compile(
        r"\bQ\s*T\s*C\b\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:MS)?",
        re.IGNORECASE,
    ),
    "QT_ms": re.compile(
        r"\bQ\s*T\b\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:MS)?",
        re.IGNORECASE,
    ),
    "Axis_deg": re.compile(
        r"\bAXIS\b\s*[:=]?\s*(-?\d{1,3}(?:\.\d+)?)\s*(?:°|DEG)?",
        re.IGNORECASE,
    ),
}
_PRINTED_PUNCT_TRANSLATION = str.maketrans(
    {
        "\uff1a": ":",  # full-width colon
        "\uff1d": "=",  # full-width equals
        "\uff0d": "-",  # full-width hyphen-minus
        "\u2212": "-",  # Unicode minus sign
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u00a0": " ",  # non-breaking space
        "\u3000": " ",  # ideographic space
    }
)
_PRINTED_MEASUREMENT_RANGES = {
    "HR_bpm": (20.0, 250.0),
    "PR_ms": (60.0, 500.0),
    "QRS_ms": (40.0, 300.0),
    "QT_ms": (150.0, 800.0),
    "QTc_ms": (150.0, 850.0),
    "Axis_deg": (-180.0, 180.0),
}
_PRINTED_MEASUREMENT_UNITS = {
    "HR_bpm": "bpm",
    "PR_ms": "ms",
    "QRS_ms": "ms",
    "QT_ms": "ms",
    "QTc_ms": "ms",
    "Axis_deg": "deg",
}


def _parse_printed_measurements(
    spans: Sequence[OCRSpan],
    *,
    minimum_confidence: float = 0.65,
) -> dict[str, dict[str, Any]]:
    """Extract explicitly labeled printed values while retaining OCR provenance.

    These values remain unverified OCR text. They are never converted into
    waveform measurements and do not participate in model-input validation.
    """
    measurements: dict[str, dict[str, Any]] = {}
    for span in _merge_same_line_spans(spans):
        if span.confidence < minimum_confidence:
            continue
        normalized_text = span.text.translate(_PRINTED_PUNCT_TRANSLATION).upper()
        for metric, pattern in _PRINTED_MEASUREMENT_PATTERNS.items():
            match = pattern.search(normalized_text)
            if match is None:
                continue
            try:
                value = float(match.group(1))
            except (TypeError, ValueError):
                continue
            lower, upper = _PRINTED_MEASUREMENT_RANGES[metric]
            if not lower <= value <= upper:
                continue
            current = measurements.get(metric)
            if current is None or span.confidence > current["ocr_confidence"]:
                measurements[metric] = {
                    "value": value,
                    "unit": _PRINTED_MEASUREMENT_UNITS[metric],
                    "ocr_confidence": float(span.confidence),
                    "source": "printed_OCR_unverified",
                    "source_text": span.text,
                    "status": "unverified_text_extraction",
                    "requires_review": True,
                }
    return measurements


def crop_ecg_image(
    image: Image.Image,
    *,
    left_pct: float = 0.0,
    top_pct: float = 0.0,
    right_pct: float = 0.0,
    bottom_pct: float = 0.0,
) -> Image.Image:
    """Apply percentage margin crops safely before orientation/digitization."""
    rgb = image.convert("RGB")
    left_f = float(np.clip(left_pct, 0.0, 45.0)) / 100.0
    top_f = float(np.clip(top_pct, 0.0, 45.0)) / 100.0
    right_f = float(np.clip(right_pct, 0.0, 45.0)) / 100.0
    bottom_f = float(np.clip(bottom_pct, 0.0, 45.0)) / 100.0
    if left_f + right_f >= 0.9 or top_f + bottom_f >= 0.9:
        raise ValueError("Crop margins leave less than 10% of the ECG image.")
    width, height = rgb.size
    x0 = int(round(width * left_f))
    y0 = int(round(height * top_f))
    x1 = max(x0 + 16, int(round(width * (1.0 - right_f))))
    y1 = max(y0 + 16, int(round(height * (1.0 - bottom_f))))
    return rgb.crop((x0, y0, min(width, x1), min(height, y1)))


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


def _quad_is_usable(points: np.ndarray, width: int, height: int) -> bool:
    source = _ordered_corners(points)
    tl, tr, br, bl = source
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    if min(w_top, w_bot, h_left, h_right) < 100.0:
        return False
    aspect = max(w_top, w_bot) / max(1.0, min(h_left, h_right))
    if not (0.35 <= aspect <= 3.5):
        return False
    # Skip warping if the quad is already essentially the full image frame (avoids moire aliasing).
    margin = max(18.0, min(width, height) * 0.025)
    full_frame = np.asarray([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    quad_area = float(cv2.contourArea(source))
    if float(np.max(np.abs(source - full_frame))) <= margin or quad_area >= width * height * 0.955:
        return False
    return True


def correct_document_perspective(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Warp a dominant four-sided paper boundary; retain input if ambiguous."""
    height_img, width_img = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image_area = float(height_img * width_img)
    candidates: list[tuple[float, np.ndarray]] = []

    def _quad_separates_paper_from_background(quad: np.ndarray) -> bool:
        pts = np.round(quad).astype(np.int32)
        mask = np.zeros((height_img, width_img), dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)
        pad_px = max(14, min(height_img, width_img) // 45)
        k_small = np.ones((max(5, pad_px // 2 | 1), max(5, pad_px // 2 | 1)), dtype=np.uint8)
        k_big = np.ones((max(9, pad_px * 2 | 1), max(9, pad_px * 2 | 1)), dtype=np.uint8)
        outer = cv2.subtract(cv2.dilate(mask, k_big), cv2.dilate(mask, k_small))
        inner = cv2.subtract(cv2.erode(mask, k_small), cv2.erode(mask, k_big))
        out_vals = gray[outer > 0]
        in_vals = gray[inner > 0]
        if out_vals.size < 100 or in_vals.size < 100:
            return False
        mean_out = float(np.mean(out_vals))
        mean_in = float(np.mean(in_vals))
        return (mean_in - mean_out) >= 25.0 or mean_out <= 125.0

    def _extract_quad(contour: np.ndarray, *, check_bg: bool = False) -> np.ndarray | None:
        perimeter = cv2.arcLength(contour, True)
        for eps in (0.02, 0.03, 0.045, 0.06):
            polygon = cv2.approxPolyDP(contour, eps * perimeter, True)
            if len(polygon) == 4 and cv2.isContourConvex(polygon):
                quad = polygon.reshape(4, 2).astype(np.float32)
                if _quad_is_usable(quad, width_img, height_img) and (
                    not check_bg or _quad_separates_paper_from_background(quad)
                ):
                    return quad
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        contour_area = float(cv2.contourArea(contour))
        if hull_area > 0 and contour_area / hull_area >= 0.85:
            hull_perim = cv2.arcLength(hull, True)
            for eps in (0.02, 0.035, 0.05, 0.065):
                polygon = cv2.approxPolyDP(hull, eps * hull_perim, True)
                if len(polygon) == 4 and cv2.isContourConvex(polygon):
                    quad = polygon.reshape(4, 2).astype(np.float32)
                    if _quad_is_usable(quad, width_img, height_img) and (
                        not check_bg or _quad_separates_paper_from_background(quad)
                    ):
                        return quad
        return None

    # 1. Illumination-normalized edges handle shadows and minor folds on photographed sheets.
    sigma = max(18.0, min(height_img, width_img) * 0.06)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm_gray = cv2.divide(gray, np.maximum(bg, 1), scale=215)
    for source_gray in (gray, norm_gray):
        blurred = cv2.GaussianBlur(source_gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 110)
        closed_edges = cv2.morphologyEx(
            cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1),
            cv2.MORPH_CLOSE,
            np.ones((5, 5), dtype=np.uint8),
        )
        for mode in (cv2.RETR_EXTERNAL, cv2.RETR_LIST):
            contours, _ = cv2.findContours(closed_edges, mode, cv2.CHAIN_APPROX_SIMPLE)
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
                area = float(cv2.contourArea(contour))
                if area < image_area * 0.22:
                    continue
                quad = _extract_quad(contour, check_bg=True)
                if quad is not None:
                    candidates.append((area, quad))

    # 2. Bright-paper segmentation fallback for sheets photographed against darker surfaces.
    if not candidates:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        paper_score = cv2.subtract(hsv[..., 2], (hsv[..., 1] // 3))
        blurred_score = cv2.GaussianBlur(paper_score, (9, 9), 0)
        dark_floor = float(np.percentile(blurred_score, 12))
        bright_top = float(np.percentile(blurred_score, 85))
        if dark_floor <= 115.0 and (bright_top - dark_floor) >= 55.0:
            paper_mask = cv2.threshold(
                blurred_score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )[1]
            close_k = max(11, (min(height_img, width_img) // 60) | 1)
            kernel = np.ones((close_k, close_k), dtype=np.uint8)
            paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, kernel)
            paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(
                paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
                area = float(cv2.contourArea(contour))
                if not (image_area * 0.25 <= area <= image_area * 0.94):
                    continue
                quad = _extract_quad(contour, check_bg=True)
                if quad is not None:
                    candidates.append((area, quad))
                else:
                    rect = cv2.minAreaRect(contour)
                    rect_area = float(rect[1][0] * rect[1][1])
                    if rect_area > 0 and area / rect_area >= 0.80:
                        box = cv2.boxPoints(rect).astype(np.float32)
                        if (
                            np.all(box[:, 0] >= -width_img * 0.05)
                            and np.all(box[:, 0] <= width_img * 1.05)
                            and np.all(box[:, 1] >= -height_img * 0.05)
                            and np.all(box[:, 1] <= height_img * 1.05)
                            and _quad_is_usable(box, width_img, height_img)
                            and _quad_separates_paper_from_background(np.clip(box, [0, 0], [width_img - 1, height_img - 1]))
                        ):
                            candidates.append((area, np.clip(box, [0, 0], [width_img - 1, height_img - 1])))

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


def _estimate_and_deskew(
    image: np.ndarray,
    *,
    max_angle_deg: float = 9.0,
) -> tuple[np.ndarray, float]:
    """Correct camera tilt (-max_angle_deg..+max_angle_deg) when strong long lines align.

    Uses expanded canvas for tilts > 9 degrees so waveform edges are not clipped,
    and falls back to the input image if sharpness or ink retention degrades.
    """
    height, width = image.shape[:2]
    if min(height, width) < 200:
        return image, 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sigma = max(14.0, min(height, width) * 0.04)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=220)
    grid_map = np.clip(255.0 - _grid_strength_map(image) * 3.0, 0.0, 255.0).astype(np.uint8)
    angles: list[float] = []
    lengths: list[float] = []
    for src_gray in (norm, grid_map):
        edges = cv2.Canny(cv2.GaussianBlur(src_gray, (3, 3), 0), 30, 105)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 720.0,
            threshold=max(55, min(width, height) // 11),
            minLineLength=max(45, int(min(width, height) * 0.08)),
            maxLineGap=max(6, int(min(width, height) * 0.012)),
        )
        if lines is None:
            continue
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = [float(v) for v in line]
            dx, dy = x2 - x1, y2 - y1
            seg_len = float(np.hypot(dx, dy))
            if seg_len < 30.0:
                continue
            raw_deg = float(np.degrees(np.arctan2(dy, dx)))
            # Fold near-horizontal and near-vertical angles into [-45, 45].
            folded = ((raw_deg + 45.0) % 90.0) - 45.0
            if abs(folded) <= max_angle_deg:
                angles.append(folded)
                lengths.append(seg_len)
    min_lines = 12 if max_angle_deg > 9.0 else 10
    if len(angles) < min_lines:
        return image, 0.0
    angle_arr = np.asarray(angles, dtype=np.float64)
    weight_arr = np.asarray(lengths, dtype=np.float64)
    order = np.argsort(angle_arr)
    cum_w = np.cumsum(weight_arr[order])
    skew_deg = float(angle_arr[order][np.searchsorted(cum_w, cum_w[-1] * 0.5)])
    spread = float(np.sqrt(np.average((angle_arr - skew_deg) ** 2, weights=weight_arr)))
    max_spread = 2.4 if max_angle_deg > 9.0 else 1.9
    if not (0.45 <= abs(skew_deg) <= max_angle_deg and spread <= max_spread):
        return image, 0.0

    def _axis_sharpness(bgr_img: np.ndarray) -> float:
        g = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_local = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma, sigmaY=sigma)
        hi_gray = np.clip(bg_local - g, 0.0, 255.0)
        bf = bgr_img.astype(np.float32)
        red_ch = np.clip(bf[..., 2] - 0.55 * bf[..., 1] - 0.45 * bf[..., 0], 0.0, 255.0)
        bg_rc = cv2.GaussianBlur(red_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
        hi_pink = np.clip(red_ch - bg_rc, 0.0, 255.0) * 2.5
        combined_hi = np.maximum(hi_gray, hi_pink)
        return float(np.var(combined_hi.mean(axis=0)) + np.var(combined_hi.mean(axis=1)))

    def _dark_ink_count(bgr_img: np.ndarray) -> int:
        g = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        return int(np.count_nonzero(g < 110))

    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, skew_deg, 1.0)
    if abs(skew_deg) > 9.0:
        cos_a = abs(float(matrix[0, 0]))
        sin_a = abs(float(matrix[0, 1]))
        new_w = int(round(height * sin_a + width * cos_a))
        new_h = int(round(height * cos_a + width * sin_a))
        matrix[0, 2] += (new_w / 2.0) - center[0]
        matrix[1, 2] += (new_h / 2.0) - center[1]
        out_size = (new_w, new_h)
    else:
        out_size = (width, height)

    rotated = cv2.warpAffine(
        image,
        matrix,
        out_size,
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if _axis_sharpness(rotated) < _axis_sharpness(image) * 1.02:
        return image, 0.0
    orig_ink = _dark_ink_count(image)
    if orig_ink >= 500 and _dark_ink_count(rotated) < orig_ink * 0.90:
        return image, 0.0
    return rotated, skew_deg


def _highpass_profile(profile: np.ndarray, *, window: int | None = None) -> np.ndarray:
    arr = profile.astype(np.float64)
    default_win = max(25, min(221, int(round(len(arr) * 0.12)) | 1))
    win = max(5, int(window) | 1) if window is not None else default_win
    if win >= len(arr):
        return arr - float(np.mean(arr))
    padded = np.pad(arr, win // 2, mode="edge")
    kernel = np.ones(win, dtype=np.float64) / float(win)
    trend = np.convolve(padded, kernel, mode="valid")
    return arr - trend[: len(arr)]


def _subpixel_peak(autocorrelation: np.ndarray, index: int) -> float:
    if 1 <= index < len(autocorrelation) - 1:
        y0 = float(autocorrelation[index - 1])
        y1 = float(autocorrelation[index])
        y2 = float(autocorrelation[index + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-9:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 0.49:
                return float(index + delta)
    return float(index)


def _profile_autocorrelation(profile: np.ndarray, *, window: int | None = None) -> np.ndarray | None:
    hp = _highpass_profile(profile, window=window)
    centered = hp - float(np.mean(hp))
    if len(centered) < 40 or float(np.std(centered)) < 1e-6:
        return None
    spectrum = np.fft.rfft(centered)
    autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=len(centered))
    autocorrelation /= max(float(autocorrelation[0]), 1e-12)
    return autocorrelation


def _spacing_from_autocorrelation(autocorrelation: np.ndarray | None) -> tuple[float | None, float, float | None]:
    if autocorrelation is None:
        return None, 0.0, None
    maximum = min(48, len(autocorrelation) // 12)
    if maximum <= 4:
        return None, 0.0, None
    peak_candidates = [
        lag
        for lag in range(2, maximum)
        if autocorrelation[lag] >= autocorrelation[lag - 1]
        and autocorrelation[lag] >= autocorrelation[lag + 1]
        and (
            float(autocorrelation[lag])
            - float(
                np.min(
                    autocorrelation[
                        max(1, lag - (1 if lag <= 3 else 2)) : min(len(autocorrelation), lag + 3)
                    ]
                )
            )
        )
        >= (0.04 if lag <= 3 else 0.06)
    ]
    if not peak_candidates:
        return None, 0.0, None

    def _peak_prominence(lag: int) -> float:
        lo = max(1, lag - (1 if lag <= 3 else 2))
        hi = min(len(autocorrelation), lag + 3)
        return float(autocorrelation[lag]) - float(np.min(autocorrelation[lo:hi]))

    def _candidate_score(lag: int) -> float:
        lo5 = max(lag + 1, int(round(4.6 * lag)))
        hi5 = min(len(autocorrelation), int(round(5.4 * lag)) + 1)
        harmonic = max(
            (float(autocorrelation[idx]) for idx in range(lo5, hi5)),
            default=0.0,
        )
        return float(autocorrelation[lag]) + 0.45 * max(0.0, harmonic)

    def _is_major_5mm_impostor(lag: int) -> bool:
        if lag < 10 or (lag / 5.0) < 1.9:
            return False
        k5 = int(round(5.0 * lag))
        k2 = int(round(2.0 * lag))
        k3 = int(round(3.0 * lag))
        k4 = int(round(4.0 * lag))
        if k5 >= len(autocorrelation):
            return False
        # On authentic 2-level ECG paper, the 5x major grid rebounds above 3x/4x minor lags.
        # When `lag` is already the 5 mm box, 2*lag / 3*lag / 4*lag decay past `5*lag`.
        return (
            float(autocorrelation[k2]) > float(autocorrelation[k5]) * 1.01
            and float(autocorrelation[k3]) >= float(autocorrelation[k5]) * 0.98
            and float(autocorrelation[k4]) >= float(autocorrelation[k5]) * 0.99
        )

    # Never pick a 2x/3x/5x harmonic multiple as the 1 mm small square when its fundamental exists.
    fundamental_candidates = [
        lag
        for lag in peak_candidates
        if not any(
            sub < lag
            and (
                (
                    3.9 <= (lag / float(sub)) <= 6.1
                    and float(autocorrelation[sub]) >= 0.04
                    and _peak_prominence(sub) >= 0.02
                )
                or (
                    (1.82 <= (lag / float(sub)) <= 2.18 or 2.80 <= (lag / float(sub)) <= 3.20)
                    and float(autocorrelation[sub]) >= max(0.14, float(autocorrelation[lag]) * 0.55)
                    and _peak_prominence(sub) >= 0.05
                )
            )
            for sub in peak_candidates
        )
    ]
    pool = fundamental_candidates or peak_candidates
    non_impostors = [lag for lag in pool if not _is_major_5mm_impostor(lag)]
    if non_impostors:
        pool = non_impostors
    else:
        # If the dominant peak appears to be a 5 mm major grid, check its exact 1/5 sub-grid harmonic.
        recovered = []
        for lag in pool:
            sub_center = int(round(lag / 5.0))
            for cand in range(max(2, sub_center - 1), min(lag - 1, sub_center + 2)):
                if cand in peak_candidates:
                    recovered.append(cand)
        if not recovered:
            return None, float(np.clip(max(autocorrelation[p] for p in pool), 0.0, 1.0)), None
        pool = recovered

    small_idx = max(pool, key=_candidate_score)
    small_val = float(autocorrelation[small_idx])
    local_valley = float(
        np.min(
            autocorrelation[
                max(1, small_idx - (1 if small_idx <= 3 else 2)) : min(len(autocorrelation), small_idx + 3)
            ]
        )
    )
    small_confidence = float(np.clip(small_val, 0.0, 1.0))
    if small_val - local_valley < (0.04 if small_idx <= 3 else 0.06) or small_confidence < 0.14:
        peak_fallback = float(np.clip(max(autocorrelation[p] for p in peak_candidates), 0.0, 1.0))
        return None, max(small_confidence, peak_fallback), None
    small = _subpixel_peak(autocorrelation, small_idx)
    # Keep candidate search consistent with the 3.9x–6.1x consistency gate below.
    # This changes the search interval only; the dual-axis and confidence gates remain.
    large_lo = max(int(round(3.9 * small)), small_idx + 2)
    large_hi = min(int(round(6.1 * small)) + 1, len(autocorrelation) // 3)
    large_candidates = list(range(large_lo, large_hi))
    large_idx = (
        max(large_candidates, key=lambda lag: float(autocorrelation[lag]))
        if large_candidates
        else None
    )
    large_confidence = float(autocorrelation[large_idx]) if large_idx is not None else 0.0
    if large_idx is None or large_confidence < 0.22:
        return small, small_confidence, None
    combined_conf = float(
        np.clip(
            max(small_confidence, 0.50 * small_confidence + 0.50 * large_confidence)
            if small_val >= 0.14 and large_confidence >= 0.35
            else small_confidence,
            0.0,
            1.0,
        )
    )
    return small, combined_conf, _subpixel_peak(autocorrelation, large_idx)


def _recover_1mm_under_major(
    profiles: Sequence[np.ndarray],
    major_lag: int,
) -> tuple[float | None, float, float | None]:
    """Use small-window highpass to uncover 1 mm grid spacing masked by 5 mm negative lobes."""
    wide_acs = [ac for ac in (_profile_autocorrelation(p) for p in profiles) if ac is not None]
    if wide_acs and 5 * major_lag < len(wide_acs[0]):
        mean_k4 = float(np.mean([float(ac[4 * major_lag]) for ac in wide_acs]))
        mean_k5 = float(np.mean([float(ac[5 * major_lag]) for ac in wide_acs]))
        if mean_k5 >= 0.45 and mean_k5 > mean_k4:
            return None, 0.0, None
    target_sub = max(2, int(round(major_lag / 5.0)))
    win = max(5, min(11, int(round(major_lag * 0.30)) | 1))
    acs = []
    for prof in profiles:
        ac = _profile_autocorrelation(prof, window=win)
        if ac is not None:
            acs.append(ac)
    if not acs:
        return None, 0.0, None
    avg_ac = np.mean(np.stack(acs, axis=0), axis=0)
    lo = max(2, target_sub - 1)
    hi = min(len(avg_ac) - 2, major_lag - 1, target_sub + 2)
    best_lag = None
    best_prom = 0.0
    for cand in range(lo, hi):
        if (
            avg_ac[cand] >= avg_ac[cand - 1]
            and avg_ac[cand] >= avg_ac[cand + 1]
            and avg_ac[cand] >= 0.12
            and (2 * cand >= len(avg_ac) or avg_ac[2 * cand] >= -0.02)
        ):
            valley_lo = max(1, cand - (1 if cand <= 3 else 2))
            valley_hi = min(len(avg_ac), cand + 3)
            prom = float(avg_ac[cand]) - float(np.min(avg_ac[valley_lo:valley_hi]))
            if prom >= 0.14 and prom > best_prom:
                best_prom = prom
                best_lag = cand
    if best_lag is None:
        return None, 0.0, None
    sub_small = _subpixel_peak(avg_ac, best_lag)
    # Require agreement within ~15% of exact major_lag / 5 so spurious peaks are rejected.
    if abs(sub_small * 5.0 - float(major_lag)) / float(major_lag) > 0.18:
        return None, 0.0, None
    # Verify wide-scale major peak exists.
    major_conf = (
        float(np.mean([float(ac[major_lag]) for ac in wide_acs]))
        if wide_acs and major_lag < len(wide_acs[0])
        else 0.65
    )
    sub_conf = float(np.clip(0.50 * min(1.0, best_prom) + 0.50 * major_conf, 0.0, 1.0))
    return sub_small, sub_conf, float(major_lag)


def _spacing_from_profile(profile: np.ndarray) -> tuple[float | None, float, float | None]:
    res = _spacing_from_autocorrelation(_profile_autocorrelation(profile))
    if res[0] is not None:
        return res
    ac = _profile_autocorrelation(profile)
    if ac is not None:
        # Check if a strong 5 mm major peak exists in [10..60] hiding a weak 1 mm grid.
        max_m = min(64, len(ac) // 6)
        maj_cands = [
            lag
            for lag in range(10, max_m)
            if ac[lag] >= 0.45 and ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1]
        ]
        if maj_cands:
            fund_maj = [
                lag
                for lag in maj_cands
                if not any(
                    sub < lag and (1.82 <= lag / float(sub) <= 2.18 or 2.80 <= lag / float(sub) <= 3.20)
                    for sub in maj_cands
                )
            ] or maj_cands
            maj_lag = max(fund_maj, key=lambda l: float(ac[l]))
            rec = _recover_1mm_under_major((profile,), maj_lag)
            if rec[0] is not None:
                return rec[0], max(rec[1], float(res[1]) * 0.5 + 0.5 * rec[1]), rec[2]
    return res


def _band_spacing(grid_strength: np.ndarray, *, axis: int) -> tuple[float | None, float, float | None]:
    """Compute band-averaged autocorrelation so minor folds/tilt do not cancel 1 mm peaks."""
    full_profile = grid_strength.mean(axis=axis)
    best = _spacing_from_profile(full_profile)
    orth_len = grid_strength.shape[axis]
    if orth_len < 160:
        return best
    band_profiles = []
    ac_list = []
    for start in (0.05, 0.28, 0.52, 0.72):
        lo = int(orth_len * start)
        hi = min(orth_len, lo + int(orth_len * 0.22))
        if hi - lo < 24:
            continue
        band = grid_strength[lo:hi, :] if axis == 0 else grid_strength[:, lo:hi]
        prof = band.mean(axis=axis)
        band_profiles.append(prof)
        ac = _profile_autocorrelation(prof)
        if ac is not None:
            ac_list.append(ac)
    if len(ac_list) >= 2:
        avg_ac = np.mean(np.stack(ac_list, axis=0), axis=0)
        band_res = _spacing_from_autocorrelation(avg_ac)
        if band_res[0] is None and band_profiles:
            max_m = min(64, len(avg_ac) // 6)
            maj_cands = [
                lag
                for lag in range(10, max_m)
                if avg_ac[lag] >= 0.45 and avg_ac[lag] >= avg_ac[lag - 1] and avg_ac[lag] >= avg_ac[lag + 1]
            ]
            if maj_cands:
                fund_maj = [
                    lag
                    for lag in maj_cands
                    if not any(
                        sub < lag and (1.82 <= lag / float(sub) <= 2.18 or 2.80 <= lag / float(sub) <= 3.20)
                        for sub in maj_cands
                    )
                ] or maj_cands
                maj_lag = max(fund_maj, key=lambda l: float(avg_ac[l]))
                rec = _recover_1mm_under_major(band_profiles, maj_lag)
                if rec[0] is not None:
                    band_res = (rec[0], rec[1], rec[2])
        if band_res[0] is not None and (
            best[0] is None
            or (band_res[2] is not None and best[2] is None)
            or band_res[1] > best[1]
        ):
            return band_res
    return best


def _grid_strength_map(image: np.ndarray) -> np.ndarray:
    """Isolate ECG grid lines while suppressing uneven shadows and heavy dark waveforms."""
    bgr_f = image.astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sigma = max(12.0, min(gray.shape) * 0.035)
    bg_gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    dark_raw = np.clip(bg_gray - gray, 0.0, 255.0)
    dark_rel = np.clip(dark_raw / np.maximum(bg_gray, 28.0) * 240.0, 0.0, 255.0)
    dark_resp = np.maximum(dark_raw, dark_rel * np.clip((dark_raw - 1.0) / 3.0, 0.0, 1.0))

    red_dom = np.clip(
        bgr_f[..., 2] - 0.55 * bgr_f[..., 1] - 0.45 * bgr_f[..., 0],
        0.0,
        255.0,
    )
    bg_red = cv2.GaussianBlur(red_dom, (0, 0), sigmaX=sigma, sigmaY=sigma)
    pink_raw = np.clip(red_dom - bg_red, 0.0, 255.0)
    pink_rel = np.clip(pink_raw / np.maximum(bg_gray, 28.0) * 240.0, 0.0, 255.0)
    pink_resp = np.maximum(pink_raw, pink_rel * np.clip((pink_raw - 0.8) / 2.5, 0.0, 1.0))
    pink_scaled = pink_resp * 2.8

    # Preserve full-resolution green/luminance grid lines even under JPEG 4:2:0 chroma subsampling,
    # while masking out dark neutral ECG waveforms, printed text, and anti-aliased halos.
    has_pink_grid = float(np.percentile(pink_resp, 98.5)) >= 3.5 and float(np.mean(pink_resp > 1.2)) >= 0.03
    k3 = np.ones((3, 3), dtype=np.uint8)
    if has_pink_grid:
        k5 = np.ones((5, 5), dtype=np.uint8)
        green = bgr_f[..., 1]
        bg_green = cv2.GaussianBlur(cv2.dilate(green, k5), (0, 0), sigmaX=sigma, sigmaY=sigma)
        dark_green = np.clip(bg_green - green, 0.0, 255.0)
        red = bgr_f[..., 2]
        bg_red_ch = cv2.GaussianBlur(cv2.dilate(red, k5), (0, 0), sigmaX=sigma, sigmaY=sigma)
        dark_red = np.clip(bg_red_ch - red, 0.0, 255.0)
        red_drop_rel = dark_red / np.maximum(bg_red_ch, 40.0)
        green_drop_rel = dark_green / np.maximum(bg_green, 40.0)
        neutral_ink_core = (
            ((dark_red > 50.0) & (dark_green > 50.0) & ((red - green) <= 14.0))
            | ((red_drop_rel > 0.40) & (green_drop_rel > 0.40) & ((red - green) <= 18.0))
        )
        neutral_ink_halo = (
            (cv2.dilate(neutral_ink_core.astype(np.uint8), k3) > 0)
            & (dark_red >= 24.0)
            & (dark_green >= 24.0)
            & ((red - green) <= 14.0)
        )
        ink_mask = neutral_ink_core | neutral_ink_halo
        lum_rel = np.clip(dark_green / np.maximum(bg_green, 28.0) * 240.0, 0.0, 255.0)
        lum_grid = np.where(~ink_mask, np.maximum(dark_green, lum_rel * np.clip((dark_green - 1.0) / 3.0, 0.0, 1.0)), 0.0)
        pink_masked = np.where(~neutral_ink_core, pink_scaled * 0.25, 0.0)
        combined = np.maximum(pink_masked, lum_grid)
    else:
        # Include green/blue/cyan thermal grid chroma contrast relative to red channel first
        # so dark-ink suppression never removes genuine chromatic cool-grid strokes.
        cool_dom = np.clip(
            0.5 * bgr_f[..., 1] + 0.5 * bgr_f[..., 0] - bgr_f[..., 2],
            0.0,
            255.0,
        )
        bg_cool = cv2.GaussianBlur(cool_dom, (0, 0), sigmaX=sigma, sigmaY=sigma)
        cool_resp = np.clip(cool_dom - bg_cool, 0.0, 255.0)
        dark_rel_frac = dark_raw / np.maximum(bg_gray, 40.0)
        non_cool = cool_resp < 8.0
        heavy_ink = (
            ((dark_raw > 62.0) | ((dark_raw > 38.0) & (dark_rel_frac > 0.42)))
            & non_cool
        )
        ink_halo = (
            (cv2.dilate(heavy_ink.astype(np.uint8), k3) > 0)
            & (dark_raw > 28.0)
            & non_cool
        )
        # Attenuate heavy non-grid ink strokes and halos in grayscale/cool thermal prints.
        trace_suppress = (dark_raw <= 52.0) & (dark_rel_frac <= 0.36) & (~heavy_ink) & (~ink_halo)
        combined = np.where(trace_suppress, dark_resp, 0.0)
        cool_masked = np.where((~heavy_ink) & (~ink_halo), cool_resp * 2.6, 0.0)
        combined = np.maximum(combined, cool_masked)

    active = combined[combined > 3.0]
    if active.size:
        grid_ref = float(np.percentile(active, 72))
        cap = float(np.clip(grid_ref * 1.90, 66.0, 78.0))
    else:
        cap = 66.0
    return np.clip(combined, 0.0, cap)


def _local_spacing_variation(
    grid_strength: np.ndarray,
    axis: int,
    threshold: float,
) -> float | None:
    length = grid_strength.shape[axis]
    measurements = []
    for start in np.linspace(0.12, 0.78, 4):
        begin = int(start * length)
        end = min(length, begin + int(length * 0.18))
        crop = grid_strength[:, begin:end] if axis == 1 else grid_strength[begin:end, :]
        profile = np.clip(crop, 0.0, max(threshold * 2.0, 30.0)).mean(axis=0 if axis == 1 else 1)
        spacing, confidence, _ = _spacing_from_profile(profile)
        if spacing is not None and confidence >= 0.25:
            measurements.append(spacing)
    if len(measurements) < 2:
        return None
    return float(np.std(measurements) / np.mean(measurements))


def _detect_ecg_grid_global(
    image: np.ndarray,
    *,
    grid_strength: np.ndarray | None = None,
) -> GridMetrics:
    """Use global morphology and periodicity on both axes to qualify ECG grid pitch."""
    if grid_strength is None:
        grid_strength = _grid_strength_map(image)
    p98 = float(np.percentile(grid_strength, 98))
    scale_factor = 180.0 / max(p98, 18.0)
    norm_gray = np.clip(255.0 - grid_strength * scale_factor, 0.0, 255.0).astype(np.uint8)
    binary = cv2.adaptiveThreshold(
        norm_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        5,
    )
    # Bridge tiny blur/fold breaks before measuring continuous horizontal/vertical lines.
    h_closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((1, 5), dtype=np.uint8))
    v_closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 1), dtype=np.uint8))
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(12, image.shape[1] // 48), 1)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(12, image.shape[0] // 38))
    )
    horizontal_lines = cv2.morphologyEx(h_closed, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(v_closed, cv2.MORPH_OPEN, vertical_kernel)
    horizontal_count = int(np.count_nonzero(horizontal_lines.sum(axis=1)))
    vertical_count = int(np.count_nonzero(vertical_lines.sum(axis=0)))

    x_small, x_conf, x_large = _band_spacing(grid_strength, axis=0)
    y_small, y_conf, y_large = _band_spacing(grid_strength, axis=1)
    spacing_consistent = (
        x_small is not None
        and y_small is not None
        and abs(x_small - y_small) / max(x_small, y_small) <= 0.22
    )
    major_consistent = (
        x_large is not None
        and y_large is not None
        and 3.9 <= x_large / x_small <= 6.1
        and 3.9 <= y_large / y_small <= 6.1
    ) if spacing_consistent else False
    morphology_support = min(
        1.0,
        min(horizontal_count, vertical_count) / 80.0,
    )
    raw_axis_conf = min(x_conf, y_conf)
    raw_combined = raw_axis_conf * (0.65 + 0.35 * morphology_support)
    failures: list[str] = []
    if x_small is None or y_small is None:
        failures.append("missing periodic 1 mm grid peaks on one or both axes")
    elif not spacing_consistent:
        failures.append(
            f"axis spacing mismatch (horizontal {y_small:.2f} px vs vertical {x_small:.2f} px)"
        )
    if spacing_consistent and not major_consistent:
        failures.append("5x major-grid harmonics were not confirmed on both axes")
    if horizontal_count < 20 or vertical_count < 20:
        failures.append(
            f"insufficient continuous grid lines (H={horizontal_count}, V={vertical_count}, need >=20)"
        )
    if raw_combined < 0.45:
        failures.append(f"low grid periodicity score ({raw_combined:.0%} < 45%)")

    detected = bool(
        spacing_consistent
        and major_consistent
        and raw_combined >= 0.45
        and horizontal_count >= 20
        and vertical_count >= 20
    )
    # Keep headline confidence aligned with validation status so unconfirmed grids never show 89%.
    calibrated_confidence = (
        float(raw_combined)
        if detected
        else float(min(0.44, raw_combined * 0.55))
    )
    failure_reason = "; ".join(failures) if not detected and failures else None
    thresh_local = float(np.clip(np.percentile(grid_strength, 75), 10.0, 50.0))
    distortion_values = [
        value
        for value in (
            _local_spacing_variation(grid_strength, axis=0, threshold=thresh_local),
            _local_spacing_variation(grid_strength, axis=1, threshold=thresh_local),
        )
        if value is not None
    ]
    distortion = float(np.mean(distortion_values)) if distortion_values else None
    pixels_per_mm = (
        float((x_small + y_small) / 2.0) if detected and x_small and y_small else None
    )
    major_grid_px = None
    major_grid_conf = 0.0
    if not detected and horizontal_count >= 20 and vertical_count >= 20:
        def _major_square_axis(axis: int) -> tuple[float | None, float]:
            orth_len = grid_strength.shape[axis]
            profiles = [grid_strength.mean(axis=axis)]
            if orth_len >= 160:
                for st_f in (0.05, 0.28, 0.52, 0.72):
                    lo = int(orth_len * st_f)
                    hi = min(orth_len, lo + int(orth_len * 0.22))
                    if hi - lo >= 24:
                        band = grid_strength[lo:hi, :] if axis == 0 else grid_strength[:, lo:hi]
                        profiles.append(band.mean(axis=axis))
            acs = [ac for ac in (_profile_autocorrelation(p) for p in profiles) if ac is not None]
            if not acs:
                return None, 0.0
            ac = acs[0] if len(acs) == 1 else np.mean(np.stack(acs[1:], axis=0), axis=0)
            max_m = min(64, len(ac) // 6)
            maj_lags = [
                lag
                for lag in range(10, max_m)
                if ac[lag] >= 0.55 and ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1]
                and (3 * lag < len(ac) and ac[2 * lag] >= 0.45 and ac[3 * lag] >= 0.40)
            ]
            fund_maj_lags = [
                lag
                for lag in maj_lags
                if not any(
                    sub < lag and (1.82 <= lag / float(sub) <= 2.18 or 2.80 <= lag / float(sub) <= 3.20)
                    for sub in maj_lags
                )
            ] or maj_lags
            best_lag = (
                max(fund_maj_lags, key=lambda l: float(ac[l] + 0.35 * ac[2 * l]))
                if fund_maj_lags
                else None
            )
            if best_lag is None:
                return None, 0.0
            return _subpixel_peak(ac, best_lag), float(np.clip(ac[best_lag], 0.0, 1.0))

        x_maj, x_mconf = _major_square_axis(0)
        y_maj, y_mconf = _major_square_axis(1)
        if (
            x_maj is not None
            and y_maj is not None
            and abs(x_maj - y_maj) / max(x_maj, y_maj) <= 0.15
            and min(x_mconf, y_mconf) >= 0.55
        ):
            major_grid_px = float((x_maj + y_maj) / 2.0)
            major_grid_conf = float(min(x_mconf, y_mconf) * (0.65 + 0.35 * morphology_support))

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
        confidence=calibrated_confidence,
        failure_reason=failure_reason,
        major_grid_px=major_grid_px,
        major_grid_confidence=major_grid_conf,
        detector_method="global" if detected else "global_fallback",
    )


def _tile_has_genuine_five_to_one(
    profile: np.ndarray,
    small: float | None,
    large: float | None,
) -> tuple[bool, float | None]:
    """Verify a tile's major/minor peak ratio reflects a true 5:1 ECG grid.

    Rejects misleading 4:1, 3:1, or 6:1 periodic patterns while tolerating mild
    local foreshortening (4.35 <= ratio <= 5.65).
    """
    if small is None or large is None or small <= 0:
        return False, None
    ratio = float(large / small)
    if not (4.35 <= ratio <= 5.65):
        return False, ratio
    ac = _profile_autocorrelation(profile)
    if ac is None:
        return False, ratio
    lag_5 = int(round(large))
    lag_4 = int(round(4.0 * small))
    lag_3 = int(round(3.0 * small))
    if lag_5 >= len(ac) or lag_4 >= len(ac) or lag_3 >= len(ac):
        return False, ratio
    # On genuine 5:1 paper, the 5x peak rebounds noticeably above the 4x minor lag.
    if lag_5 > lag_4 and float(ac[lag_5]) < float(ac[lag_4]) - 0.02:
        return False, ratio
    return True, ratio


def _build_local_grid_overlay(
    image: np.ndarray,
    tiles: Sequence[LocalGridTile],
    confidence_map: np.ndarray,
    *,
    distortion_detected: bool,
    distortion_fraction: float | None,
    method: str,
) -> Image.Image:
    """Render tile-level grid acceptance, rejection reasons, and spatial confidence."""
    h_img, w_img = image.shape[:2]
    vis = image.copy()
    if confidence_map.shape[:2] == (h_img, w_img):
        heat = np.zeros_like(vis)
        scaled = np.clip(confidence_map * 255.0, 0, 255).astype(np.uint8)
        heat[..., 1] = scaled
        mask = confidence_map > 0.01
        if np.any(mask):
            blended = cv2.addWeighted(vis, 0.78, heat, 0.22, 0.0)
            vis[mask] = blended[mask]

    thickness = max(1, min(h_img, w_img) // 450)
    font_scale = max(0.38, min(h_img, w_img) / 2400.0)
    for tile in tiles:
        color = (40, 190, 70) if tile.accepted else (40, 70, 220)
        cv2.rectangle(vis, (tile.x0, tile.y0), (tile.x1 - 1, tile.y1 - 1), color, thickness)
        if tile.accepted and tile.small_x_px and tile.small_y_px:
            px_mm = 0.5 * (tile.small_x_px + tile.small_y_px)
            label = f"OK {px_mm:.1f}px {tile.axis_conf:.0%}"
        else:
            label = tile.reject_reason or "rejected"
        cv2.putText(
            vis,
            label,
            (tile.x0 + 6, min(tile.y1 - 6, tile.y0 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness),
        )
    accepted = sum(1 for t in tiles if t.accepted)
    cv_txt = f"{distortion_fraction:.1%}" if distortion_fraction is not None else "n/a"
    banner = (
        f"M2 {method} | accepted={accepted}/{len(tiles)} | local CV={cv_txt}"
        + (" | DISTORTION" if distortion_detected else "")
    )
    cv2.rectangle(vis, (0, 0), (w_img - 1, 28), (25, 25, 25), -1)
    cv2.putText(vis, banner, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1)
    return _resize_overlay_preview(vis)


def detect_local_ecg_grid(
    image: np.ndarray,
    *,
    grid_strength: np.ndarray | None = None,
    rows: int = 4,
    cols: int = 3,
    overlap: float = 0.30,
    build_overlay: bool = True,
) -> LocalGridAnalysis:
    """Analyze overlapping local tiles independently for 5:1 grid pitch and distortion.

    Never lowers the 0.45 confidence threshold or relaxes the 5:1 major/minor check.
    """
    h_img, w_img = image.shape[:2]
    if grid_strength is None:
        grid_strength = _grid_strength_map(image)
    conf_sum = np.zeros((h_img, w_img), dtype=np.float32)
    conf_wt = np.zeros((h_img, w_img), dtype=np.float32)

    tile_h = max(1, int(round(h_img / (rows - (rows - 1) * overlap))))
    tile_w = max(1, int(round(w_img / (cols - (cols - 1) * overlap))))
    step_y = max(1, int(round(tile_h * (1.0 - overlap)))) if rows > 1 else h_img
    step_x = max(1, int(round(tile_w * (1.0 - overlap)))) if cols > 1 else w_img

    tiles: list[LocalGridTile] = []
    accepted_x: list[float] = []
    accepted_y: list[float] = []
    accepted_confs: list[float] = []

    for r in range(rows):
        y0 = min(max(0, h_img - tile_h), r * step_y)
        y1 = min(h_img, y0 + tile_h)
        for c in range(cols):
            x0 = min(max(0, w_img - tile_w), c * step_x)
            x1 = min(w_img, x0 + tile_w)
            patch = grid_strength[y0:y1, x0:x1]
            if min(patch.shape[:2]) < 120:
                tiles.append(
                    LocalGridTile(
                        r, c, x0, y0, x1, y1,
                        None, None, None, None,
                        0.0, 0.0, 0.0, None, None,
                        False, False, "tile_too_small",
                    )
                )
                continue
            prof_x = patch.mean(axis=0)
            prof_y = patch.mean(axis=1)
            x_small, x_conf, x_large = _spacing_from_profile(prof_x)
            y_small, y_conf, y_large = _spacing_from_profile(prof_y)
            axis_conf = float(min(x_conf, y_conf))
            ok_x, ratio_x = _tile_has_genuine_five_to_one(prof_x, x_small, x_large)
            ok_y, ratio_y = _tile_has_genuine_five_to_one(prof_y, y_small, y_large)
            five_to_one = bool(ok_x and ok_y)

            reject_reason: str | None = None
            if x_small is None or y_small is None:
                reject_reason = "missing_minor"
            elif abs(x_small - y_small) / max(x_small, y_small) > 0.22:
                reject_reason = "axis_mismatch"
            elif not five_to_one:
                reject_reason = "non_5:1"
            elif axis_conf < 0.45:
                reject_reason = f"low_conf({axis_conf:.0%})"

            accepted = reject_reason is None
            if accepted and x_small is not None and y_small is not None:
                accepted_x.append(float(x_small))
                accepted_y.append(float(y_small))
                accepted_confs.append(axis_conf)
                conf_sum[y0:y1, x0:x1] += axis_conf
                conf_wt[y0:y1, x0:x1] += 1.0

            tiles.append(
                LocalGridTile(
                    r, c, x0, y0, x1, y1,
                    x_small, y_small, x_large, y_large,
                    float(x_conf), float(y_conf), axis_conf,
                    ratio_x, ratio_y, five_to_one, accepted, reject_reason,
                )
            )

    confidence_map = np.where(conf_wt > 0, conf_sum / np.maximum(conf_wt, 1.0), 0.0).astype(np.float32)
    accepted_count = len(accepted_confs)
    rejected_count = len(tiles) - accepted_count
    px_mm_median = (
        float(np.median([(x + y) / 2.0 for x, y in zip(accepted_x, accepted_y)]))
        if accepted_count >= 1
        else None
    )
    cv_x = (
        float(np.std(accepted_x) / np.mean(accepted_x))
        if len(accepted_x) >= 3 and np.mean(accepted_x) > 0
        else None
    )
    cv_y = (
        float(np.std(accepted_y) / np.mean(accepted_y))
        if len(accepted_y) >= 3 and np.mean(accepted_y) > 0
        else None
    )
    cv_vals = [v for v in (cv_x, cv_y) if v is not None]
    distortion_fraction = float(max(cv_vals)) if cv_vals else None
    distortion_detected = bool(distortion_fraction is not None and distortion_fraction > 0.08)
    spatial_conf = float(np.median(accepted_confs)) if accepted_confs else 0.0
    overlay = (
        _build_local_grid_overlay(
            image,
            tiles,
            confidence_map,
            distortion_detected=distortion_detected,
            distortion_fraction=distortion_fraction,
            method="local_tiles" if accepted_count >= 3 else "local_insufficient",
        )
        if build_overlay
        else None
    )
    return LocalGridAnalysis(
        tiles=tuple(tiles),
        grid_rows=rows,
        grid_cols=cols,
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        local_pixels_per_mm_median=px_mm_median,
        spacing_cv_x=cv_x,
        spacing_cv_y=cv_y,
        distortion_fraction=distortion_fraction,
        distortion_detected=distortion_detected,
        confidence_map=confidence_map,
        spatial_confidence=spatial_conf,
        diagnostic_overlay=overlay,
    )


def detect_ecg_grid(
    image: np.ndarray,
    *,
    include_local_overlay: bool = False,
) -> GridMetrics:
    """Detect ECG grid using local overlapping tiles with global detector fallback.

    Preserves the 0.45 confidence threshold and 5:1 harmonic checks. Withholds a
    single global ``pixels_per_mm`` value when significant perspective/curvature
    distortion is detected across local tiles.
    """
    grid_strength = _grid_strength_map(image)
    global_res = _detect_ecg_grid_global(image, grid_strength=grid_strength)
    local_res = detect_local_ecg_grid(
        image,
        grid_strength=grid_strength,
        build_overlay=include_local_overlay,
    )

    local_diag: dict[str, Any] = {
        "accepted_tiles": local_res.accepted_count,
        "total_tiles": len(local_res.tiles),
        "rejected_tiles": local_res.rejected_count,
        "local_pixels_per_mm_median": local_res.local_pixels_per_mm_median,
        "spacing_cv_x": local_res.spacing_cv_x,
        "spacing_cv_y": local_res.spacing_cv_y,
        "distortion_fraction": local_res.distortion_fraction,
        "distortion_detected": local_res.distortion_detected,
        "spatial_confidence": local_res.spatial_confidence,
        "rejected_reasons": {
            t.reject_reason: sum(1 for x in local_res.tiles if x.reject_reason == t.reject_reason)
            for t in local_res.tiles
            if t.reject_reason is not None
        },
        "overlay": local_res.diagnostic_overlay,
    }

    # Case 1: Local tiles detect genuine severe distortion (>12% CV) -> never assume one global scale.
    if (
        local_res.distortion_detected
        and local_res.distortion_fraction is not None
        and local_res.distortion_fraction > 0.12
    ):
        reason = (
            f"perspective or curvature distortion detected across local tiles "
            f"(spacing CV {local_res.distortion_fraction:.1%} > 12%); "
            "single global pixels_per_mm withheld"
        )
        return GridMetrics(
            detected=False,
            small_horizontal_px=global_res.small_horizontal_px,
            small_vertical_px=global_res.small_vertical_px,
            large_horizontal_px=global_res.large_horizontal_px,
            large_vertical_px=global_res.large_vertical_px,
            pixels_per_mm=None,
            horizontal_confidence=global_res.horizontal_confidence,
            vertical_confidence=global_res.vertical_confidence,
            distortion_fraction=local_res.distortion_fraction,
            horizontal_line_count=global_res.horizontal_line_count,
            vertical_line_count=global_res.vertical_line_count,
            confidence=min(0.44, float(global_res.confidence) * 0.55),
            failure_reason=reason,
            major_grid_px=None,
            major_grid_confidence=0.0,
            detector_method="local_distortion_rejected",
            distortion_detected=True,
            local_accepted_tiles=local_res.accepted_count,
            local_total_tiles=len(local_res.tiles),
            local_spacing_cv=local_res.distortion_fraction,
            local_grid_diagnostics=local_diag,
        )

    # Case 2: Global detector passed -> validate against local distortion and non-5:1 rejections.
    if global_res.detected:
        non_5_1_rejects = sum(1 for t in local_res.tiles if t.reject_reason == "non_5:1")
        if local_res.accepted_count == 0 and non_5_1_rejects >= 3:
            reason = (
                f"global candidate ({global_res.pixels_per_mm:.2f} px/mm) rejected by local tiles: "
                f"non-5:1 periodic pattern detected ({non_5_1_rejects}/{len(local_res.tiles)} tiles)"
                if global_res.pixels_per_mm is not None
                else f"global candidate rejected by local tiles: non-5:1 periodic pattern ({non_5_1_rejects}/{len(local_res.tiles)} tiles)"
            )
            return GridMetrics(
                detected=False,
                small_horizontal_px=global_res.small_horizontal_px,
                small_vertical_px=global_res.small_vertical_px,
                large_horizontal_px=global_res.large_horizontal_px,
                large_vertical_px=global_res.large_vertical_px,
                pixels_per_mm=None,
                horizontal_confidence=global_res.horizontal_confidence,
                vertical_confidence=global_res.vertical_confidence,
                distortion_fraction=local_res.distortion_fraction,
                horizontal_line_count=global_res.horizontal_line_count,
                vertical_line_count=global_res.vertical_line_count,
                confidence=min(0.44, float(global_res.confidence) * 0.55),
                failure_reason=reason,
                major_grid_px=None,
                major_grid_confidence=0.0,
                detector_method="local_non_5_1_rejected",
                distortion_detected=local_res.distortion_detected,
                local_accepted_tiles=local_res.accepted_count,
                local_total_tiles=len(local_res.tiles),
                local_spacing_cv=local_res.distortion_fraction,
                local_grid_diagnostics=local_diag,
            )
        if local_res.distortion_detected:
            # Moderate distortion (8%-12% CV): withhold single global px/mm for safety.
            reason = (
                f"moderate local grid distortion detected "
                f"(spacing CV {local_res.distortion_fraction:.1%} > 8%); "
                "single global pixels_per_mm withheld"
            )
            return GridMetrics(
                detected=False,
                small_horizontal_px=global_res.small_horizontal_px,
                small_vertical_px=global_res.small_vertical_px,
                large_horizontal_px=global_res.large_horizontal_px,
                large_vertical_px=global_res.large_vertical_px,
                pixels_per_mm=None,
                horizontal_confidence=global_res.horizontal_confidence,
                vertical_confidence=global_res.vertical_confidence,
                distortion_fraction=local_res.distortion_fraction,
                horizontal_line_count=global_res.horizontal_line_count,
                vertical_line_count=global_res.vertical_line_count,
                confidence=min(0.44, float(global_res.confidence) * 0.55),
                failure_reason=reason,
                major_grid_px=None,
                major_grid_confidence=0.0,
                detector_method="local_distortion_rejected",
                distortion_detected=True,
                local_accepted_tiles=local_res.accepted_count,
                local_total_tiles=len(local_res.tiles),
                local_spacing_cv=local_res.distortion_fraction,
                local_grid_diagnostics=local_diag,
            )
        return GridMetrics(
            detected=True,
            small_horizontal_px=global_res.small_horizontal_px,
            small_vertical_px=global_res.small_vertical_px,
            large_horizontal_px=global_res.large_horizontal_px,
            large_vertical_px=global_res.large_vertical_px,
            pixels_per_mm=global_res.pixels_per_mm,
            horizontal_confidence=global_res.horizontal_confidence,
            vertical_confidence=global_res.vertical_confidence,
            distortion_fraction=local_res.distortion_fraction or global_res.distortion_fraction,
            horizontal_line_count=global_res.horizontal_line_count,
            vertical_line_count=global_res.vertical_line_count,
            confidence=global_res.confidence,
            failure_reason=None,
            major_grid_px=global_res.major_grid_px,
            major_grid_confidence=global_res.major_grid_confidence,
            detector_method="global",
            distortion_detected=False,
            local_accepted_tiles=local_res.accepted_count,
            local_total_tiles=len(local_res.tiles),
            local_spacing_cv=local_res.distortion_fraction,
            local_grid_diagnostics=local_diag,
        )

    # Case 3: Global detector missed (e.g. missing grid sections / uneven shadow / mild curl),
    # but >=3 independent local tiles pass BOTH 5:1 and >=0.45 with uniform spacing (CV <= 8%).
    if (
        local_res.accepted_count >= 3
        and not local_res.distortion_detected
        and local_res.spatial_confidence >= 0.45
        and local_res.local_pixels_per_mm_median is not None
        and global_res.horizontal_line_count >= 20
        and global_res.vertical_line_count >= 20
    ):
        acc_x = [t.small_x_px for t in local_res.tiles if t.accepted and t.small_x_px is not None]
        acc_y = [t.small_y_px for t in local_res.tiles if t.accepted and t.small_y_px is not None]
        acc_lx = [t.large_x_px for t in local_res.tiles if t.accepted and t.large_x_px is not None]
        acc_ly = [t.large_y_px for t in local_res.tiles if t.accepted and t.large_y_px is not None]
        return GridMetrics(
            detected=True,
            small_horizontal_px=float(np.median(acc_y)) if acc_y else None,
            small_vertical_px=float(np.median(acc_x)) if acc_x else None,
            large_horizontal_px=float(np.median(acc_ly)) if acc_ly else None,
            large_vertical_px=float(np.median(acc_lx)) if acc_lx else None,
            pixels_per_mm=local_res.local_pixels_per_mm_median,
            horizontal_confidence=float(np.median([t.conf_y for t in local_res.tiles if t.accepted])),
            vertical_confidence=float(np.median([t.conf_x for t in local_res.tiles if t.accepted])),
            distortion_fraction=local_res.distortion_fraction,
            horizontal_line_count=global_res.horizontal_line_count,
            vertical_line_count=global_res.vertical_line_count,
            confidence=local_res.spatial_confidence,
            failure_reason=None,
            major_grid_px=None,
            major_grid_confidence=0.0,
            detector_method="local_tiles",
            distortion_detected=False,
            local_accepted_tiles=local_res.accepted_count,
            local_total_tiles=len(local_res.tiles),
            local_spacing_cv=local_res.distortion_fraction,
            local_grid_diagnostics=local_diag,
        )

    # Case 4: Safe fallback to existing global failure result with local diagnostics attached.
    return GridMetrics(
        detected=False,
        small_horizontal_px=global_res.small_horizontal_px,
        small_vertical_px=global_res.small_vertical_px,
        large_horizontal_px=global_res.large_horizontal_px,
        large_vertical_px=global_res.large_vertical_px,
        pixels_per_mm=None,
        horizontal_confidence=global_res.horizontal_confidence,
        vertical_confidence=global_res.vertical_confidence,
        distortion_fraction=local_res.distortion_fraction or global_res.distortion_fraction,
        horizontal_line_count=global_res.horizontal_line_count,
        vertical_line_count=global_res.vertical_line_count,
        confidence=global_res.confidence,
        failure_reason=global_res.failure_reason,
        major_grid_px=global_res.major_grid_px,
        major_grid_confidence=global_res.major_grid_confidence,
        detector_method="global_fallback",
        distortion_detected=local_res.distortion_detected,
        local_accepted_tiles=local_res.accepted_count,
        local_total_tiles=len(local_res.tiles),
        local_spacing_cv=local_res.distortion_fraction,
        local_grid_diagnostics=local_diag,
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
            metrics.confidence,
            min(metrics.horizontal_confidence, metrics.vertical_confidence),
            min(metrics.horizontal_line_count, metrics.vertical_line_count),
            -(metrics.distortion_fraction or 0.0),
        ),
    )


def _ink_contrast_legacy(image: np.ndarray, pixels_per_mm: float | None = 4.0) -> np.ndarray:
    """Original max-channel morphological ink contrast (preserved as fallback)."""
    ink = np.max(image, axis=2)
    k = (
        max(9, int(round(pixels_per_mm * 2.5)) | 1)
        if pixels_per_mm is not None
        else max(9, int(round(min(ink.shape[:2]) * 0.007)) | 1)
    )
    max_k = max(3, (min(ink.shape[:2]) // 2) | 1)
    k = min(k, max_k)
    if k % 2 == 0:
        k = max(3, k - 1)
    kernel = np.ones((k, k), dtype=np.uint8)
    background = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    raw = np.clip(background.astype(np.float32) - ink.astype(np.float32), 0.0, 255.0)
    rel = np.clip(raw / np.maximum(background.astype(np.float32), 32.0) * 255.0, 0.0, 255.0)
    gate = np.clip((raw - 8.0) / 14.0, 0.0, 1.0)
    blended = np.maximum(raw, rel * gate)
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _ink_contrast_lab(image: np.ndarray, pixels_per_mm: float | None = 4.0) -> np.ndarray:
    """Suppress pink grid lines and anti-aliased red halos using CIE Lab chroma."""
    legacy = _ink_contrast_legacy(image, pixels_per_mm)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum, a_ch = lab[..., 0], lab[..., 1]
    k = (
        max(9, int(round(pixels_per_mm * 2.5)) | 1)
        if pixels_per_mm is not None
        else max(9, int(round(min(lum.shape[:2]) * 0.007)) | 1)
    )
    max_k = max(3, (min(lum.shape[:2]) // 2) | 1)
    k = min(k, max_k)
    if k % 2 == 0:
        k = max(3, k - 1)
    kernel = np.ones((k, k), dtype=np.uint8)
    bg_lum = cv2.morphologyEx(lum.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(np.float32)
    bg_a = cv2.morphologyEx(a_ch.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(np.float32)
    delta_lum = np.clip(bg_lum - lum, 0.0, 255.0)

    # Suppress pink grid strokes and anti-aliased red-tinted halos while keeping dark neutral cores.
    pink_halo = (a_ch >= 136.0) & ((a_ch - np.minimum(bg_a, 134.0)) >= 4.0) & (lum >= 85.0) & (delta_lum < 140.0)
    bgr_i = image.astype(np.int16)
    pink_tint = ((bgr_i[..., 2] - bgr_i[..., 1]) >= 18) & (lum >= 75.0) & (delta_lum < 150.0)
    suppress = pink_halo | pink_tint
    rel_lum = np.clip(delta_lum / np.maximum(bg_lum, 32.0) * 255.0, 0.0, 255.0)
    gate_lum = np.clip((delta_lum - 8.0) / 14.0, 0.0, 1.0)
    lab_resp = np.maximum(delta_lum, rel_lum * gate_lum)
    out = np.where(suppress, 0.0, np.maximum(legacy.astype(np.float32), lab_resp * 0.85))
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _ink_contrast_with_meta(
    image: np.ndarray,
    pixels_per_mm: float | None = 4.0,
) -> tuple[np.ndarray, str, str | None]:
    """Return ``(contrast_map, method_used, fallback_reason)`` with safe legacy fallback."""
    legacy = _ink_contrast_legacy(image, pixels_per_mm)
    if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        return legacy, "legacy", "invalid_image_shape"
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    if float(np.percentile(lab[..., 1], 98)) < 134.0:
        return legacy, "legacy", "no_significant_pink_chroma"
    improved = _ink_contrast_lab(image, pixels_per_mm)
    # Guard against losing genuine very dark neutral waveform cores.
    dark_core = lab[..., 0] < 70
    dark_legacy = int(np.count_nonzero((legacy >= 48) & dark_core))
    dark_lab = int(np.count_nonzero((improved >= 48) & dark_core))
    if dark_legacy >= 100 and dark_lab < int(dark_legacy * 0.90):
        return legacy, "legacy", "lab_dark_core_recall_guard"
    return improved, "lab_chroma", None


def _ink_contrast(image: np.ndarray, pixels_per_mm: float | None = 4.0) -> np.ndarray:
    """Suppress pink/red grids and uneven shadows to isolate dark ECG ink."""
    contrast, _, _ = _ink_contrast_with_meta(image, pixels_per_mm)
    return contrast


def _normalize_ink_for_ocr(crop: np.ndarray) -> np.ndarray:
    """Normalize local paper illumination and suppress colored grids for OCR."""
    ink = np.max(crop, axis=2)
    sigma = max(12.0, min(ink.shape[:2]) * 0.18)
    bg = cv2.GaussianBlur(ink, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.divide(ink, np.maximum(bg, 1), scale=240)
    return cv2.copyMakeBorder(
        normalized, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255
    )


def _crop_has_ocr_ink(crop: np.ndarray, *, pixels_per_mm: float | None = None) -> bool:
    """Return True only when a crop contains enough non-grid dark ink to justify OCR."""
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return False
    max_ch = np.max(crop, axis=2).astype(np.float32)
    k = (
        max(9, int(round(pixels_per_mm * 2.5)) | 1)
        if pixels_per_mm is not None
        else max(9, int(round(min(max_ch.shape[:2]) * 0.03)) | 1)
    )
    k = min(k, max(3, (min(max_ch.shape[:2]) // 2) | 1))
    if k % 2 == 0:
        k = max(3, k - 1)
    bg_max = cv2.morphologyEx(
        max_ch.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), dtype=np.uint8)
    ).astype(np.float32)
    bgr_i = crop.astype(np.int16)
    is_pink = ((bgr_i[..., 2] - bgr_i[..., 1]) >= 12) & (max_ch >= bg_max * 0.58)
    contrast = _ink_contrast(crop, pixels_per_mm)
    ink_pixels = int(np.count_nonzero((contrast >= 36) & (~is_pink)))
    return ink_pixels >= max(12, int(crop.shape[0] * crop.shape[1] * 0.0003))


def _contrast_normalize_for_ocr(crop: np.ndarray) -> np.ndarray:
    """Stretch normalized ink contrast without diluting thresholding with border padding."""
    ink = np.max(crop, axis=2)
    sigma = max(12.0, min(ink.shape[:2]) * 0.18)
    bg = cv2.GaussianBlur(ink, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.divide(ink, np.maximum(bg, 1), scale=240)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    local = clahe.apply(normalized)
    lo = float(np.percentile(local, 2))
    hi = float(np.percentile(local, 94))
    if hi - lo >= 12.0:
        stretched = np.clip((local.astype(np.float32) - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        stretched = local
    return stretched


def _pulse_iou(a: PulseDetection, b: PulseDetection) -> float:
    x0 = max(a.x, b.x)
    y0 = max(a.y, b.y)
    x1 = min(a.x + a.width, b.x + b.width)
    y1 = min(a.y + a.height, b.y + b.height)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = float((x1 - x0) * (y1 - y0))
    union = float(a.width * a.height + b.width * b.height) - inter
    return inter / max(union, 1.0)


def _score_pulse_box(width_mm: float, height_mm: float, extra_score: float = 1.0) -> float:
    ratio_score = max(0.0, 1.0 - abs(width_mm / max(height_mm, 1e-6) - 0.5) / 0.5)
    size_score = max(
        0.0,
        1.0 - (abs(width_mm - 5.0) / 5.0 + abs(height_mm - 10.0) / 10.0) / 2.0,
    )
    return float(np.clip(0.45 * ratio_score + 0.45 * size_score + 0.10 * extra_score, 0.0, 1.0))


def _detect_connected_pulses(
    image: np.ndarray,
    pixels_per_mm: float,
) -> list[PulseDetection]:
    contrast = _ink_contrast(image, pixels_per_mm)
    thresh = float(np.clip(np.percentile(contrast, 99) * 0.32, 42.0, 78.0))
    binary = (contrast >= thresh).astype(np.uint8) * 255
    # Mildly close 1-2px breaks in photographed strokes without merging neighboring waveforms.
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    detections: list[PulseDetection] = []
    for mask in (binary, closed):
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, width, height, area in stats[1:count]:
            width_mm = width / pixels_per_mm
            height_mm = height / pixels_per_mm
            if (
                3.2 <= width_mm <= 7.8
                and 7.5 <= height_mm <= 13.0
                and area >= pixels_per_mm * pixels_per_mm * 1.8
            ):
                detections.append(
                    PulseDetection(
                        x=int(x),
                        y=int(y),
                        width=int(width),
                        height=int(height),
                        confidence=_score_pulse_box(width_mm, height_mm),
                    )
                )
    return detections


def _detect_rectangular_pulses(
    binary: np.ndarray,
    pixels_per_mm: float,
) -> list[PulseDetection]:
    """Detect baseline-connected rectangular calibration pulses via vertical risers & flat tops."""
    h_img, w_img = binary.shape[:2]
    v_h = max(4, int(round(6.2 * pixels_per_mm)))
    if v_h >= h_img:
        return []
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    dilate_w = max(2, int(round(pixels_per_mm * 0.55)))
    dilated_x = cv2.dilate(closed, np.ones((1, dilate_w), dtype=np.uint8))
    vertical = cv2.morphologyEx(dilated_x, cv2.MORPH_OPEN, np.ones((v_h, 1), dtype=np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    risers: list[tuple[int, int, int, int]] = []
    for x, y, width, height, _ in stats[1:count]:
        w_mm = width / pixels_per_mm
        h_mm = height / pixels_per_mm
        if 6.8 <= h_mm <= 13.8 and w_mm <= 3.0:
            risers.append((int(x), int(y), int(width), int(height)))
    risers.sort(key=lambda r: (r[0], r[1]))

    detections: list[PulseDetection] = []
    for idx, (lx, ly, lw, lh) in enumerate(risers):
        for rx, ry, rw, rh in risers[idx + 1 :]:
            total_w = (rx + rw) - lx
            w_mm = total_w / pixels_per_mm
            if w_mm > 7.8:
                if rx - lx > 7.8 * pixels_per_mm:
                    break
                continue
            if w_mm < 3.0:
                continue
            y_top = min(ly, ry)
            y_bot = max(ly + lh, ry + rh)
            total_h = y_bot - y_top
            h_mm = total_h / pixels_per_mm
            if not (7.5 <= h_mm <= 13.5):
                continue
            if (
                abs(ly - ry) > max(3.0, 2.5 * pixels_per_mm)
                or abs((ly + lh) - (ry + rh)) > max(3.0, 2.5 * pixels_per_mm)
            ):
                continue
            ix0 = lx + lw
            ix1 = rx
            if ix1 - ix0 < max(2, int(round(1.5 * pixels_per_mm))):
                continue
            # Check flat top bar between risers (QRS triangles leave this interior empty).
            ty0 = max(0, y_top - 1)
            ty1 = min(h_img, y_top + max(3, int(round(2.4 * pixels_per_mm))))
            top_cov = float((closed[ty0:ty1, ix0:ix1] > 0).any(axis=0).mean())
            if top_cov < 0.65:
                continue
            my0 = y_top + int(round(total_h * 0.28))
            my1 = max(my0 + 1, y_top + int(round(total_h * 0.72)))
            inner_fill = float((closed[my0:my1, ix0:ix1] > 0).mean())
            full_fill = float((closed[y_top:y_bot, lx : rx + rw] > 0).mean())
            if not (inner_fill <= 0.42 or (inner_fill >= 0.72 and full_fill >= 0.75)):
                continue
            detections.append(
                PulseDetection(
                    x=lx,
                    y=y_top,
                    width=total_w,
                    height=total_h,
                    confidence=_score_pulse_box(w_mm, h_mm, extra_score=top_cov),
                )
            )
    return detections


def _pulse_has_dark_ink(
    max_channel: np.ndarray,
    bg_max: np.ndarray,
    pulse: PulseDetection,
) -> bool:
    """Reject pink/red grid boxes mistaken for calibration pulses; verify dark neutral ink on perimeter."""
    h_img, w_img = max_channel.shape[:2]
    x0 = max(0, pulse.x - 1)
    y0 = max(0, pulse.y - 1)
    x1 = min(w_img, pulse.x + pulse.width + 1)
    y1 = min(h_img, pulse.y + pulse.height + 1)
    if x1 - x0 < 4 or y1 - y0 < 6:
        return False
    band = max(2, min(4, pulse.width // 5))
    left_slice = (bg_max[y0:y1, x0 : min(x1, x0 + band)] - max_channel[y0:y1, x0 : min(x1, x0 + band)])
    right_slice = (bg_max[y0:y1, max(x0, x1 - band) : x1] - max_channel[y0:y1, max(x0, x1 - band) : x1])
    top_slice = (bg_max[y0 : min(y1, y0 + band), x0:x1] - max_channel[y0 : min(y1, y0 + band), x0:x1])
    bg_ref = float(np.percentile(bg_max[y0:y1, x0:x1], 80))
    l_drop = float(np.percentile(left_slice, 80))
    r_drop = float(np.percentile(right_slice, 80))
    t_drop = float(np.percentile(top_slice, 80))
    rel_ok = min(l_drop, r_drop, t_drop) / max(bg_ref, 32.0) >= 0.30
    abs_ok = min(l_drop, r_drop, t_drop) >= 24.0
    return bool(rel_ok and abs_ok)


def detect_calibration_pulses(
    image: np.ndarray,
    pixels_per_mm: float | None,
) -> tuple[PulseDetection, ...]:
    """Find square 1 mV calibration marks using connected components and rectangular pulse geometry."""
    if pixels_per_mm is None or pixels_per_mm <= 0:
        return ()
    max_ch = np.max(image, axis=2).astype(np.float32)
    k = max(9, int(round(pixels_per_mm * 2.5)) | 1)
    k = min(k, max(3, (min(max_ch.shape[:2]) // 2) | 1))
    if k % 2 == 0:
        k = max(3, k - 1)
    bg_max = cv2.morphologyEx(
        max_ch.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), dtype=np.uint8)
    ).astype(np.float32)
    bgr_i = image.astype(np.int16)
    is_pink = ((bgr_i[..., 2] - bgr_i[..., 1]) >= 12) & (max_ch >= bg_max * 0.58)

    contrast = _ink_contrast(image, pixels_per_mm)
    thresh = float(np.clip(np.percentile(contrast, 99) * 0.36, 56.0, 92.0))
    binary_ink = ((contrast >= thresh) & (~is_pink)).astype(np.uint8) * 255
    detections = _detect_connected_pulses(image, pixels_per_mm)
    # A page-wide percentile can hide faint pulses on the shadowed side of a photo.
    # Re-evaluate overlapping local tiles with the same contrast and physical-size
    # limits, then let the existing dark-ink and row-alignment checks decide.
    local_h = max(180, int(round(image.shape[0] * 0.34)))
    local_w = max(180, int(round(image.shape[1] * 0.34)))
    step_y = max(1, int(round(local_h * 0.65)))
    step_x = max(1, int(round(local_w * 0.65)))
    local_contrast = _ink_contrast(image, pixels_per_mm)
    y_starts = sorted(set(range(0, max(1, image.shape[0] - local_h + 1), step_y)) | {max(0, image.shape[0] - local_h)})
    x_starts = sorted(set(range(0, max(1, image.shape[1] - local_w + 1), step_x)) | {max(0, image.shape[1] - local_w)})
    for y0 in y_starts:
        for x0 in x_starts:
            y1, x1 = min(image.shape[0], y0 + local_h), min(image.shape[1], x0 + local_w)
            tile = local_contrast[y0:y1, x0:x1]
            if tile.size == 0:
                continue
            local_thresh = float(np.clip(np.percentile(tile, 99) * 0.32, 42.0, 78.0))
            binary_tile = (tile >= local_thresh).astype(np.uint8) * 255
            count, _, stats, _ = cv2.connectedComponentsWithStats(binary_tile, connectivity=8)
            for cx, cy, cw, ch, area in stats[1:count]:
                width_mm, height_mm = cw / pixels_per_mm, ch / pixels_per_mm
                if (
                    3.2 <= width_mm <= 7.8
                    and 7.5 <= height_mm <= 13.0
                    and area >= pixels_per_mm * pixels_per_mm * 1.8
                ):
                    detections.append(
                        PulseDetection(
                            x=int(x0 + cx),
                            y=int(y0 + cy),
                            width=int(cw),
                            height=int(ch),
                            confidence=_score_pulse_box(width_mm, height_mm),
                        )
                    )
    detections.extend(_detect_rectangular_pulses(binary_ink, pixels_per_mm))
    verified = [c for c in detections if _pulse_has_dark_ink(max_ch, bg_max, c)]
    if len(verified) < 3:
        # Illumination-normalized fallback for low-contrast scans without turning shadows solid black.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sigma = max(12.0, min(gray.shape) * 0.035)
        bg_g = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        norm_g = np.clip(gray / np.maximum(bg_g, 24.0) * 235.0, 0.0, 255.0).astype(np.uint8)
        threshold = int(min(185, max(120, np.percentile(norm_g, 20) + 15)))
        binary = ((norm_g <= threshold) & (~is_pink)).astype(np.uint8) * 255
        fallback_dets = _detect_rectangular_pulses(binary, pixels_per_mm)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for x, y, width, height, area in stats[1:count]:
            width_mm = width / pixels_per_mm
            height_mm = height / pixels_per_mm
            if (
                3.2 <= width_mm <= 7.8
                and 7.5 <= height_mm <= 13.0
                and area >= pixels_per_mm * pixels_per_mm * 1.8
            ):
                fallback_dets.append(
                    PulseDetection(
                        x=int(x),
                        y=int(y),
                        width=int(width),
                        height=int(height),
                        confidence=_score_pulse_box(width_mm, height_mm),
                    )
                )
        verified.extend(c for c in fallback_dets if _pulse_has_dark_ink(max_ch, bg_max, c))

    # Deduplicate overlapping detections via IoU NMS.
    deduped: list[PulseDetection] = []
    for candidate in sorted(verified, key=lambda mark: mark.confidence, reverse=True):
        if all(_pulse_iou(candidate, kept) <= 0.35 for kept in deduped):
            deduped.append(candidate)
    deduped.sort(key=lambda mark: (mark.y, mark.x))
    return tuple(deduped)


def _normalize_lead_token(
    text: str,
    *,
    allow_label_zone_aliases: bool = False,
    allow_pulse_i_alias: bool = False,
) -> str | None:
    # Reject decimal numeric tokens (e.g. '1.1', '1.1.') before stripping punctuation.
    if re.search(r"\d\.\d", text):
        return None
    pipe_compact = re.sub(r"[^A-Za-z0-9|!]", "", text).lower()
    has_pipe = "|" in pipe_compact or "!" in pipe_compact
    compact = pipe_compact.replace("|", "").replace("!", "")
    has_lead_prefix = compact.startswith("lead")
    if has_lead_prefix and not has_pipe:
        compact = compact[4:]
        roman_ocr_aliases = {
            "l": "I",
            "1": "I",
            "il": "II",
            "li": "II",
            "ll": "II",
            "11": "II",
            "iil": "III",
            "ili": "III",
            "ill": "III",
            "lii": "III",
            "lil": "III",
            "lli": "III",
            "lll": "III",
            "111": "III",
        }
        if compact in roman_ocr_aliases:
            return roman_ocr_aliases[compact]
    if not has_pipe and compact in _LEAD_CANONICAL:
        return _LEAD_CANONICAL[compact]
    if pipe_compact in {"vi", "v|"}:
        return "V1"
    if not has_pipe and compact in {"v2", "v3", "v4", "v5", "v6"}:
        return compact.upper()
    if allow_label_zone_aliases:
        zone_aliases = {
            "il": "II",
            "li": "II",
            "ll": "II",
            "11": "II",
            "iil": "III",
            "ili": "III",
            "ill": "III",
            "lii": "III",
            "lil": "III",
            "lli": "III",
            "lll": "III",
            "111": "III",
            "av1": "AVL",
        }
        pipe_zone_aliases = {
            "i|": "II",
            "|i": "II",
            "||": "II",
            "ii|": "III",
            "|ii": "III",
            "i|i": "III",
            "||i": "III",
            "i||": "III",
            "|||": "III",
            "av|": "AVL",
            "leadav|": "AVL",
            "leadi!i": "III",
            "leadii!": "III",
            "lead!ii": "III",
            "leadi!": "II",
            "lead!i": "II",
        }
        if not has_pipe and compact in zone_aliases:
            return zone_aliases[compact]
        if pipe_compact in pipe_zone_aliases:
            return pipe_zone_aliases[pipe_compact]
    if allow_pulse_i_alias and not has_pipe and compact in {"l", "1"}:
        return "I"
    return None


def _split_ocr_span(span: OCRSpan) -> list[OCRSpan]:
    """Split multi-token spans like 'II aVL' proportionally while keeping 'Lead II' whole."""
    raw = span.text.strip()
    if not raw or _normalize_lead_token(raw) is not None:
        return [span]
    parts = [match for match in re.finditer(r"[^\s/,;]+", raw)]
    if len(parts) <= 1:
        return [span]
    # Keep paired "Lead <token>" intact.
    sub_spans: list[OCRSpan] = []
    idx = 0
    x0, y0, x1, y1 = span.box
    total_len = max(len(raw), 1)
    width = x1 - x0
    while idx < len(parts):
        tok = parts[idx]
        if tok.group(0).lower() == "lead" and idx + 1 < len(parts):
            nxt = parts[idx + 1]
            start_c, end_c = tok.start(), nxt.end()
            sub_text = raw[start_c:end_c]
            idx += 2
        else:
            start_c, end_c = tok.start(), tok.end()
            sub_text = tok.group(0)
            idx += 1
        sx0 = x0 + width * (start_c / total_len)
        sx1 = x0 + width * (end_c / total_len)
        sub_spans.append(
            OCRSpan(
                text=sub_text,
                confidence=span.confidence,
                box=(sx0, y0, sx1, y1),
                source=span.source,
            )
        )
    return sub_spans


def _merge_same_line_spans(spans: Sequence[OCRSpan]) -> list[OCRSpan]:
    """Merge horizontally adjacent OCR spans (e.g. '25' + 'mm' + '/s') keeping min confidence."""
    ordered = sorted(spans, key=lambda s: ((s.box[1] + s.box[3]) / 2.0, s.box[0]))
    merged: list[OCRSpan] = list(spans)
    for i, a in enumerate(ordered):
        ah = max(8.0, a.box[3] - a.box[1])
        acy = (a.box[1] + a.box[3]) / 2.0
        # Track 2-token and 3-token horizontal runs on the same baseline so split
        # calibration strings such as '25' + 'mm' + '/s' remain linked to OCR spans.
        chain: list[OCRSpan] = [a]
        prev = a
        for b in ordered[i + 1 : i + 12]:
            bh = max(8.0, b.box[3] - b.box[1])
            bcy = (b.box[1] + b.box[3]) / 2.0
            if abs(acy - bcy) > max(8.0, 0.55 * min(ah, bh)):
                continue
            # Order vertically aligned spans left-to-right even when the right span's
            # midpoint sits a pixel or two higher than the left span's midpoint.
            left, right = (a, b) if a.box[0] <= b.box[0] else (b, a)
            gap_pair = right.box[0] - left.box[2]
            if -6.0 <= gap_pair <= max(26.0, 2.8 * max(ah, bh)):
                merged.append(
                    OCRSpan(
                        text=f"{left.text.strip()} {right.text.strip()}",
                        confidence=float(min(left.confidence, right.confidence)),
                        box=(
                            min(left.box[0], right.box[0]),
                            min(left.box[1], right.box[1]),
                            max(left.box[2], right.box[2]),
                            max(left.box[3], right.box[3]),
                        ),
                        source=left.source,
                    )
                )
            gap_prev = b.box[0] - prev.box[2]
            prev_h = max(8.0, prev.box[3] - prev.box[1])
            if -6.0 <= gap_prev <= max(26.0, 2.8 * max(prev_h, bh)) and len(chain) < 4:
                chain.append(b)
                prev = b
                if len(chain) >= 3:
                    merged.append(
                        OCRSpan(
                            text=" ".join(tok.text.strip() for tok in chain),
                            confidence=float(min(tok.confidence for tok in chain)),
                            box=(
                                min(tok.box[0] for tok in chain),
                                min(tok.box[1] for tok in chain),
                                max(tok.box[2] for tok in chain),
                                max(tok.box[3] for tok in chain),
                            ),
                            source=a.source,
                        )
                    )
    return merged


def _explicit_lead_hits(
    spans: Sequence[OCRSpan],
    width: int,
    height: int,
    *,
    calibration_rows: Sequence[PulseDetection] = (),
) -> list[tuple[str, float, tuple[float, float, float, float], str]]:
    hits = []
    expanded: list[OCRSpan] = []
    for span in spans:
        expanded.extend(_split_ocr_span(span))
    for span in expanded:
        x0, y0, x1, y1 = span.box
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        if not (0.06 * height <= center_y <= 0.94 * height):
            continue
        left_edge_label = span.source.startswith("label-column-limb")
        min_label_x = -16.0 if left_edge_label else 0.03 * width
        if not (min_label_x <= center_x <= 0.96 * width):
            continue
        span_area = max(1.0, (x1 - x0) * (y1 - y0))
        if any(
            (
                max(0.0, min(x1, p.x + p.width) - max(x0, p.x))
                * max(0.0, min(y1, p.y + p.height) - max(y0, p.y))
            )
            / span_area
            > 0.35
            for p in calibration_rows
        ):
            continue
        in_label_zone = span.source.startswith("label-")
        near_pulse = any(
            abs(center_y - (p.y + p.height * 0.5)) <= max(p.height * 1.1, 28.0)
            and p.x <= center_x <= p.x + p.width + max(120.0, width * 0.12)
            for p in calibration_rows
        )
        lead = _normalize_lead_token(
            span.text,
            allow_label_zone_aliases=in_label_zone,
            allow_pulse_i_alias=near_pulse,
        )
        confidence = span.confidence
        source = span.source
        if lead is not None and _normalize_lead_token(span.text) is None:
            has_lead_prefix = re.sub(r"[^A-Za-z0-9]", "", span.text).lower().startswith("lead")
            # Keep bare unprefixed OCR aliases below the 0.72 explicit-confirmation gate.
            confidence = min(confidence, 0.78 if has_lead_prefix else 0.71)
        if (
            lead is None
            and span.source in {"label-column-limb", "label-column-0"}
            and re.sub(r"[^A-Za-z0-9]", "", span.text).lower() == "vl"
        ):
            lead = "AVL"
            confidence = min(confidence, 0.55)
            source = "ambiguous-layout-anchor"
        if lead is not None:
            hits.append((lead, confidence, span.box, source))
    return hits


def _has_confident_calibration_spans(spans: Sequence[OCRSpan], min_conf: float = 0.80) -> bool:
    speed_confs = [s.confidence for s in spans if _SPEED_PATTERN.search(s.text)]
    gain_confs = [s.confidence for s in spans if _GAIN_PATTERN.search(s.text)]
    return bool(speed_confs and gain_confs and max(speed_confs) >= min_conf and max(gain_confs) >= min_conf)


def _ocr_metadata_bands(image: np.ndarray) -> list[OCRSpan]:
    """Run tiled illumination-normalized, contrast-normalized, and Otsu OCR on header/middle/footer strips."""
    height, width = image.shape[:2]
    if min(height, width) < 120:
        return []
    pad = 16
    primary_bands = (
        ("metadata-header", 0, int(height * 0.24)),
        ("metadata-footer", int(height * 0.72), height),
    )
    middle_bands = (
        ("metadata-middle-lower", int(height * 0.46), int(height * 0.76)),
        ("metadata-middle-upper", int(height * 0.20), int(height * 0.50)),
    )
    spans: list[OCRSpan] = []
    # Fit standard <=1620px landscape ECG pages in one pass instead of two overlapping tiles.
    max_tile_w = 1620
    tile_step = 1320
    ink_tile_cache: dict[tuple[str, int], bool] = {}

    def _run_band(source: str, y0: int, y1: int, *, mode: str) -> list[OCRSpan]:
        crop = image[y0:y1, :]
        if crop.size == 0:
            return []
        x_starts = list(range(0, max(1, width - tile_step + 1), tile_step)) if width > max_tile_w else [0]
        if x_starts[-1] + max_tile_w < width:
            x_starts.append(max(0, width - max_tile_w))
        band_out: list[OCRSpan] = []
        for x0 in x_starts:
            key = (source, x0)
            x1 = min(width, x0 + max_tile_w) if width > max_tile_w else width
            tile = crop[:, x0:x1]
            has_ink = ink_tile_cache.get(key)
            if has_ink is None:
                has_ink = _crop_has_ocr_ink(tile)
                ink_tile_cache[key] = has_ink
            if not has_ink:
                continue
            if mode == "primary":
                prepared = _normalize_ink_for_ocr(tile)
                target_h = 400.0
                max_scaled = 2100.0
                max_scale = 2.2
            elif mode == "contrast":
                inner = _contrast_normalize_for_ocr(tile)
                prepared = cv2.copyMakeBorder(inner, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
                target_h = 460.0
                max_scaled = 2100.0
                max_scale = 2.2
            else:
                inner = _contrast_normalize_for_ocr(tile)
                otsu_inner = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
                prepared = cv2.copyMakeBorder(otsu_inner, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
                target_h = 460.0
                max_scaled = 2100.0
                max_scale = 2.2
            scale = min(max_scale, max(1.30, target_h / float(max(tile.shape[0], 1))))
            scale = min(scale, max_scaled / float(max(prepared.shape[:2])))
            scale = max(1.0, scale)
            resized = (
                cv2.resize(prepared, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                if scale > 1.05
                else prepared
            )
            raw_spans = _parse_ocr(
                _ocr_engine()(resized, use_cls=False),
                source=source,
                scale=scale if scale > 1.05 else 1.0,
                offset=(x0 - pad, y0 - pad),
            )
            band_out.extend(_merge_same_line_spans(raw_spans))
        return band_out

    for source, y0, y1 in primary_bands:
        spans.extend(_run_band(source, y0, y1, mode="primary"))
    if _has_confident_calibration_spans(spans):
        return spans

    for source, y0, y1 in middle_bands:
        spans.extend(_run_band(source, y0, y1, mode="primary"))
        if _has_confident_calibration_spans(spans):
            return spans

    for mode in ("contrast", "otsu"):
        for source, y0, y1 in (*primary_bands, *middle_bands):
            spans.extend(_run_band(source, y0, y1, mode=mode))
            if _has_confident_calibration_spans(spans):
                return spans
    return spans


def _ocr_label_columns(
    image: np.ndarray,
    calibration_rows: Sequence[PulseDetection] = (),
    layout_rows: Sequence[float] = (),
    known_spans: Sequence[OCRSpan] = (),
) -> list[OCRSpan]:
    height, width = image.shape[:2]
    spans: list[OCRSpan] = []
    directional_labels = [
        span
        for span in known_spans
        if span.confidence >= 0.72
        and len(span.text.strip()) >= 3
        and _normalize_lead_token(
            span.text, allow_label_zone_aliases=True
        ) is not None
    ]
    if (
        len(directional_labels) >= 3
        and sum(
            (span.box[3] - span.box[1]) > (span.box[2] - span.box[0]) * 1.25
            for span in directional_labels
        )
        > len(directional_labels) / 2
    ):
        return spans

    known_leads = {
        _normalize_lead_token(span.text, allow_label_zone_aliases=True)
        for span in known_spans
        if span.confidence >= 0.72
    } - {None}
    if set(MODEL_LEADS).issubset(known_leads):
        return spans

    pad = 16
    left_aligned_pulses = bool(
        calibration_rows
        and max(pulse.x for pulse in calibration_rows) <= width * 0.28
    )
    if calibration_rows and left_aligned_pulses:
        y0 = max(
            0,
            min(
                int(pulse.baseline_y - max(pulse.height * 2.4, 80.0))
                for pulse in calibration_rows
            ),
        )
        y1 = min(
            int(height * 0.92),
            max(
                max(int(pulse.baseline_y + pulse.height * 0.6) for pulse in calibration_rows)
                + (int(height * 0.24) if len(calibration_rows) == 3 else 0),
                y0 + 120,
            ),
        )
    else:
        y0, y1 = int(height * 0.10), int(height * 0.90)

    if left_aligned_pulses and len(calibration_rows) >= 10:
        pulse_left = min(pulse.x for pulse in calibration_rows)
        left_x0 = max(0, pulse_left - max(50, int(width * 0.04)))
        left_x1 = min(int(width * 0.28), max(pulse.x + pulse.width for pulse in calibration_rows) + max(110, int(width * 0.08)))
        columns: tuple[tuple[str, int, int, int, int], ...] = (
            ("label-column-limb", left_x0, left_x1, y0, y1),
        )
    elif left_aligned_pulses and len(calibration_rows) in (3, 4):
        pulse_left = min(pulse.x for pulse in calibration_rows)
        col_w = max(120, int(width * 0.11))
        c0 = max(0, pulse_left - max(45, int(width * 0.04)))
        columns = (
            ("label-column-0", c0, min(int(width * 0.27), c0 + col_w), y0, y1),
            ("label-column-1", int(width * 0.23), min(int(width * 0.50), int(width * 0.23) + col_w), y0, y1),
            ("label-column-2", int(width * 0.47), min(int(width * 0.74), int(width * 0.47) + col_w), y0, y1),
            ("label-column-3", int(width * 0.70), min(int(width * 0.97), int(width * 0.70) + col_w), y0, y1),
        )
    elif left_aligned_pulses and len(calibration_rows) >= 5:
        pulse_left = min(pulse.x for pulse in calibration_rows[:6])
        left_x0 = max(0, pulse_left - max(45, int(width * 0.04)))
        left_x1 = min(int(width * 0.27), max(pulse.x + pulse.width for pulse in calibration_rows[:6]) + max(105, int(width * 0.06)))
        right_x0 = int(width * 0.47)
        right_x1 = min(width, right_x0 + max(115, int(width * 0.08)))
        columns = (
            ("label-column-limb", left_x0, left_x1, y0, y1),
            ("label-column-chest", right_x0, right_x1, y0, y1),
        )
    else:
        columns = (
            ("label-column-limb", 0, int(width * 0.26), y0, y1),
            ("label-column-q1", int(width * 0.22), int(width * 0.50), y0, y1),
            ("label-column-chest", int(width * 0.46), int(width * 0.74), y0, y1),
            ("label-column-q3", int(width * 0.69), int(width * 0.97), y0, y1),
        )

    def _scan_crop(
        source: str,
        x0: int,
        x1: int,
        cy0: int,
        cy1: int,
        *,
        use_otsu: bool = False,
        mode: str | None = None,
        scale_override: float | None = None,
    ) -> list[OCRSpan]:
        if x1 <= x0 or cy1 <= cy0:
            return []
        crop = image[cy0:cy1, x0:x1]
        if crop.size == 0 or not _crop_has_ocr_ink(crop):
            return []
        effective_mode = mode or ("otsu" if use_otsu else "norm")
        if effective_mode == "contrast":
            inner = _contrast_normalize_for_ocr(crop)
            norm = cv2.copyMakeBorder(inner, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        elif effective_mode == "otsu":
            inner = _contrast_normalize_for_ocr(crop)
            otsu_inner = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            norm = cv2.copyMakeBorder(otsu_inner, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        else:
            norm = _normalize_ink_for_ocr(crop)
        default_scale = 2.6 if min(crop.shape[:2]) < 220 else (1.8 if min(crop.shape[:2]) < 420 else 1.45)
        target_scale = scale_override or default_scale
        target_scale = min(target_scale, 2800.0 / float(max(norm.shape[:2])))
        target_scale = max(1.0, target_scale)
        enlarged = (
            cv2.resize(norm, None, fx=target_scale, fy=target_scale, interpolation=cv2.INTER_CUBIC)
            if target_scale > 1.05
            else norm
        )
        raw_spans = _parse_ocr(
            _ocr_engine()(enlarged, use_cls=False),
            source=source,
            scale=target_scale if target_scale > 1.05 else 1.0,
            offset=(x0 - pad, cy0 - pad),
        )
        return _recognized_lead_spans(raw_spans, allow_aliases=True)

    candidate_rows = sorted(
        {float(b) for b in layout_rows}
        if layout_rows
        else {float(p.baseline_y) for p in calibration_rows}
    )
    retried_bands: list[tuple[int, int, int, int]] = []
    for source, x0, x1, cy0, cy1 in columns:
        col_spans = _scan_crop(source, x0, x1, cy0, cy1)
        unique_col_leads = {
            _normalize_lead_token(s.text, allow_label_zone_aliases=True)
            for s in col_spans
        } - {None}
        expected_per_col = 3 if len(columns) >= 4 else 6
        if (
            len(unique_col_leads) < expected_per_col
            and (cy1 - cy0) >= 720
            and not candidate_rows
        ):
            # Tile tall columns into overlapping vertical windows so RapidOCR DBNet does not downscale small labels.
            tile_h = max(420, min(620, (cy1 - cy0) // 2 + 80))
            step = max(280, tile_h - 110)
            wy = cy0
            while wy < cy1:
                wy_end = min(cy1, wy + tile_h)
                col_spans.extend(_scan_crop(source, x0, x1, wy, wy_end))
                if wy_end >= cy1:
                    break
                wy += step
        unique_col_leads = {
            _normalize_lead_token(s.text, allow_label_zone_aliases=True)
            for s in col_spans
        } - {None}
        if calibration_rows and len(unique_col_leads) < min(len(calibration_rows), 6):
            seen_leads: set[str] = set()
            for pulse in calibration_rows:
                row_y0 = max(0, int(pulse.baseline_y - max(pulse.height * 2.4, 80.0)))
                row_y1 = min(height, int(pulse.baseline_y + pulse.height * 0.5))
                in_row = [s for s in col_spans if row_y0 <= (s.box[1] + s.box[3]) / 2 <= row_y1]
                row_lead = (
                    _normalize_lead_token(in_row[0].text, allow_label_zone_aliases=True)
                    if in_row
                    else None
                )
                if row_lead is not None and in_row[0].confidence >= 0.72 and row_lead not in seen_leads:
                    seen_leads.add(row_lead)
                    continue
                if not _crop_has_ocr_ink(image[row_y0:row_y1, x0:x1]):
                    retried_bands.append((x0, x1, row_y0, row_y1))
                    continue
                row_spans = _scan_crop(source, x0, x1, row_y0, row_y1, mode="norm", scale_override=2.2)
                if not any(
                    _normalize_lead_token(s.text, allow_label_zone_aliases=True) is not None and s.confidence >= 0.72
                    for s in row_spans
                ):
                    row_spans.extend(_scan_crop(source, x0, x1, row_y0, row_y1, mode="contrast", scale_override=2.4))
                if not any(
                    _normalize_lead_token(s.text, allow_label_zone_aliases=True) is not None and s.confidence >= 0.72
                    for s in row_spans
                ):
                    row_spans.extend(_scan_crop(source, x0, x1, row_y0, row_y1, mode="otsu", scale_override=2.4))
                retried_bands.append((x0, x1, row_y0, row_y1))
                col_spans.extend(row_spans)
        spans.extend(col_spans)

    # Waveform-baseline-guided per-cell OCR fallback for 3x4 (3-4 rows) and 6x2 (6 rows).
    all_found = {
        _normalize_lead_token(s.text, allow_label_zone_aliases=True)
        for s in spans
        if s.confidence >= 0.72
    } - {None}
    if len(candidate_rows) >= 3 and len(all_found) < 12:
        row_gaps = np.diff(np.asarray(candidate_rows, dtype=float))
        default_gap = float(np.median(row_gaps)) if row_gaps.size else height * 0.20
        if len(candidate_rows) <= 5:
            fallback_cols: tuple[tuple[str, int, int], ...] = (
                ("label-column-limb", 0, int(width * 0.24)),
                ("label-column-q1", int(width * 0.22), int(width * 0.46)),
                ("label-column-chest", int(width * 0.46), int(width * 0.70)),
                ("label-column-q3", int(width * 0.69), int(width * 0.94)),
            )
        elif len(candidate_rows) <= 7:
            fallback_cols = (
                ("label-column-limb", 0, int(width * 0.24)),
                ("label-column-chest", int(width * 0.46), int(width * 0.70)),
            )
        else:
            fallback_cols = (("label-column-limb", 0, int(width * 0.24)),)

        for row_index, baseline in enumerate(candidate_rows):
            adjacent_gaps = [
                gap
                for gap in (
                    row_gaps[row_index - 1] if row_index else None,
                    row_gaps[row_index] if row_index < len(row_gaps) else None,
                )
                if gap is not None and gap > 0
            ]
            row_gap = min(adjacent_gaps) if adjacent_gaps else default_gap
            band_above = max(24, int(round(min(row_gap * 0.28, 72.0))))
            band_margin = max(6, int(round(row_gap * 0.035)))
            row_y0 = max(0, int(baseline) - band_above)
            row_y1 = min(height, max(row_y0 + 18, int(baseline) - band_margin))
            if row_y1 <= row_y0 + 16:
                continue
            for source, x0, x1 in fallback_cols:
                already_recognized = any(
                    span.confidence >= 0.72
                    and _normalize_lead_token(span.text, allow_label_zone_aliases=True) is not None
                    and x0 <= (span.box[0] + span.box[2]) / 2 <= x1
                    and row_y0 <= (span.box[1] + span.box[3]) / 2 <= row_y1
                    for span in spans
                )
                if already_recognized:
                    continue
                if any(
                    min(x1, bx1) - max(x0, bx0) >= min(x1 - x0, bx1 - bx0) * 0.6
                    and min(row_y1, by1) - max(row_y0, by0) >= min(row_y1 - row_y0, by1 - by0) * 0.6
                    for bx0, bx1, by0, by1 in retried_bands
                ):
                    continue
                if not _crop_has_ocr_ink(image[row_y0:row_y1, x0:x1]):
                    continue
                cell_spans = _scan_crop(source, x0, x1, row_y0, row_y1, mode="norm", scale_override=2.0)
                if not any(
                    s.confidence >= 0.72 and _normalize_lead_token(s.text, allow_label_zone_aliases=True) is not None
                    for s in cell_spans
                ):
                    cell_spans.extend(
                        _scan_crop(source, x0, x1, row_y0, row_y1, mode="contrast", scale_override=2.2)
                    )
                if not any(
                    s.confidence >= 0.72 and _normalize_lead_token(s.text, allow_label_zone_aliases=True) is not None
                    for s in cell_spans
                ):
                    cell_spans.extend(
                        _scan_crop(source, x0, x1, row_y0, row_y1, mode="otsu", scale_override=2.2)
                    )
                retried_bands.append((x0, x1, row_y0, row_y1))
                spans.extend(cell_spans)
    return spans


def _recognized_lead_spans(
    spans: Sequence[OCRSpan],
    *,
    allow_aliases: bool = False,
) -> list[OCRSpan]:
    kept: list[OCRSpan] = []
    for span in spans:
        for sub in _split_ocr_span(span):
            compact = re.sub(r"[^A-Za-z0-9|]", "", sub.text).lower()
            if (
                _normalize_lead_token(sub.text, allow_label_zone_aliases=allow_aliases) is not None
                or compact in {"vl", "vi", "v|"}
            ):
                kept.append(sub)
    return kept


def _parse_calibration(
    text: str,
    spans: Sequence[OCRSpan],
    embedded_text: str,
) -> tuple[float | None, float | None, float]:
    speed_spans = [
        (float(match.group(1)), float(span.confidence))
        for span in spans
        for match in [_SPEED_PATTERN.search(span.text)]
        if match is not None and float(match.group(1)) > 0.0
    ]
    gain_spans = [
        (float(match.group(1)), float(span.confidence))
        for span in spans
        for match in [_GAIN_PATTERN.search(span.text)]
        if match is not None and float(match.group(1)) > 0.0
    ]
    speed_spans.sort(key=lambda item: item[1], reverse=True)
    gain_spans.sort(key=lambda item: item[1], reverse=True)

    speed_emb_match = _SPEED_PATTERN.search(embedded_text)
    gain_emb_match = _GAIN_PATTERN.search(embedded_text)
    speed_emb = float(speed_emb_match.group(1)) if speed_emb_match else None
    gain_emb = float(gain_emb_match.group(1)) if gain_emb_match else None

    speed: float | None = speed_spans[0][0] if speed_spans else None
    if speed is None:
        text_speed = _SPEED_PATTERN.search(text)
        if text_speed is not None and float(text_speed.group(1)) > 0.0:
            speed = float(text_speed.group(1))
    if speed is None and speed_emb is not None and speed_emb > 0.0:
        speed = speed_emb

    gain: float | None = gain_spans[0][0] if gain_spans else None
    if gain is None:
        text_gain = _GAIN_PATTERN.search(text)
        if text_gain is not None and float(text_gain.group(1)) > 0.0:
            gain = float(text_gain.group(1))
    if gain is None and gain_emb is not None and gain_emb > 0.0:
        gain = gain_emb

    # Require explicit evidence for BOTH paper speed and gain; never infer one from the other.
    if speed is None or gain is None:
        return speed, gain, 0.0
    if speed_emb is not None and gain_emb is not None:
        return speed, gain, 1.0

    speed_confs = [conf for val, conf in speed_spans if abs(val - speed) < 1e-6]
    if speed_emb is not None and abs(speed_emb - speed) < 1e-6:
        speed_confs.append(1.0)
    gain_confs = [conf for val, conf in gain_spans if abs(val - gain) < 1e-6]
    if gain_emb is not None and abs(gain_emb - gain) < 1e-6:
        gain_confs.append(1.0)
    if not speed_confs or not gain_confs:
        return speed, gain, 0.0
    return speed, gain, float(min(max(speed_confs), max(gain_confs)))


def _build_waveform_cost_map(
    crop_bgr: np.ndarray,
    pixels_per_mm: float,
) -> tuple[np.ndarray, np.ndarray, float, str, str | None]:
    """Build normalized waveform ink probability map using M1 Lab preprocessing.

    Returns ``(contrast, ink_prob, threshold, ink_method, ink_fallback_reason)``.
    """
    contrast, ink_method, ink_fallback_reason = _ink_contrast_with_meta(
        crop_bgr, pixels_per_mm
    )
    thresh = float(np.clip(np.percentile(contrast, 99) * 0.32, 42.0, 78.0))
    span = max(thresh * 1.4, 20.0)
    ink_prob = np.clip(
        (contrast.astype(np.float32) - 0.55 * thresh) / span,
        0.0,
        1.0,
    )
    return contrast, ink_prob, thresh, ink_method, ink_fallback_reason


def _trace_waveform_greedy(
    contrast: np.ndarray,
    thresh: float,
    y0: int,
    pixels_per_mm: float,
) -> np.ndarray:
    """Original greedy weighted-centroid column tracer (preserved as fallback)."""
    trace_mask = contrast >= thresh
    pixel_y = np.full(trace_mask.shape[1], np.nan, dtype=np.float64)
    prev_y: float | None = None
    prev_col = -999
    max_step = max(12.0, pixels_per_mm * 10.0)
    for column in range(trace_mask.shape[1]):
        ys = np.flatnonzero(trace_mask[:, column])
        if not ys.size:
            continue
        breaks = np.flatnonzero(np.diff(ys) > 2)
        segments = np.split(ys, breaks + 1)
        centers = []
        weights = []
        for seg in segments:
            seg_w = contrast[seg, column].astype(np.float64)
            w_sum = float(seg_w.sum())
            centroid = float(np.dot(seg + y0, seg_w) / max(w_sum, 1.0))
            centers.append(centroid)
            weights.append(w_sum)
        if len(centers) == 1:
            chosen = centers[0]
        elif prev_y is not None and (column - prev_col) <= 12:
            best_idx = int(np.argmin([abs(c - prev_y) for c in centers]))
            if abs(centers[best_idx] - prev_y) <= max_step:
                chosen = centers[best_idx]
            else:
                chosen = centers[int(np.argmax(weights))]
        else:
            chosen = centers[int(np.argmax(weights))]
        pixel_y[column] = chosen
        prev_y = chosen
        prev_col = column
    return pixel_y


def _trace_waveform_viterbi(
    contrast: np.ndarray,
    ink_prob: np.ndarray,
    thresh: float,
    y0: int,
    baseline_y: float,
    pixels_per_mm: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bounded-slope Viterbi DP ridge tracker over per-column ink candidates.

    Preserves empty columns verbatim as NaN (never bridges or interpolates gaps)
    and refines tall vertical QRS runs to preserve sharp R peaks and Q/S nadirs.
    """
    trace_mask = contrast >= thresh
    n_cols = trace_mask.shape[1]
    pixel_y = np.full(n_cols, np.nan, dtype=np.float64)
    # Per active column: list of (centroid_y, seg_top_y, seg_bot_y, prob, mass, seg_height)
    col_candidates: list[list[tuple[float, float, float, float, float, float]]] = []
    active_cols: list[int] = []
    for col in range(n_cols):
        ys = np.flatnonzero(trace_mask[:, col])
        if not ys.size:
            continue
        breaks = np.flatnonzero(np.diff(ys) > 2)
        segments = np.split(ys, breaks + 1)
        cands: list[tuple[float, float, float, float, float, float]] = []
        for seg in segments:
            seg_w = contrast[seg, col].astype(np.float64)
            w_sum = float(seg_w.sum())
            centroid = float(np.dot(seg + y0, seg_w) / max(w_sum, 1.0))
            prob = float(np.max(ink_prob[seg, col]))
            seg_top = float(seg[0] + y0)
            seg_bot = float(seg[-1] + y0)
            seg_h = float(seg[-1] - seg[0] + 1)
            cands.append((centroid, seg_top, seg_bot, prob, w_sum, seg_h))
        active_cols.append(col)
        col_candidates.append(cands)

    if not active_cols:
        return pixel_y, {
            "active_columns": 0,
            "jump_count": 0,
            "sharp_apex_refinements": 0,
            "mean_ink_prob": 0.0,
            "continuity_ratio": 0.0,
            "ambiguous_columns": 0,
            "ambiguous_column_fraction": 0.0,
        }

    scale = max(float(pixels_per_mm), 1.0)
    max_slope_px = max(18.0, scale * 12.0)
    dp_costs: list[np.ndarray] = []
    backptrs: list[np.ndarray] = []

    def _unary_cost(cand: tuple[float, float, float, float, float, float]) -> float:
        centroid, _, _, prob, w_sum, _ = cand
        # Prefer strong, dense waveform strokes; gently discourage distant text/neighbor rows.
        dist_mm = abs(centroid - baseline_y) / scale
        baseline_prior = 0.025 * (dist_mm ** 1.35)
        mass_bonus = 0.35 * float(np.log1p(w_sum)) / 4.0
        return -2.4 * prob - mass_bonus + baseline_prior

    first_u = np.asarray([_unary_cost(c) for c in col_candidates[0]], dtype=np.float64)
    dp_costs.append(first_u)
    backptrs.append(np.full(len(first_u), -1, dtype=np.int32))

    for idx in range(1, len(active_cols)):
        prev_col = active_cols[idx - 1]
        cur_col = active_cols[idx]
        dx = cur_col - prev_col
        prev_cands = col_candidates[idx - 1]
        cur_cands = col_candidates[idx]
        prev_dp = dp_costs[-1]
        cur_dp = np.empty(len(cur_cands), dtype=np.float64)
        cur_bp = np.empty(len(cur_cands), dtype=np.int32)

        for j, cand in enumerate(cur_cands):
            u_j = _unary_cost(cand)
            if dx > 1:
                # After a genuine gap, restart gently from baseline without forcing
                # continuity across the missing region.
                best_prev = int(np.argmin(prev_dp))
                cur_dp[j] = float(prev_dp[best_prev]) + u_j
                cur_bp[j] = best_prev
            else:
                y_j = cand[0]
                best_cost = float("inf")
                best_prev = 0
                for p, p_cand in enumerate(prev_cands):
                    dy = abs(y_j - p_cand[0])
                    trans = 0.22 * (min(dy, max_slope_px) / scale)
                    if dy > max_slope_px:
                        trans += 12.0 + 0.5 * ((dy - max_slope_px) / scale)
                    cand_cost = float(prev_dp[p]) + trans
                    if cand_cost < best_cost:
                        best_cost = cand_cost
                        best_prev = p
                cur_dp[j] = best_cost + u_j
                cur_bp[j] = best_prev
        dp_costs.append(cur_dp)
        backptrs.append(cur_bp)

    # Backtrack optimal path across active columns only.
    chosen_idx = np.empty(len(active_cols), dtype=np.int32)
    chosen_idx[-1] = int(np.argmin(dp_costs[-1]))
    for idx in range(len(active_cols) - 2, -1, -1):
        chosen_idx[idx] = backptrs[idx + 1][chosen_idx[idx + 1]]

    chosen_probs: list[float] = []
    chosen_segs: list[tuple[int, tuple[float, float, float, float, float, float]]] = []
    for idx, col in enumerate(active_cols):
        cand = col_candidates[idx][int(chosen_idx[idx])]
        pixel_y[col] = cand[0]
        chosen_probs.append(cand[3])
        chosen_segs.append((col, cand))

    # Sharp QRS apex/nadir refinement: only refine true local centroid extrema
    # on tall vertical runs so steep side-wall columns stay accurate while true
    # R peaks and Q/S nadirs avoid centroid flattening. Never modifies NaN gaps.
    tall_thresh = max(4.0, scale * 1.1)
    centroids = [cand[0] for _, cand in chosen_segs]
    sharp_refinements = 0
    for idx, (col, cand) in enumerate(chosen_segs):
        c_y, seg_top, seg_bot, _, _, seg_h = cand
        if seg_h < tall_thresh:
            continue
        dist_top = abs(seg_top - baseline_y)
        dist_bot = abs(seg_bot - baseline_y)
        left_c = centroids[idx - 1] if idx > 0 and (col - active_cols[idx - 1] == 1) else baseline_y
        right_c = (
            centroids[idx + 1]
            if idx < len(chosen_segs) - 1 and (active_cols[idx + 1] - col == 1)
            else baseline_y
        )
        if dist_top > dist_bot + 1.0 and c_y <= left_c and c_y <= right_c:
            # Verify this really is the tip of the vertical peak (not a flat shoulder).
            if c_y < min(left_c, right_c) - 0.5 or (left_c > c_y + 1.0 or right_c > c_y + 1.0):
                pixel_y[col] = seg_top
                sharp_refinements += 1
        elif dist_bot > dist_top + 1.0 and c_y >= left_c and c_y >= right_c:
            if c_y > max(left_c, right_c) + 0.5 or (left_c < c_y - 1.0 or right_c < c_y - 1.0):
                pixel_y[col] = seg_bot
                sharp_refinements += 1

    # Continuity metrics over adjacent traced columns.
    jump_thresh = max(10.0, scale * 4.0)
    steps = 0
    jumps = 0
    for idx in range(1, len(active_cols)):
        if active_cols[idx] - active_cols[idx - 1] == 1:
            steps += 1
            if abs(pixel_y[active_cols[idx]] - pixel_y[active_cols[idx - 1]]) > jump_thresh:
                jumps += 1
    continuity = float((steps - jumps) / steps) if steps > 0 else 1.0
    mean_ink_prob = float(np.mean(chosen_probs)) if chosen_probs else 0.0
    ambiguous_columns = sum(len(candidates) > 1 for candidates in col_candidates)
    return pixel_y, {
        "active_columns": len(active_cols),
        "jump_count": jumps,
        "sharp_apex_refinements": sharp_refinements,
        "mean_ink_prob": mean_ink_prob,
        "continuity_ratio": continuity,
        "ambiguous_columns": ambiguous_columns,
        "ambiguous_column_fraction": float(ambiguous_columns / max(len(active_cols), 1)),
    }


def digitize_lead_region(
    image: np.ndarray,
    region: LeadRegion,
    *,
    pixels_per_mm: float | None = None,
    paper_speed_mm_s: float | None = None,
    gain_mm_per_mv: float | None = None,
    calibration_confidence: float | None = None,
    calibration_verified: bool | None = None,
    baseline_y: float | None = None,
    sampling_rate_hz: float = 500.0,
    method: str = "viterbi",
    local_grid_confidence: float | None = None,
) -> DigitizationResult:
    """Trace one lead and retain pixel coordinates without physical calibration.

    Physical time and voltage units require explicit calibration values and a
    verified calibration state. When calibration confidence is omitted, explicit
    values supplied directly by a caller are treated as confirmed inputs.
    """
    import time

    t_start = time.perf_counter()
    for name, value in (
        ("pixels_per_mm", pixels_per_mm),
        ("paper_speed_mm_s", paper_speed_mm_s),
        ("gain_mm_per_mv", gain_mm_per_mv),
        ("calibration_confidence", calibration_confidence),
        ("sampling_rate_hz", sampling_rate_hz),
    ):
        if value is not None and (not np.isfinite(value) or value <= 0.0):
            if name == "calibration_confidence" and value == 0.0:
                continue
            raise ValueError(f"{name} must be finite and positive when provided.")
    if calibration_confidence is not None and not 0.0 <= calibration_confidence <= 1.0:
        raise ValueError("calibration_confidence must be between 0 and 1.")
    if method not in {"viterbi", "greedy"}:
        raise ValueError("method must be 'viterbi' or 'greedy'.")

    has_text_calibration = paper_speed_mm_s is not None or gain_mm_per_mv is not None
    confidence_is_sufficient = (
        not has_text_calibration
        or calibration_confidence is None
        or calibration_confidence >= 0.8
    )
    calibration_is_verified = confidence_is_sufficient and (
        calibration_verified is None or bool(calibration_verified)
    )
    calibrated_time = (
        calibration_is_verified
        and pixels_per_mm is not None
        and paper_speed_mm_s is not None
    )
    calibrated_voltage = (
        calibration_is_verified
        and pixels_per_mm is not None
        and gain_mm_per_mv is not None
    )
    fully_calibrated = calibrated_time and gain_mm_per_mv is not None
    known_calibration = any(
        value is not None for value in (pixels_per_mm, paper_speed_mm_s, gain_mm_per_mv)
    )
    calibration_status = (
        "unverified"
        if known_calibration and not calibration_is_verified
        else "calibrated"
        if fully_calibrated
        else "partial"
        if known_calibration
        else "unavailable"
    )
    scale = float(pixels_per_mm) if pixels_per_mm is not None else 1.0
    baseline = float(region.baseline_y if baseline_y is None else baseline_y)
    x0, x1 = int(region.x_start), int(region.x_end)
    y0, y1 = int(region.y_start), int(region.y_end)
    duration = (
        max(0, x1 - x0) / (scale * float(paper_speed_mm_s))
        if calibrated_time
        else 0.0
    )

    def result(
        *,
        warning: str | None,
        coverage: float = 0.0,
        missing_segments: tuple[tuple[float, float], ...] = (),
        trace_start: int = 0,
        trace_y: np.ndarray | None = None,
        trace_x: np.ndarray | None = None,
        signal_mv: np.ndarray | None = None,
        signal_pixels: np.ndarray | None = None,
        signal_mv_per_column: np.ndarray | None = None,
        confidence: float = 0.0,
        diagnostics: Mapping[str, Any] | None = None,
        status: str = "failed",
        sampling_rate: float | None = None,
        result_duration: float | None = None,
        extraction_method: str = method,
    ) -> DigitizationResult:
        return DigitizationResult(
            signal_mv=signal_mv,
            pixel_coverage=coverage,
            duration_seconds=duration if result_duration is None else result_duration,
            missing_segments_seconds=missing_segments,
            warning=warning,
            trace_x_start=trace_start,
            trace_pixel_y=trace_y,
            extraction_method=extraction_method,
            extraction_confidence=confidence,
            diagnostics=diagnostics,
            region=region,
            trace_pixel_x=trace_x,
            signal_pixels=signal_pixels,
            signal_mv_per_column=signal_mv_per_column,
            sampling_rate_hz=sampling_rate,
            pixels_per_mm=pixels_per_mm,
            paper_speed_mm_s=paper_speed_mm_s,
            gain_mm_per_mv=gain_mm_per_mv,
            calibration_confidence=calibration_confidence,
            calibration_status=calibration_status,
            processing_status=status,
        )

    image_array = np.asarray(image)
    if image_array.ndim not in (2, 3) or image_array.shape[0] == 0 or image_array.shape[1] == 0:
        return result(warning="ECG image is empty or has an unsupported shape.")
    if not np.isfinite(baseline):
        return result(warning="Lead baseline is not finite.")
    image_height, image_width = image_array.shape[:2]
    if (
        x0 < 0 or y0 < 0 or x1 > image_width or y1 > image_height
        or x1 <= x0 or y1 <= y0
    ):
        return result(warning="Invalid lead region bounds; region is empty or outside the image.")
    crop_bgr = image_array[y0:y1, x0:x1]
    if crop_bgr.size == 0:
        return result(warning="Lead region is empty.")

    contrast, ink_prob, thresh, ink_method, ink_fallback = _build_waveform_cost_map(
        crop_bgr, scale
    )
    extraction_method = method
    fallback_reason: str | None = None
    trace_meta: dict[str, Any] = {}
    if method == "greedy":
        pixel_y = _trace_waveform_greedy(contrast, thresh, y0, scale)
    else:
        try:
            pixel_y, trace_meta = _trace_waveform_viterbi(
                contrast, ink_prob, thresh, y0, baseline, scale
            )
            extraction_method = "viterbi_dp"
        except Exception as exc:  # noqa: BLE001 - retain the legacy tracer as a safe fallback
            pixel_y = _trace_waveform_greedy(contrast, thresh, y0, scale)
            extraction_method = "greedy_fallback"
            fallback_reason = f"{type(exc).__name__}: {exc}"

    valid = np.isfinite(pixel_y)
    if not valid.any():
        return result(
            warning="No waveform trace candidates were detected.",
            extraction_method=extraction_method,
            diagnostics={
                "ink_method": ink_method,
                "ink_fallback_reason": ink_fallback,
                "fallback_reason": fallback_reason,
                "runtime_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "local_grid_confidence": local_grid_confidence,
            },
        )

    valid_indices = np.flatnonzero(valid)
    first_col, last_col = int(valid_indices[0]), int(valid_indices[-1])
    pixel_y = pixel_y[first_col:last_col + 1]
    x0 += first_col
    duration = len(pixel_y) / (scale * float(paper_speed_mm_s)) if calibrated_time else 0.0
    valid = np.isfinite(pixel_y)
    coverage = float(valid.mean())
    missing = np.flatnonzero(~valid)
    groups = (
        np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
        if missing.size
        else []
    )
    missing_pixel_ranges = tuple(
        (int(x0 + group[0]), int(x0 + group[-1] + 1))
        for group in groups
        if len(group) > 0
    )
    missing_segments = (
        tuple(
            (
                float(group[0] / (scale * float(paper_speed_mm_s))),
                float((group[-1] + 1) / (scale * float(paper_speed_mm_s))),
            )
            for group in groups
            if len(group) > 0
        )
        if calibrated_time
        else ()
    )

    if method == "greedy" or not trace_meta:
        jump_thresh = max(10.0, scale * 4.0)
        valid_indices = np.flatnonzero(valid)
        steps = sum(valid_indices[i] - valid_indices[i - 1] == 1 for i in range(1, len(valid_indices)))
        jumps = sum(
            valid_indices[i] - valid_indices[i - 1] == 1
            and abs(pixel_y[valid_indices[i]] - pixel_y[valid_indices[i - 1]]) > jump_thresh
            for i in range(1, len(valid_indices))
        )
        trace_meta = {
            "active_columns": int(valid.sum()),
            "jump_count": int(jumps),
            "sharp_apex_refinements": 0,
            "mean_ink_prob": 0.75,
            "continuity_ratio": float((steps - jumps) / steps) if steps else 1.0,
            "ambiguous_columns": 0,
            "ambiguous_column_fraction": 0.0,
        }

    clarity = 1.0 - float(trace_meta.get("ambiguous_column_fraction", 0.0))
    extraction_confidence = float(np.clip(
        0.42 * coverage
        + 0.33 * float(trace_meta.get("mean_ink_prob", 0.0))
        + 0.15 * float(trace_meta.get("continuity_ratio", 0.0))
        + 0.10 * clarity,
        0.0,
        1.0,
    ))
    runtime_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    diagnostics: dict[str, Any] = {
        "ink_method": ink_method,
        "ink_fallback_reason": ink_fallback,
        "fallback_reason": fallback_reason,
        "runtime_ms": runtime_ms,
        "gap_count": len(missing_pixel_ranges),
        "missing_segments_pixels": missing_pixel_ranges,
        "local_grid_confidence": local_grid_confidence,
        "calibration_status": calibration_status,
        "calibration_confidence": calibration_confidence,
        "trace_coordinate_units": "pixels",
        "signal_pixel_units": "baseline-relative pixels",
        "time_units": "seconds" if calibrated_time else None,
        "amplitude_units": "mV" if calibrated_voltage else "baseline-relative pixels",
        "signal_to_threshold_ratio": float(
            np.mean(contrast[np.isfinite(contrast)]) / max(thresh, 1.0)
        ),
        **trace_meta,
    }
    trace_y = pixel_y.copy()
    trace_x = np.arange(x0, x0 + len(trace_y), dtype=np.int32)
    signal_pixels = baseline - trace_y
    finite_trace = np.isfinite(trace_y)
    selected_rows = np.clip(
        np.rint(trace_y[finite_trace] - y0).astype(np.int64),
        0,
        contrast.shape[0] - 1,
    )
    selected_columns = np.flatnonzero(finite_trace)
    selected_contrast = contrast[selected_rows, selected_columns]
    background_contrast = contrast[contrast < thresh]
    if background_contrast.size:
        background_median = float(np.median(background_contrast))
        background_noise = float(
            1.4826 * np.median(np.abs(background_contrast - background_median))
        )
    else:
        background_noise = 0.0
    contrast_snr = float(np.mean(selected_contrast) / max(background_noise, 1.0))
    diagnostics["background_contrast_mad"] = background_noise
    diagnostics["contrast_snr_ratio"] = contrast_snr
    enough_columns = int(valid.sum()) >= max(10, len(pixel_y) * 0.5)
    warning = None
    if not enough_columns:
        warning = "Fewer than half of the image columns contain a trace candidate; confidence is low."
    if extraction_confidence < 0.55:
        text = f"Low extraction confidence ({extraction_confidence:.0%}); inspect the trace before use."
        warning = f"{warning} {text}".strip() if warning else text

    if not calibrated_time:
        text = (
            "Pixel-domain trace remains ordered by image columns; verified pixels/mm and paper speed "
            "are required for time sampling."
        )
        if not calibrated_voltage:
            text += " Verified pixels/mm and gain are also required for mV conversion."
        warning = f"{warning} {text}".strip() if warning else text
        return result(
            warning=warning,
            coverage=coverage,
            trace_start=x0,
            trace_y=trace_y,
            trace_x=trace_x,
            signal_pixels=signal_pixels,
            signal_mv_per_column=(
                signal_pixels / (scale * float(gain_mm_per_mv))
                if calibrated_voltage
                else None
            ),
            confidence=extraction_confidence,
            diagnostics=diagnostics,
            status=(
                "low_confidence"
                if not enough_columns or extraction_confidence < 0.55
                else "partial" if calibrated_voltage
                else "pixel_domain"
            ),
            extraction_method=extraction_method,
        )

    sample_count = int(np.floor(duration * float(sampling_rate_hz)))
    if sample_count < 2:
        return result(
            warning="Lead strip is too short to sample at the requested rate.",
            coverage=coverage,
            trace_start=x0,
            trace_y=trace_y,
            trace_x=trace_x,
            signal_pixels=signal_pixels,
            confidence=extraction_confidence,
            diagnostics=diagnostics,
            status="partial",
            extraction_method=extraction_method,
            result_duration=duration,
        )
    native_columns = np.arange(sample_count, dtype=np.float64) * (
        float(paper_speed_mm_s) * scale / float(sampling_rate_hz)
    )
    left_columns = np.clip(np.floor(native_columns).astype(np.int64), 0, len(pixel_y) - 1)
    right_columns = np.clip(np.ceil(native_columns).astype(np.int64), 0, len(pixel_y) - 1)
    left_y, right_y = pixel_y[left_columns], pixel_y[right_columns]
    can_interpolate = np.isfinite(left_y) & np.isfinite(right_y)
    sample_trace_y = np.full(sample_count, np.nan, dtype=np.float64)
    fraction = native_columns - left_columns
    sample_trace_y[can_interpolate] = (
        left_y[can_interpolate] * (1.0 - fraction[can_interpolate])
        + right_y[can_interpolate] * fraction[can_interpolate]
    )
    sample_signal_pixels = baseline - sample_trace_y
    signal_mv = (
        sample_signal_pixels / (scale * float(gain_mm_per_mv))
        if calibrated_voltage
        else None
    )
    if not calibrated_voltage:
        text = "Time-sampled pixel amplitudes are available; mV conversion is unavailable because gain was not verified."
        warning = f"{warning} {text}".strip() if warning else text
    if missing_segments:
        text = (
            f"{len(missing_segments)} waveform gap(s) remain missing; samples crossing "
            "unobserved image columns were not interpolated."
        )
        warning = f"{warning} {text}".strip() if warning else text
    finite_count = int(np.isfinite(sample_signal_pixels).sum())
    if finite_count < sample_count * 0.5:
        text = "Fewer than half of the requested samples could be traced."
        warning = f"{warning} {text}".strip() if warning else text
        status = "low_confidence"
    elif extraction_confidence < 0.55:
        status = "low_confidence"
    elif missing_segments or not calibrated_voltage:
        status = "partial"
    else:
        status = "success"
    return result(
        warning=warning,
        coverage=coverage,
        missing_segments=missing_segments,
        trace_start=x0,
        trace_y=trace_y,
        trace_x=trace_x,
        signal_mv=(
            signal_mv.astype(np.float64)
            if signal_mv is not None and status != "low_confidence"
            else None
        ),
        signal_pixels=sample_signal_pixels,
        confidence=extraction_confidence,
        diagnostics=diagnostics,
        status=status,
        sampling_rate=float(sampling_rate_hz),
        result_duration=duration,
        extraction_method=extraction_method,
    )

def _detect_banner_excluded_rows(
    bgr_roi: np.ndarray,
    ink_mask: np.ndarray,
    *,
    y_offset: int,
    full_height: int,
    ocr_spans: Sequence[OCRSpan] = (),
) -> np.ndarray:
    """Identify header/footer printed-text banner rows inside ROI coordinates."""
    roi_h, roi_w = ink_mask.shape[:2]
    excluded = np.zeros(roi_h, dtype=bool)
    if roi_h == 0 or roi_w == 0:
        return excluded
    top_limit = int(full_height * 0.21) - y_offset
    bot_start = int(full_height * 0.93) - y_offset

    # 1. Image-space text-line heuristic: printed metadata rows exhibit dense
    #    horizontal dark->light->dark transitions AND short disconnected glyph runs,
    #    unlike continuous ECG baselines (which span long horizontal runs).
    transitions = np.count_nonzero(ink_mask[:, 1:] != ink_mask[:, :-1], axis=1)
    min_text_transitions = max(18, int(round(roi_w * 0.016)))
    row_density = ink_mask.mean(axis=1)
    band_rows = np.zeros(roi_h, dtype=bool)
    if top_limit > 0:
        band_rows[: min(roi_h, top_limit)] = True
    if bot_start < roi_h:
        band_rows[max(0, bot_start) :] = True
    text_like = np.zeros(roi_h, dtype=bool)
    cand_indices = np.flatnonzero(
        band_rows & (transitions >= min_text_transitions) & (row_density >= 0.012)
    )
    max_ecg_run_px = max(22, int(round(roi_w * 0.017)))
    for r_idx in cand_indices:
        row = ink_mask[r_idx]
        nz = np.flatnonzero(row)
        if nz.size == 0:
            continue
        x_span = float(nz[-1] - nz[0]) / float(roi_w)
        padded = np.concatenate(([False], row, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        runs = ends - starts
        if runs.size > 0 and int(np.max(runs)) < max_ecg_run_px and x_span < 0.85:
            text_like[r_idx] = True
    text_band = text_like & band_rows
    if np.any(text_band):
        dilate_h = max(7, int(round(full_height * 0.012)) | 1)
        expanded = cv2.dilate(
            text_band.astype(np.uint8).reshape(-1, 1),
            np.ones((dilate_h, 1), dtype=np.uint8),
        ).ravel() > 0
        excluded |= (expanded & band_rows)

    # 2. Metadata OCR-span exclusion inside top/bottom banner zones only.
    for span in ocr_spans:
        clean = span.text.strip()
        if len(clean) < 4 or _normalize_lead_token(clean) is not None:
            continue
        sy0 = int(np.floor(span.box[1])) - y_offset - 4
        sy1 = int(np.ceil(span.box[3])) - y_offset + 4
        if sy1 <= 0 or sy0 >= roi_h:
            continue
        in_banner = (span.box[3] <= full_height * 0.22) or (span.box[1] >= full_height * 0.92)
        if in_banner:
            excluded[max(0, sy0) : min(roi_h, sy1)] = True
    return excluded


def _detect_waveform_row_baselines(
    image: np.ndarray,
    pixels_per_mm: float | None,
    *,
    ocr_spans: Sequence[OCRSpan] = (),
    return_meta: bool = False,
) -> list[float] | tuple[list[float], dict[str, Any]]:
    """Locate waveform rows, excluding printed header/footer banners with safe fallback."""
    h_img, w_img = image.shape[:2]
    y0, y1 = int(h_img * 0.06), int(h_img * 0.94)
    x0, x1 = int(w_img * 0.08), int(w_img * 0.94)
    empty_meta = {
        "method": "none",
        "banner_rows_masked": 0,
        "fallback_reason": "roi_too_small",
        "legacy_count": 0,
        "filtered_count": 0,
    }
    if y1 <= y0 + 20 or x1 <= x0 + 40:
        return ([], empty_meta) if return_meta else []
    bgr_roi = image[y0:y1, x0:x1]
    contrast = _ink_contrast(bgr_roi, pixels_per_mm).astype(np.float32)
    max_ch = np.max(bgr_roi, axis=2).astype(np.float32)
    k = (
        max(9, int(round(pixels_per_mm * 2.5)) | 1)
        if pixels_per_mm is not None
        else max(9, int(round(min(max_ch.shape[:2]) * 0.007)) | 1)
    )
    k = min(k, max(3, (min(max_ch.shape[:2]) // 2) | 1))
    if k % 2 == 0:
        k = max(3, k - 1)
    bg_max = cv2.morphologyEx(
        max_ch.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), dtype=np.uint8)
    ).astype(np.float32)
    bgr_i = bgr_roi.astype(np.int16)
    is_pink = ((bgr_i[..., 2] - bgr_i[..., 1]) >= 12) & (max_ch >= bg_max * 0.58)
    thresh = float(np.clip(np.percentile(contrast, 99) * 0.36, 48.0, 85.0))
    ink_mask = (contrast >= thresh) & (~is_pink)

    if pixels_per_mm is None:
        smooth_w = max(5, int(round(h_img * 0.008)) | 1)
        min_sep = max(12, int(round(h_img * 0.045)))
    else:
        smooth_w = max(5, int(round(pixels_per_mm * 2.5)) | 1)
        min_sep = max(12, int(round(pixels_per_mm * 10.0)))
    kernel = np.ones(smooth_w, dtype=np.float32) / float(smooth_w)

    def _find_peaks(energy: np.ndarray) -> list[float]:
        smoothed = np.convolve(energy, kernel, mode="same")
        peak_max = float(np.max(smoothed)) if smoothed.size else 0.0
        if peak_max <= 0.0:
            return []
        floor = max(0.025, peak_max * 0.24)
        found: list[int] = []
        for idx in range(1, len(smoothed) - 1):
            if smoothed[idx] >= floor and smoothed[idx] >= smoothed[idx - 1] and smoothed[idx] >= smoothed[idx + 1]:
                if found and idx - found[-1] < min_sep:
                    if smoothed[idx] > smoothed[found[-1]]:
                        found[-1] = idx
                else:
                    found.append(idx)
        return [float(y0 + p) for p in found[:12]]

    row_energy_legacy = ink_mask.mean(axis=1)
    legacy_peaks = _find_peaks(row_energy_legacy)

    banner_mask = _detect_banner_excluded_rows(
        bgr_roi,
        ink_mask,
        y_offset=y0,
        full_height=h_img,
        ocr_spans=ocr_spans,
    )
    masked_count = int(np.count_nonzero(banner_mask))
    if masked_count > 0:
        row_energy_filtered = row_energy_legacy.copy()
        row_energy_filtered[banner_mask] = 0.0
        filtered_peaks = _find_peaks(row_energy_filtered)
        if len(filtered_peaks) < 3 and len(legacy_peaks) >= 3:
            chosen = legacy_peaks
            meta = {
                "method": "legacy_fallback",
                "banner_rows_masked": masked_count,
                "fallback_reason": "banner_exclusion_removed_too_many_rows",
                "legacy_count": len(legacy_peaks),
                "filtered_count": len(filtered_peaks),
            }
        else:
            chosen = filtered_peaks
            meta = {
                "method": "banner_masked",
                "banner_rows_masked": masked_count,
                "fallback_reason": None,
                "legacy_count": len(legacy_peaks),
                "filtered_count": len(filtered_peaks),
            }
    else:
        chosen = legacy_peaks
        meta = {
            "method": "legacy_no_banner",
            "banner_rows_masked": 0,
            "fallback_reason": None,
            "legacy_count": len(legacy_peaks),
            "filtered_count": len(legacy_peaks),
        }
    return (chosen, meta) if return_meta else chosen


def _detect_layout_only_six_row_baselines(image: np.ndarray) -> list[float]:
    """Find six paired trace rows from dark-ink bands without estimating physical scale."""
    height, width = image.shape[:2]
    if height < 360 or width < 600:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    y0, y1 = int(height * 0.04), int(height * 0.97)
    x0, x1 = int(width * 0.55), int(width * 0.99)
    roi = gray[y0:y1, x0:x1]
    _, ink = cv2.threshold(
        roi,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    row_energy = np.count_nonzero(ink, axis=1).astype(np.float32) / float(ink.shape[1])
    smooth_width = max(5, int(round(height * 0.011)) | 1)
    smooth_kernel = np.ones(smooth_width, dtype=np.float32) / float(smooth_width)
    smoothed = np.convolve(row_energy, smooth_kernel, mode="same")
    floor = max(0.005, float(np.max(smoothed)) * 0.25)
    min_separation = max(12, int(round(height * 0.075)))
    candidates = [
        idx
        for idx in range(1, len(smoothed) - 1)
        if smoothed[idx] >= floor
        and smoothed[idx] >= smoothed[idx - 1]
        and smoothed[idx] >= smoothed[idx + 1]
    ]

    peaks: list[int] = []
    for idx in sorted(candidates, key=lambda item: smoothed[item], reverse=True):
        if all(abs(idx - peak) >= min_separation for peak in peaks):
            peaks.append(idx)
        if len(peaks) == 6:
            break
    if len(peaks) != 6:
        return []

    rows = np.asarray(sorted(y0 + peak for peak in peaks), dtype=float)
    gaps = np.diff(rows)
    if (
        float(rows[-1] - rows[0]) < height * 0.5
        or float(gaps[0]) < height * 0.08
        or float(np.max(gaps) / np.min(gaps)) > 1.4
        or float(np.min([smoothed[peak] for peak in peaks]))
        < float(np.max(smoothed)) * 0.35
    ):
        return []
    return rows.tolist()


def _assign_layout_regions(
    hits: Sequence[tuple[str, float, tuple[float, float, float, float], str]],
    row_pulses: Sequence[PulseDetection],
    image_width: int,
    image_height: int,
    pixels_per_mm: float | None,
    speed: float | None,
    waveform_baselines: Sequence[float] = (),
) -> tuple[str, list[LeadRegion], dict[str, float], dict[str, float], list[LeadRegion]]:
    """Detect layout from calibrated anchors or image-space row and OCR evidence.

    Image-space regions are returned without physical calibration so the UI can
    show detected anatomy. Digitization remains guarded by physical scale and
    paper calibration in ``analyze_ecg_image``.
    """
    explicit_hits = [
        (lead, conf, box, src)
        for lead, conf, box, src in hits
        if src != "ambiguous-layout-anchor" and conf >= 0.72
    ]
    explicit_by_lead: dict[str, float] = {}
    for lead, conf, _, _ in explicit_hits:
        explicit_by_lead[lead] = max(explicit_by_lead.get(lead, 0.0), conf)

    layout_only = pixels_per_mm is None
    use_pulses = len(row_pulses) >= 3
    if use_pulses:
        row_anchors: list[tuple[float, int, int]] = [
            (pulse.baseline_y, pulse.x, pulse.width) for pulse in row_pulses
        ]
    elif layout_only and len(waveform_baselines) == 6:
        row_anchors = [(by, int(image_width * 0.065), 0) for by in waveform_baselines]
    elif len(explicit_by_lead) >= 4 and len(waveform_baselines) >= 3:
        row_anchors = [(by, int(image_width * 0.065), 0) for by in waveform_baselines]
    else:
        return "unconfirmed", [], explicit_by_lead, {}, []

    row_baselines = [item[0] for item in row_anchors]
    median_gap = (
        float(np.median(np.diff(row_baselines)))
        if len(row_baselines) >= 2
        else image_height * 0.25
    )

    def _nearest_row(center_y: float) -> int | None:
        idx = int(np.argmin(np.abs(np.asarray(row_baselines) - center_y)))
        if abs(row_baselines[idx] - center_y) > 0.55 * median_gap:
            return None
        return idx

    col4_hits: dict[tuple[int, int], tuple[str, float, tuple[float, float, float, float]]] = {}
    for lead, conf, box, _ in explicit_hits:
        row = _nearest_row((box[1] + box[3]) / 2)
        if row is None or row >= 3:
            continue
        cx = (box[0] + box[2]) / 2
        col = min(3, max(0, int(cx / (image_width / 4.0))))
        if (row, col) not in col4_hits or conf > col4_hits[(row, col)][1]:
            col4_hits[(row, col)] = (lead, conf, box)

    matched_3x4 = sum(
        1
        for (r_idx, c_idx), (lead, _, _) in col4_hits.items()
        if c_idx < len(_LAYOUT_3X4_COLS)
        and r_idx < len(_LAYOUT_3X4_COLS[c_idx])
        and _LAYOUT_3X4_COLS[c_idx][r_idx] == lead
    )
    col2_map_hits: dict[tuple[int, int], tuple[str, float]] = {}
    for lead, conf, box, _ in explicit_hits:
        row = _nearest_row((box[1] + box[3]) / 2)
        if row is None or row >= 6:
            continue
        cx = (box[0] + box[2]) / 2
        col = min(1, max(0, int(cx / (image_width / 2.0))))
        if (row, col) not in col2_map_hits or conf > col2_map_hits[(row, col)][1]:
            col2_map_hits[(row, col)] = (lead, conf)
    matched_6x2 = sum(
        1
        for (r_idx, c_idx), (lead, _) in col2_map_hits.items()
        if c_idx < 2
        and r_idx < 6
        and (_LIMB_LEADS, _CHEST_LEADS)[c_idx][r_idx] == lead
    )
    has_four_col_evidence = any(col in (1, 3) for _, col in col4_hits)
    col2_hits = {
        min(1, max(0, int(((box[0] + box[2]) / 2) / (image_width / 2.0))))
        for _, _, box, _ in explicit_hits
    }

    if layout_only:
        if (
            len(row_anchors) != 6
            or len(explicit_by_lead) < 6
            or len(col2_hits) != 2
        ):
            return "unconfirmed", [], explicit_by_lead, {}, []
        main_anchors = row_anchors
        rhythm_anchors = []
        layout_name = "6x2"
        col_count = 2
    elif len(row_anchors) >= 11 and (use_pulses or len(explicit_by_lead) >= 4):
        layout_name = "12x1"
        main_anchors = row_anchors[:12]
        rhythm_anchors = row_anchors[12:]
        col_count = 1
    elif (
        (len(row_anchors) in (3, 4, 5) and (has_four_col_evidence or len({col for _, col in col4_hits}) >= 3))
        or (len(row_anchors) == 6 and has_four_col_evidence and matched_3x4 >= 5 and matched_3x4 > matched_6x2)
        or (not use_pulses and len({col for _, col in col4_hits}) >= 3 and len(row_anchors) >= 3)
    ):
        main_anchors = row_anchors[:3]
        rhythm_anchors = row_anchors[3:]
        layout_name = "3x4 + rhythm strip" if rhythm_anchors else "3x4"
        col_count = 4
    elif len(row_anchors) >= 6 and (use_pulses or len(col2_hits) == 2):
        main_anchors = row_anchors[:6]
        rhythm_anchors = row_anchors[6:]
        layout_name = "6x2 + rhythm strip" if rhythm_anchors else "6x2"
        col_count = 2
    else:
        return "unconfirmed", [], explicit_by_lead, {}, []

    cell_candidates: dict[
        tuple[int, int],
        list[tuple[str, float, str, tuple[float, float, float, float] | None]],
    ] = {}
    for lead, conf, box, _ in explicit_hits:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        row = _nearest_row(cy)
        if row is None or row >= len(main_anchors):
            continue
        col = 0 if col_count == 1 else min(col_count - 1, max(0, int(cx / (image_width / col_count))))
        cell_candidates.setdefault((row, col), []).append((lead, conf, "OCR", box))

    cells: dict[tuple[int, int], tuple[str, float, str, tuple[float, float, float, float] | None]] = {
        key: max(candidates, key=lambda item: item[1])
        for key, candidates in cell_candidates.items()
    }

    # Verify OCR-placed lead positions agree with standard layout geometry; reject unsupported arrangements.
    if col_count == 2 and layout_only:
        expected_maps = (
            (_LIMB_LEADS, _CHEST_LEADS),
            _LAYOUT_6X2_ROW_PAIRED_COLS,
        )
        expected_map = max(
            expected_maps,
            key=lambda candidate: sum(
                1
                for (r_idx, c_idx), (lead, _, _, _) in cells.items()
                if c_idx < len(candidate)
                and r_idx < len(candidate[c_idx])
                and candidate[c_idx][r_idx] == lead
            ),
        )
    else:
        expected_map = (
            _LAYOUT_3X4_COLS
            if col_count == 4
            else (_LIMB_LEADS, _CHEST_LEADS)
            if col_count == 2
            else (MODEL_LEADS,)
        )
    # When overlapping OCR passes on the same label box disagree (e.g. "LeadII" vs "LeadIIl"),
    # prefer an explicit candidate matching the layout slot over a duplicate of another cell.
    for (r_idx, c_idx), (cur_lead, _, _, cur_box) in list(cells.items()):
        if not (c_idx < len(expected_map) and r_idx < len(expected_map[c_idx])):
            continue
        expected = expected_map[c_idx][r_idx]
        if cur_lead == expected:
            continue
        is_duplicate = any(
            other_key != (r_idx, c_idx) and other_val[0] == cur_lead
            for other_key, other_val in cells.items()
        )
        if not is_duplicate or cur_box is None:
            continue
        matching_expected = [
            cand
            for cand in cell_candidates[(r_idx, c_idx)]
            if cand[0] == expected
            and cand[3] is not None
            and min(cand[3][2], cur_box[2]) > max(cand[3][0], cur_box[0])
            and min(cand[3][3], cur_box[3]) > max(cand[3][1], cur_box[1])
        ]
        if matching_expected:
            cells[(r_idx, c_idx)] = max(matching_expected, key=lambda item: item[1])
    matched_expected = sum(
        1
        for (r_idx, c_idx), (lead, _, _, _) in cells.items()
        if c_idx < len(expected_map)
        and r_idx < len(expected_map[c_idx])
        and expected_map[c_idx][r_idx] == lead
    )
    required_ratio = 0.50 if use_pulses else 0.75
    if len(cells) < 4 or matched_expected / max(len(cells), 1) < required_ratio:
        return "unconfirmed", [], explicit_by_lead, {}, []

    if layout_only:
        row_coverage = {r_idx for r_idx, _ in cells}
        column_counts = {
            c_idx: sum(1 for _, cell_col in cells if cell_col == c_idx)
            for c_idx in range(2)
        }
        if len(row_coverage) != 6 or min(column_counts.values()) < 2:
            return "unconfirmed", [], explicit_by_lead, {}, []

    inferred_by_lead: dict[str, float] = {}
    if col_count == 4:
        present_cols = {c for _, c in cells}
        if len(present_cols) >= 2:
            for c_idx, expected_col in enumerate(_LAYOUT_3X4_COLS):
                for r_idx, expected in enumerate(expected_col):
                    if (r_idx, c_idx) not in cells and expected not in explicit_by_lead:
                        cells[(r_idx, c_idx)] = (expected, 0.45, "layout-inferred", None)
                        inferred_by_lead[expected] = 0.45
    elif col_count == 1 and len(cells) >= 2:
        for r_idx, expected in enumerate(MODEL_LEADS[: len(main_anchors)]):
            if (r_idx, 0) not in cells and expected not in explicit_by_lead:
                cells[(r_idx, 0)] = (expected, 0.45, "layout-inferred", None)
                inferred_by_lead[expected] = 0.45

    layout_only = pixels_per_mm is None
    left_edge = int(image_width * (0.065 if not layout_only else 0.02))
    right_edge = int(image_width * (0.94 if not layout_only else 0.98)) - (
        int(2 * pixels_per_mm) if pixels_per_mm else 0
    )
    regions: list[LeadRegion] = []
    for r_idx, (baseline_y, px, pw) in enumerate(main_anchors):
        prev_gap = row_baselines[r_idx] - row_baselines[r_idx - 1] if r_idx else None
        next_gap = (
            row_baselines[r_idx + 1] - row_baselines[r_idx]
            if r_idx < len(row_baselines) - 1
            else None
        )
        gap_values = [v for v in (prev_gap, next_gap) if v is not None]
        half_height = int(
            max(12 * pixels_per_mm, (min(gap_values) if gap_values else 24 * pixels_per_mm) * 0.46)
            if pixels_per_mm
            else (min(gap_values) if gap_values else image_height * 0.12) * 0.46
        )
        y0 = max(0, int(baseline_y) - half_height)
        y1 = min(image_height, int(baseline_y) + half_height)
        for c_idx in range(col_count):
            cell = cells.get((r_idx, c_idx))
            if cell is None:
                continue
            lead, label_conf, label_source, label_box = cell
            if col_count == 1:
                x0 = max(
                    px + pw + int(6 * pixels_per_mm) if pixels_per_mm else left_edge,
                    left_edge,
                )
                x1 = right_edge
            else:
                col_step = image_width / col_count
                base_x0 = (
                    max(
                        px + pw + int(6 * pixels_per_mm) if pixels_per_mm else left_edge,
                        left_edge,
                    )
                    if c_idx == 0
                    else int(c_idx * col_step) + (
                        int(6 * pixels_per_mm) if pixels_per_mm else int(image_width * 0.02)
                    )
                )
                x1 = (
                    right_edge
                    if c_idx == col_count - 1
                    else int((c_idx + 1) * col_step) - (
                        int(2 * pixels_per_mm) if pixels_per_mm else int(image_width * 0.01)
                    )
                )
                x0 = base_x0
            if (
                label_box is not None
                and label_box[0] < x0 + (25 * pixels_per_mm if pixels_per_mm else image_width * 0.10)
                and label_box[2] < x1 - (10 * pixels_per_mm if pixels_per_mm else image_width * 0.02)
            ):
                x0 = max(x0, int(np.ceil(label_box[2])) + 2)
            if x1 <= x0:
                continue
            regions.append(
                LeadRegion(
                    lead=lead,
                    label_source=label_source,
                    label_confidence=label_conf,
                    row_index=r_idx,
                    x_start=x0,
                    x_end=x1,
                    y_start=y0,
                    y_end=y1,
                    baseline_y=baseline_y,
                    duration_seconds=(
                        (x1 - x0) / (pixels_per_mm * speed)
                        if pixels_per_mm and speed
                        else 0.0
                    ),
                    is_rhythm_strip=False,
                )
            )

    rhythm_regions: list[LeadRegion] = []
    for offset, (baseline_y, px, pw) in enumerate(rhythm_anchors):
        r_idx = len(main_anchors) + offset
        prev_gap = row_baselines[r_idx] - row_baselines[r_idx - 1] if r_idx else None
        next_gap = (
            row_baselines[r_idx + 1] - row_baselines[r_idx]
            if r_idx < len(row_baselines) - 1
            else None
        )
        gap_values = [v for v in (prev_gap, next_gap) if v is not None]
        half_height = int(
            max(12 * pixels_per_mm, (min(gap_values) if gap_values else 24 * pixels_per_mm) * 0.46)
            if pixels_per_mm
            else (min(gap_values) if gap_values else image_height * 0.12) * 0.46
        )
        y0 = max(0, int(baseline_y) - half_height)
        y1 = min(image_height, int(baseline_y) + half_height)
        row_hits = [
            (lead, conf, box)
            for lead, conf, box, _ in explicit_hits
            if _nearest_row((box[1] + box[3]) / 2) == r_idx
        ]
        if row_hits:
            r_lead, r_conf, r_box = max(row_hits, key=lambda item: item[1])
            r_source = "OCR"
        else:
            r_lead, r_conf, r_box = f"Rhythm {offset + 1}", 0.45, None
            r_source = "layout-inferred"
        x0 = max(
            px + pw + int(6 * pixels_per_mm) if pixels_per_mm else left_edge,
            left_edge,
        )
        if (
            r_box is not None
            and r_box[0] < x0 + (25 * pixels_per_mm if pixels_per_mm else image_width * 0.10)
            and r_box[2] < right_edge - (10 * pixels_per_mm if pixels_per_mm else image_width * 0.02)
        ):
            x0 = max(x0, int(np.ceil(r_box[2])) + 2)
        if right_edge > x0:
            rhythm_regions.append(
                LeadRegion(
                    lead=r_lead,
                    label_source=r_source,
                    label_confidence=r_conf,
                    row_index=r_idx,
                    x_start=x0,
                    x_end=right_edge,
                    y_start=y0,
                    y_end=y1,
                    baseline_y=baseline_y,
                    duration_seconds=(
                        (right_edge - x0) / (pixels_per_mm * speed)
                        if pixels_per_mm and speed
                        else 0.0
                    ),
                    is_rhythm_strip=True,
                )
            )

    return layout_name, regions, explicit_by_lead, inferred_by_lead, rhythm_regions


def _assign_individual_lead_regions(
    hits: Sequence[tuple[str, float, tuple[float, float, float, float], str]],
    row_anchors: Sequence[tuple[float, int, int]],
    image_width: int,
    image_height: int,
    pixels_per_mm: float,
    speed: float | None,
) -> list[LeadRegion]:
    """Build local ROIs from explicit label evidence without confirming a page layout.

    Each returned region is tied to an OCR-confirmed lead label and a measured row
    anchor. Missing labels are deliberately left missing. A row's next recognized
    label bounds its segment; the last recognized segment ends at the paper edge.
    """
    if pixels_per_mm <= 0 or not row_anchors:
        return []
    explicit = [
        (lead, conf, box)
        for lead, conf, box, source in hits
        if source != "ambiguous-layout-anchor" and conf >= 0.72
    ]
    if not explicit:
        return []
    row_baselines = np.asarray([item[0] for item in row_anchors], dtype=float)
    gaps = np.diff(row_baselines)
    typical_gap = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else image_height / 6
    assigned: dict[int, list[tuple[str, float, tuple[float, float, float, float]]]] = {}
    for lead, confidence, box in explicit:
        center_y = (box[1] + box[3]) / 2.0
        row_idx = int(np.argmin(np.abs(row_baselines - center_y)))
        if abs(row_baselines[row_idx] - center_y) > 0.55 * typical_gap:
            continue
        assigned.setdefault(row_idx, []).append((lead, confidence, box))

    regions: list[LeadRegion] = []
    left_edge = int(image_width * 0.02)
    right_edge = int(image_width * 0.96)
    for row_idx, row_hits in assigned.items():
        baseline_y, pulse_x, pulse_width = row_anchors[row_idx]
        prev_gap = row_baselines[row_idx] - row_baselines[row_idx - 1] if row_idx else None
        next_gap = row_baselines[row_idx + 1] - row_baselines[row_idx] if row_idx + 1 < len(row_baselines) else None
        adjacent = [gap for gap in (prev_gap, next_gap) if gap is not None and gap > 0]
        half_height = int(max(12 * pixels_per_mm, (min(adjacent) if adjacent else typical_gap) * 0.46))
        y0 = max(0, int(baseline_y - half_height))
        y1 = min(image_height, int(baseline_y + half_height))
        row_hits.sort(key=lambda item: (item[2][0] + item[2][2]) / 2.0)
        for index, (lead, confidence, box) in enumerate(row_hits):
            label_right = int(np.ceil(box[2]))
            # For the first segment, avoid including its calibration pulse.
            x0 = max(label_right + 2, left_edge)
            if index == 0:
                x0 = max(x0, pulse_x + pulse_width + int(2 * pixels_per_mm))
            if index + 1 < len(row_hits):
                next_box = row_hits[index + 1][2]
                x1 = int(np.floor(next_box[0])) - int(2 * pixels_per_mm)
            else:
                x1 = right_edge - int(2 * pixels_per_mm)
            if x1 - x0 < int(20 * pixels_per_mm):
                continue
            regions.append(
                LeadRegion(
                    lead=lead,
                    label_source="OCR-individual",
                    label_confidence=confidence,
                    row_index=row_idx,
                    x_start=x0,
                    x_end=x1,
                    y_start=y0,
                    y_end=y1,
                    baseline_y=float(baseline_y),
                    duration_seconds=(x1 - x0) / (pixels_per_mm * speed) if speed else 0.0,
                )
            )
    # Duplicate OCR candidates must not create multiple ROIs for one standard lead.
    unique: dict[str, LeadRegion] = {}
    for region in regions:
        current = unique.get(region.lead)
        if current is None or region.label_confidence > current.label_confidence:
            unique[region.lead] = region
    return [unique[lead] for lead in MODEL_LEADS if lead in unique]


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
    return best if len(best) >= 3 else []


def _resize_overlay_preview(image_bgr: np.ndarray, max_side: int = 1200) -> Image.Image:
    h_img, w_img = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if max(h_img, w_img) > max_side:
        scale = max_side / float(max(h_img, w_img))
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return Image.fromarray(rgb)


def _build_diagnostic_images(
    oriented_bgr: np.ndarray,
    *,
    ocr_spans: Sequence[OCRSpan],
    grid: GridMetrics,
    candidate_pulses: Sequence[PulseDetection],
    confirmed_pulses: Sequence[PulseDetection],
    lead_regions: Sequence[LeadRegion],
    rhythm_regions: Sequence[LeadRegion],
    trace_overlays: Mapping[
        str, tuple[int, int, int, np.ndarray | None, float | None, tuple[tuple[float, float], ...]]
    ],
) -> dict[str, Image.Image]:
    """Generate step-by-step visual diagnostic overlays for debugging image failures."""
    h_img, w_img = oriented_bgr.shape[:2]
    thickness = max(2, min(h_img, w_img) // 450)
    font_scale = max(0.45, min(h_img, w_img) / 2200.0)

    # 1. Corrected & oriented image
    corrected_vis = oriented_bgr.copy()

    # 2. OCR preprocessing image + detected OCR boxes + metadata header/footer bands
    ink_full = _normalize_ink_for_ocr(oriented_bgr)[16:-16, 16:-16]
    ocr_vis = cv2.cvtColor(ink_full, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(ocr_vis, (0, 0), (w_img - 1, int(h_img * 0.18)), (220, 180, 30), thickness)
    cv2.rectangle(ocr_vis, (0, int(h_img * 0.76)), (w_img - 1, h_img - 1), (220, 180, 30), thickness)
    for span in ocr_spans:
        x0, y0, x1, y1 = [int(round(v)) for v in span.box]
        x0, x1 = max(0, min(w_img - 1, x0)), max(0, min(w_img - 1, x1))
        y0, y1 = max(0, min(h_img - 1, y0)), max(0, min(h_img - 1, y1))
        cv2.rectangle(ocr_vis, (x0, y0), (x1, y1), (40, 180, 40), thickness)
        label = f"{span.text[:14]} ({span.confidence:.0%})"
        cv2.putText(
            ocr_vis,
            label,
            (x0, max(18, y0 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (20, 140, 20),
            max(1, thickness // 2),
        )

    # 3. Grid overlay
    grid_vis = oriented_bgr.copy()
    grid_color = (40, 185, 80) if grid.detected else (0, 165, 255)
    step_x = grid.large_vertical_px or (
        grid.small_vertical_px * 5.0 if grid.small_vertical_px else None
    )
    step_y = grid.large_horizontal_px or (
        grid.small_horizontal_px * 5.0 if grid.small_horizontal_px else None
    )
    if step_x and step_x >= 6.0:
        pos = 0.0
        while int(round(pos)) < w_img:
            xi = int(round(pos))
            cv2.line(grid_vis, (xi, 0), (xi, h_img - 1), grid_color, max(1, thickness // 2))
            pos += step_x
    if step_y and step_y >= 6.0:
        pos = 0.0
        while int(round(pos)) < h_img:
            yi = int(round(pos))
            cv2.line(grid_vis, (0, yi), (w_img - 1, yi), grid_color, max(1, thickness // 2))
            pos += step_y

    # 4. Calibration pulse regions
    pulse_vis = oriented_bgr.copy()
    confirmed_set = {(p.x, p.y, p.width, p.height) for p in confirmed_pulses}
    for cand in candidate_pulses:
        is_conf = (cand.x, cand.y, cand.width, cand.height) in confirmed_set
        color = (40, 200, 60) if is_conf else (0, 165, 255)
        cv2.rectangle(
            pulse_vis,
            (cand.x, cand.y),
            (cand.x + cand.width, cand.y + cand.height),
            color,
            thickness + 1,
        )
        tag = f"{'OK' if is_conf else 'cand'} {cand.confidence:.0%}"
        cv2.putText(
            pulse_vis,
            tag,
            (cand.x, max(18, cand.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness // 2),
        )

    # 5. Detected lead regions
    region_vis = oriented_bgr.copy()
    for reg in list(lead_regions) + list(rhythm_regions):
        if reg.is_rhythm_strip:
            color = (220, 90, 200)
        elif reg.label_source == "OCR":
            color = (200, 190, 40)
        else:
            color = (0, 165, 255)
        cv2.rectangle(
            region_vis,
            (reg.x_start, reg.y_start),
            (reg.x_end, reg.y_end),
            color,
            thickness,
        )
        by = int(round(reg.baseline_y))
        cv2.line(region_vis, (reg.x_start, by), (reg.x_end, by), color, max(1, thickness // 2))
        cv2.putText(
            region_vis,
            f"{reg.lead} [{reg.label_source}]",
            (reg.x_start + 4, max(18, reg.y_start + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness // 2),
        )

    # 6. Waveform extraction overlay
    wave_vis = oriented_bgr.copy()
    for _, (tx0, ry0, ry1, raw_y, px_mm_speed, gaps) in trace_overlays.items():
        if raw_y is None or len(raw_y) == 0:
            continue
        valid = np.isfinite(raw_y)
        idx = 0
        n_pts = len(raw_y)
        while idx < n_pts:
            if not valid[idx]:
                idx += 1
                continue
            end = idx
            while end < n_pts and valid[end]:
                end += 1
            if end - idx >= 2:
                xs = np.arange(tx0 + idx, tx0 + end, dtype=np.int32)
                ys = np.clip(np.round(raw_y[idx:end]).astype(np.int32), 0, h_img - 1)
                pts = np.column_stack((xs, ys)).reshape(-1, 1, 2)
                cv2.polylines(wave_vis, [pts], False, (220, 230, 30), max(2, thickness))
            idx = end
        if px_mm_speed:
            for start_s, end_s in gaps:
                gx0 = max(0, int(round(tx0 + start_s * px_mm_speed)))
                gx1 = min(w_img - 1, int(round(tx0 + end_s * px_mm_speed)))
                if gx1 > gx0:
                    cv2.rectangle(wave_vis, (gx0, ry0), (gx1, ry1), (40, 50, 240), thickness)

    return {
        "corrected": _resize_overlay_preview(corrected_vis),
        "ocr_preprocessed": _resize_overlay_preview(ocr_vis),
        "grid_overlay": _resize_overlay_preview(grid_vis),
        "calibration_pulses": _resize_overlay_preview(pulse_vis),
        "lead_regions": _resize_overlay_preview(region_vis),
        "waveform_overlay": _resize_overlay_preview(wave_vis),
    }


def analyze_ecg_image(
    image: Image.Image,
    embedded_text: str = "",
    *,
    manual_rotation_degrees: int | None = None,
) -> ImageProcessingResult:
    """Correct orientation (manual or auto), inspect OCR/grid/pulses, and digitize strips."""
    if manual_rotation_degrees not in (None, 0, 90, 180, 270):
        raise ValueError("manual_rotation_degrees must be None, 0, 90, 180, or 270.")
    original = image.convert("RGB")
    source = _to_bgr(original)

    if manual_rotation_degrees is not None:
        rotated_manual = _rotate(source, manual_rotation_degrees)
        oriented, boundary_corrected = correct_document_perspective(rotated_manual)
        rotation = int(manual_rotation_degrees)
        orientation_confirmed = True
        page_spans = _run_ocr(oriented, max_side=1800)
        if len(page_spans) < 6:
            norm_page = _normalize_ink_for_ocr(oriented)
            page_spans = list(page_spans) + _run_ocr(norm_page, max_side=1800)
        best_score = _orientation_score(oriented, page_spans)
        second_score = best_score
    else:
        paper, boundary_corrected = correct_document_perspective(source)
        orientation_confirmed = False
        candidates = []
        for angle in (0, 90, 180, 270):
            rotated = _rotate(paper, angle)
            spans = _run_ocr(rotated, max_side=1120, use_cls=False)
            if len(spans) < 4 and min(rotated.shape[:2]) >= 200:
                norm_rot = _normalize_ink_for_ocr(rotated)
                spans = list(spans) + _run_ocr(norm_rot, max_side=1120, use_cls=False)
            score = _orientation_score(rotated, spans)
            candidates.append((score, angle, rotated, spans))
        candidates.sort(key=lambda entry: (entry[0], entry[1] == 0), reverse=True)
        best_score, rotation, oriented, page_spans = candidates[0]
        if max(oriented.shape[:2]) > 1120:
            page_spans = _run_ocr(oriented, max_side=1600)
        if len(page_spans) < 6:
            norm_page = _normalize_ink_for_ocr(oriented)
            page_spans = list(page_spans) + _run_ocr(norm_page, max_side=1600, use_cls=False)
        second_score = candidates[1][0]

    oriented, deskew_degrees = _estimate_and_deskew(
        oriented,
        max_angle_deg=9.0 if boundary_corrected else 35.0,
    )
    if abs(deskew_degrees) >= 0.45:
        page_spans = _run_ocr(oriented, max_side=1800)

    enhanced = enhance_ecg_document(oriented)
    grid = _detect_document_grid(oriented)
    provisional_px_mm = grid.pixels_per_mm
    if (
        provisional_px_mm is None
        and not grid.distortion_detected
        and grid.small_horizontal_px
        and grid.small_vertical_px
        and abs(grid.small_horizontal_px - grid.small_vertical_px)
        / max(grid.small_horizontal_px, grid.small_vertical_px)
        <= 0.25
    ):
        provisional_px_mm = float((grid.small_horizontal_px + grid.small_vertical_px) / 2.0)

    detected_pulses = (
        detect_calibration_pulses(oriented, provisional_px_mm)
        if provisional_px_mm is not None
        else ()
    )
    row_pulses = (
        _select_calibration_rows(detected_pulses)
        if grid.pixels_per_mm is not None or len(detected_pulses) >= 3
        else []
    )
    pulses = tuple(row_pulses) if grid.pixels_per_mm is not None else ()
    layout_only_baselines = (
        _detect_layout_only_six_row_baselines(oriented)
        if grid.pixels_per_mm is None and not pulses
        else []
    )
    ocr_baseline_meta: dict[str, Any] = {
        "method": "not_run",
        "banner_rows_masked": 0,
        "fallback_reason": None,
        "legacy_count": 0,
        "filtered_count": 0,
    }
    if len(layout_only_baselines) == 6:
        ocr_baseline_rows = layout_only_baselines
        ocr_baseline_meta = {
            "method": "layout_only_six_row",
            "banner_rows_masked": 0,
            "fallback_reason": None,
            "legacy_count": 6,
            "filtered_count": 6,
        }
    elif len(row_pulses) < 6:
        ocr_baseline_rows, ocr_baseline_meta = _detect_waveform_row_baselines(
            oriented,
            grid.pixels_per_mm or provisional_px_mm,
            ocr_spans=page_spans,
            return_meta=True,
        )
    else:
        ocr_baseline_rows = []

    extra_spans = (
        _ocr_label_columns(
            oriented,
            row_pulses,
            layout_rows=ocr_baseline_rows,
            known_spans=page_spans,
        )
        if min(oriented.shape[:2]) >= 180
        else []
    )
    pre_spans = _merge_same_line_spans(list(page_spans) + list(extra_spans))
    pre_text = " ".join(span.text for span in pre_spans)
    pre_speed, pre_gain, pre_cal_conf = _parse_calibration(pre_text, pre_spans, embedded_text)
    metadata_spans = (
        _ocr_metadata_bands(oriented)
        if (pre_speed is None or pre_gain is None or pre_cal_conf < 0.80)
        and min(oriented.shape[:2]) >= 180
        else []
    )
    all_spans = tuple(_merge_same_line_spans(list(page_spans) + list(extra_spans) + list(metadata_spans)))
    text = " ".join(span.text for span in all_spans)
    speed, gain, calibration_confidence = _parse_calibration(
        text, all_spans, embedded_text
    )
    ocr_std_calibration = (
        speed == 25.0 and gain == 10.0 and calibration_confidence >= 0.80
    )
    calibration_not_nonstandard = (speed in (None, 25.0)) and (gain in (None, 10.0))
    if (
        grid.pixels_per_mm is None
        and grid.major_grid_px is not None
        and grid.major_grid_confidence >= 0.55
        and calibration_not_nonstandard
    ):
        cand_px_mm = float(grid.major_grid_px / 5.0)
        maj_pulses = detect_calibration_pulses(oriented, cand_px_mm)
        maj_rows = _select_calibration_rows(maj_pulses)
        physical_pulses_valid = (
            len(maj_rows) >= 3
            and all(
                3.5 <= (p.width / cand_px_mm) <= 6.8
                and 8.0 <= (p.height / cand_px_mm) <= 12.2
                for p in maj_rows
            )
            and (
                ocr_std_calibration
                or (
                    float(np.mean([p.confidence for p in maj_rows])) >= 0.72
                    and all(
                        1.45 <= (p.height / max(p.width, 1.0)) <= 2.85
                        for p in maj_rows
                    )
                )
            )
        )
        if physical_pulses_valid:
            grid = GridMetrics(
                detected=True,
                small_horizontal_px=cand_px_mm,
                small_vertical_px=cand_px_mm,
                large_horizontal_px=grid.major_grid_px,
                large_vertical_px=grid.major_grid_px,
                pixels_per_mm=cand_px_mm,
                horizontal_confidence=grid.horizontal_confidence,
                vertical_confidence=grid.vertical_confidence,
                distortion_fraction=grid.distortion_fraction,
                horizontal_line_count=grid.horizontal_line_count,
                vertical_line_count=grid.vertical_line_count,
                confidence=grid.major_grid_confidence,
                failure_reason=None,
                major_grid_px=grid.major_grid_px,
                major_grid_confidence=grid.major_grid_confidence,
            )
            detected_pulses = maj_pulses
            row_pulses = maj_rows
            pulses = tuple(maj_rows)
            if len(hits_pre := _explicit_lead_hits(extra_spans, oriented.shape[1], oriented.shape[0], calibration_rows=row_pulses)) < 12:
                updated_rows = ocr_baseline_rows or _detect_waveform_row_baselines(oriented, grid.pixels_per_mm)
                extra_spans = _ocr_label_columns(
                    oriented,
                    row_pulses,
                    layout_rows=updated_rows,
                    known_spans=page_spans,
                )
                all_spans = tuple(_merge_same_line_spans(list(page_spans) + list(extra_spans) + list(metadata_spans)))
                text = " ".join(span.text for span in all_spans)

    if speed is not None and gain is not None and len(pulses) >= 3:
        calibration_confidence = min(
            calibration_confidence,
            float(np.mean([pulse.confidence for pulse in pulses])),
        )
    hits = _explicit_lead_hits(
        extra_spans, oriented.shape[1], oriented.shape[0], calibration_rows=row_pulses
    )
    if len(hits) < 12:
        page_hits = _explicit_lead_hits(
            page_spans, oriented.shape[1], oriented.shape[0], calibration_rows=row_pulses
        )
        hits = list(hits) + [
            item
            for item in page_hits
            if all(item[0] != existing[0] for existing in hits)
        ]

    height, width = oriented.shape[:2]
    waveform_baselines = (
        _detect_waveform_row_baselines(oriented, grid.pixels_per_mm)
        if grid.pixels_per_mm is not None and len(pulses) < 3
        else layout_only_baselines
    )
    detected_layout, regions, explicit_by_lead, inferred_by_lead, rhythm_regions = (
        _assign_layout_regions(
            hits,
            pulses,
            width,
            height,
            grid.pixels_per_mm,
            speed,
            waveform_baselines=waveform_baselines,
        )
    )
    row_anchors = (
        [(pulse.baseline_y, pulse.x, pulse.width) for pulse in row_pulses]
        if row_pulses
        else [(baseline, int(width * 0.02), 0) for baseline in waveform_baselines]
    )
    if grid.pixels_per_mm is not None:
        individual_regions = _assign_individual_lead_regions(
            hits,
            row_anchors,
            width,
            height,
            grid.pixels_per_mm,
            speed,
        )
        existing_region_leads = {region.lead for region in regions}
        regions.extend(
            region for region in individual_regions
            if region.lead not in existing_region_leads
        )
    inferred = set(inferred_by_lead)
    lead_confidences = dict(explicit_by_lead)
    for lead, conf in inferred_by_lead.items():
        if lead not in lead_confidences:
            lead_confidences[lead] = conf

    waveforms: dict[str, np.ndarray] = {}
    durations: dict[str, float] = {}
    trace_confidences: dict[str, float] = {}
    extraction_confidences: dict[str, float] = {}
    digitizations: dict[str, DigitizationResult] = {}
    missing_segments: dict[str, tuple[tuple[float, float], ...]] = {}
    digitization_warnings: dict[str, str] = {}
    rhythm_waveforms: dict[str, np.ndarray] = {}
    rhythm_durations: dict[str, float] = {}
    trace_overlays: dict[
        str, tuple[int, int, int, np.ndarray | None, float | None, tuple[tuple[float, float], ...]]
    ] = {}
    trace_starts: dict[str, int] = {}

    if regions:
        px_mm_speed = (
            float(grid.pixels_per_mm * speed)
            if grid.pixels_per_mm is not None and speed is not None
            else None
        )
        for region in regions:
            attempt = digitize_lead_region(
                oriented,
                region,
                pixels_per_mm=grid.pixels_per_mm,
                paper_speed_mm_s=speed,
                gain_mm_per_mv=gain,
                calibration_confidence=calibration_confidence,
                calibration_verified=grid.detected,
                baseline_y=region.baseline_y,
                local_grid_confidence=grid.confidence if grid.detected else None,
            )
            digitizations[region.lead] = attempt
            if grid.pixels_per_mm is not None and speed is not None:
                durations[region.lead] = attempt.duration_seconds
            trace_confidences[region.lead] = attempt.pixel_coverage
            extraction_confidences[region.lead] = attempt.extraction_confidence
            trace_starts[region.lead] = attempt.trace_x_start
            missing_segments[region.lead] = attempt.missing_segments_seconds
            trace_overlays[region.lead] = (
                attempt.trace_x_start,
                region.y_start,
                region.y_end,
                attempt.trace_pixel_y,
                px_mm_speed,
                attempt.missing_segments_seconds,
            )
            if attempt.warning is not None:
                digitization_warnings[region.lead] = attempt.warning
            if attempt.signal_mv is not None:
                waveforms[region.lead] = attempt.signal_mv

        for r_region in rhythm_regions:
            attempt = digitize_lead_region(
                oriented,
                r_region,
                pixels_per_mm=grid.pixels_per_mm,
                paper_speed_mm_s=speed,
                gain_mm_per_mv=gain,
                calibration_confidence=calibration_confidence,
                calibration_verified=grid.detected,
                baseline_y=r_region.baseline_y,
                local_grid_confidence=grid.confidence if grid.detected else None,
            )
            rhythm_durations[r_region.lead] = attempt.duration_seconds
            trace_overlays[f"rhythm:{r_region.lead}"] = (
                attempt.trace_x_start,
                r_region.y_start,
                r_region.y_end,
                attempt.trace_pixel_y,
                px_mm_speed,
                attempt.missing_segments_seconds,
            )
            if attempt.signal_mv is not None:
                rhythm_waveforms[r_region.lead] = attempt.signal_mv

    # Keep a structured entry for every canonical lead even when OCR/layout
    # detection could not supply its region. Missing leads are explicit failures,
    # never omitted or assigned a synthetic region.
    calibration_values = (grid.pixels_per_mm, speed, gain)
    known_calibration = any(value is not None for value in calibration_values)
    has_text_calibration = speed is not None or gain is not None
    calibration_is_verified = (
        grid.detected
        and (
            not has_text_calibration
            or calibration_confidence >= 0.8
        )
    )
    calibration_status = (
        "unverified"
        if known_calibration and not calibration_is_verified
        else "calibrated"
        if all(value is not None for value in calibration_values)
        else "partial"
        if known_calibration
        else "unavailable"
    )
    for lead in MODEL_LEADS:
        if lead in digitizations:
            continue
        warning = f"{lead}: lead region was not detected; no waveform trace was attempted."
        digitizations[lead] = DigitizationResult(
            signal_mv=None,
            pixel_coverage=0.0,
            duration_seconds=0.0,
            missing_segments_seconds=(),
            warning=warning,
            extraction_method="not_run",
            extraction_confidence=0.0,
            diagnostics={
                "reason": "lead_region_not_detected",
                "calibration_status": calibration_status,
                "trace_coordinate_units": "pixels",
            },
            region=None,
            pixels_per_mm=grid.pixels_per_mm,
            paper_speed_mm_s=speed,
            gain_mm_per_mv=gain,
            calibration_confidence=calibration_confidence,
            calibration_status=calibration_status,
            processing_status="failed",
        )
        trace_confidences[lead] = 0.0
        extraction_confidences[lead] = 0.0
        missing_segments[lead] = ()
        digitization_warnings[lead] = warning

    diagnostic_images = _build_diagnostic_images(
        oriented,
        ocr_spans=all_spans,
        grid=grid,
        candidate_pulses=detected_pulses,
        confirmed_pulses=pulses,
        lead_regions=regions,
        rhythm_regions=rhythm_regions,
        trace_overlays=trace_overlays,
    )

    warnings: list[str] = []
    if not boundary_corrected:
        warnings.append(
            "A reliable four-corner page boundary was not found; perspective correction was skipped."
        )
    if not orientation_confirmed and best_score - second_score < 0.025:
        warnings.append(
            "Orientation scores were close; inspect and confirm the manual rotation controls."
        )
    if not grid.detected:
        grid_detail = f" ({grid.failure_reason})" if grid.failure_reason else ""
        warnings.append(
            f"Grid periodicity did not pass the two-axis small/large-square consistency checks{grid_detail}."
        )
    if speed is None:
        warnings.append("Paper speed was not confirmed by OCR or embedded PDF text.")
    if gain is None:
        warnings.append("Voltage gain was not confirmed by OCR or embedded PDF text.")
    if len(pulses) < 3:
        warnings.append(
            f"Only {len(pulses)} row-aligned calibration pulse(s) were confirmed "
            f"({len(detected_pulses)} raw candidate(s)); at least three lead rows are required."
        )
    if len(explicit_by_lead) < 12:
        warnings.append(
            f"OCR explicitly verified {len(explicit_by_lead)} unique lead labels; "
            f"{len(inferred)} additional labels were inferred from the {detected_layout} layout."
        )
    short_leads = [
        f"{region.lead} ({durations.get(region.lead, region.duration_seconds):.2f} s)"
        for region in regions
        if durations.get(region.lead, region.duration_seconds) < 10.0
    ]
    if short_leads:
        warnings.append(
            "The printed lead strips do not each contain 10 seconds: "
            + ", ".join(short_leads)
            + ". Missing samples are not repeated or fabricated."
        )
    if len(waveforms) != 12:
        warnings.append(
            f"Calibrated mV waveform samples are available for {len(waveforms)} of all twelve standard leads."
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
    aligned_time_origins = (
        set(trace_starts) == set(MODEL_LEADS)
        and max(trace_starts.values()) - min(trace_starts.values())
        <= max(1.0, grid.pixels_per_mm * speed / 500.0)
        if speed is not None and grid.pixels_per_mm is not None
        else False
    )
    explicit_labels = (
        len(explicit_by_lead) == 12
        and all(explicit_by_lead.get(lead, 0.0) >= 0.75 for lead in MODEL_LEADS)
    )
    confirmed_calibration = (
        speed == 25.0
        and gain == 10.0
        and calibration_confidence >= 0.8
        and len(pulses) >= 3
    )
    complete_image_trace_evidence = (
        detected_layout == "12x1"
        and exact_ten_seconds
        and aligned_time_origins
        and explicit_labels
        and confirmed_calibration
        and grid.detected
        and set(waveforms) == set(MODEL_LEADS)
        and all(np.isfinite(waveforms[lead]).all() for lead in MODEL_LEADS)
        and all(trace_confidences.get(lead, 0.0) >= 0.95 for lead in MODEL_LEADS)
    )
    if complete_image_trace_evidence:
        warnings.append(
            "All twelve image-derived traces meet the layout, calibration, duration, "
            "and coverage review gates, but raster digitization and resampling do not "
            "establish native 500 Hz acquisition samples. Image-derived signals are "
            "never sent to model inference."
        )
    else:
        warnings.append(
            "Model inference is disabled: complete calibrated image-derived traces "
            "were not established, and raster digitization cannot establish native "
            "500 Hz acquisition samples."
        )

    # A raster trace sampled onto a 500-points/s display grid is not a native
    # acquired ECG. Keep image-derived lead previews, but never form a model input.
    full_signal = None

    ink_map_vis, ink_method, ink_fallback_reason = _ink_contrast_with_meta(
        oriented, grid.pixels_per_mm or provisional_px_mm
    )
    ink_preview = _resize_overlay_preview(
        cv2.cvtColor(np.clip(255 - ink_map_vis, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    )
    local_grid_diag_full = detect_local_ecg_grid(oriented, build_overlay=True)
    preprocessing_diagnostics: dict[str, Any] = {
        "ink_method": ink_method,
        "ink_fallback_reason": ink_fallback_reason,
        "deskew_degrees": float(deskew_degrees),
        "deskew_applied": bool(abs(deskew_degrees) >= 0.45),
        "baseline_method": ocr_baseline_meta["method"],
        "baseline_banner_rows_masked": int(ocr_baseline_meta["banner_rows_masked"]),
        "baseline_fallback_reason": ocr_baseline_meta["fallback_reason"],
        "baseline_rows_px": [round(float(y), 1) for y in waveform_baselines],
        "grid_summary": {
            "detected": bool(grid.detected),
            "confidence": float(grid.confidence),
            "pixels_per_mm": grid.pixels_per_mm,
            "major_grid_px": grid.major_grid_px,
            "horizontal_confidence": float(grid.horizontal_confidence),
            "vertical_confidence": float(grid.vertical_confidence),
            "failure_reason": grid.failure_reason,
            "detector_method": grid.detector_method,
            "distortion_detected": bool(grid.distortion_detected),
            "local_accepted_tiles": int(grid.local_accepted_tiles),
            "local_total_tiles": int(grid.local_total_tiles),
            "local_spacing_cv": grid.local_spacing_cv,
        },
        "images": {
            "original_image": _resize_overlay_preview(source),
            "preprocessed_image": _resize_overlay_preview(oriented),
            "waveform_ink": ink_preview,
            "detected_regions": diagnostic_images["lead_regions"],
            "local_grid_map": local_grid_diag_full.diagnostic_overlay,
        },
    }

    def _canonical_lead_order(values: Mapping[str, Any]) -> dict[str, Any]:
        return {lead: values[lead] for lead in MODEL_LEADS if lead in values}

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
        lead_confidences=_canonical_lead_order(lead_confidences),
        paper_speed_mm_s=speed,
        gain_mm_per_mv=gain,
        calibration_confidence=calibration_confidence,
        grid=grid,
        calibration_pulses=pulses,
        lead_regions=tuple(regions + rhythm_regions),
        lead_waveforms=_canonical_lead_order(waveforms),
        lead_durations=_canonical_lead_order(durations),
        lead_trace_confidences=_canonical_lead_order(trace_confidences),
        lead_missing_segments=_canonical_lead_order(missing_segments),
        lead_digitization_warnings=_canonical_lead_order(digitization_warnings),
        reconstructed_signal=full_signal,
        warnings=tuple(warnings),
        boundary_corrected=boundary_corrected,
        detected_layout=detected_layout,
        explicit_lead_confidences=_canonical_lead_order(explicit_by_lead),
        inferred_lead_confidences=_canonical_lead_order(inferred_by_lead),
        printed_measurements=_parse_printed_measurements(page_spans),
        rhythm_strips=tuple(r.lead for r in rhythm_regions),
        rhythm_durations=rhythm_durations,
        rhythm_waveforms=rhythm_waveforms,
        orientation_confirmed=orientation_confirmed,
        deskew_degrees=deskew_degrees,
        candidate_pulses=detected_pulses,
        diagnostic_images=diagnostic_images,
        preprocessing_diagnostics=preprocessing_diagnostics,
        lead_digitizations=_canonical_lead_order(digitizations),
        lead_extraction_confidences=_canonical_lead_order(extraction_confidences),
    )
