"""ECG document loading, image evidence, partial digitization, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import pypdfium2 as pdfium

from deployment.inference_pipeline import MODEL_LEADS, validate_ecg_signal
from ui.ecg_image_processing import (
    DigitizationResult,
    ImageProcessingResult,
    LeadRegion,
    analyze_ecg_image,
    crop_ecg_image,
)


@dataclass(frozen=True)
class ECGImagePage:
    """A rendered document page with any text layer available from its source."""

    image: Image.Image
    page_number: int
    embedded_text: str


@dataclass(frozen=True)
class ECGImageDocument:
    """An uploaded image or a PDF rendered into selectable image pages."""

    filename: str
    pages: tuple[ECGImagePage, ...]


@dataclass(frozen=True)
class ImageInspection:
    """OCR, calibration, grid, and lead-layout evidence from one document page."""

    identified_leads: tuple[str, ...]
    paper_speed_mm_s: float | None
    gain_mm_per_mv: float | None
    calibration_confirmed: bool
    grid_detected: bool
    grid_spacing_pixels: tuple[int, ...]
    warnings: tuple[str, ...]
    orientation_degrees: int = 0
    orientation_score: float = 0.0
    orientation_margin: float = 0.0
    ocr_text: str = ""
    ocr_confidence: float = 0.0
    explicit_leads: tuple[str, ...] = ()
    inferred_leads: tuple[str, ...] = ()
    pixels_per_mm: float | None = None
    large_grid_spacing_pixels: tuple[float | None, ...] = ()
    grid_confidence: float = 0.0
    grid_distortion_fraction: float | None = None
    calibration_pulse_count: int = 0
    lead_durations: dict[str, float] = field(default_factory=dict)
    lead_trace_confidences: dict[str, float] = field(default_factory=dict)
    lead_extraction_confidences: dict[str, float] = field(default_factory=dict)
    lead_processing_status: dict[str, str] = field(default_factory=dict)
    lead_missing_segments: dict[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    lead_digitization_warnings: dict[str, str] = field(default_factory=dict)
    detected_layout: str = "unconfirmed"
    boundary_corrected: bool = False
    calibration_confidence: float = 0.0
    calibration_text_recognized: bool = False
    explicit_lead_confidences: dict[str, float] = field(default_factory=dict)
    inferred_lead_confidences: dict[str, float] = field(default_factory=dict)
    rhythm_strips: tuple[str, ...] = ()
    rhythm_durations: dict[str, float] = field(default_factory=dict)
    orientation_confirmed: bool = False
    deskew_degrees: float = 0.0
    candidate_pulse_count: int = 0
    grid_failure_reason: str | None = None
    printed_measurements: dict[str, dict[str, Any]] = field(default_factory=dict)
    ocr_spans: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ReconstructionResult:
    """Partial lead traces and a model signal only after contract validation."""

    signal: np.ndarray | None
    confidence: float | None
    warnings: tuple[str, ...]
    reason: str | None
    lead_waveforms: dict[str, np.ndarray] = field(default_factory=dict)
    lead_regions: dict[str, LeadRegion] = field(default_factory=dict)
    lead_durations: dict[str, float] = field(default_factory=dict)
    lead_trace_confidences: dict[str, float] = field(default_factory=dict)
    lead_missing_segments: dict[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    lead_digitization_warnings: dict[str, str] = field(default_factory=dict)
    lead_digitizations: dict[str, DigitizationResult] = field(default_factory=dict)
    lead_extraction_confidences: dict[str, float] = field(default_factory=dict)
    rhythm_waveforms: dict[str, np.ndarray] = field(default_factory=dict)
    rhythm_durations: dict[str, float] = field(default_factory=dict)
    digitization_method: str = (
        "Illumination-normalized ink tracing with bounded-slope Viterbi tracking. "
        "Raw lead coordinates remain available in pixels; time samples and mV values "
        "are produced only from confirmed scale, paper speed, and gain. Image-derived "
        "samples are not native ECG acquisition samples. Unobserved columns remain missing."
    )


@dataclass(frozen=True)
class ECGImagePageProcessing:
    """Image analysis and previews produced from one selected document page."""

    inspection: ImageInspection
    reconstruction: ReconstructionResult
    enhanced_image: Image.Image
    diagnostic_images: dict[str, Image.Image] = field(default_factory=dict)
    preprocessing_diagnostics: dict[str, Any] = field(default_factory=dict)


_PDF_CALIBRATION_SPEED = re.compile(
    r"\b25\s*mm\s*/\s*s(?:ec(?:ond)?s?)?\b", re.IGNORECASE
)
_PDF_CALIBRATION_GAIN = re.compile(
    r"\b10\s*mm\s*/\s*m[vV]\b", re.IGNORECASE
)
_PDF_LEAD_LABEL = re.compile(
    r"\blead\s+(I{1,3}|aVR|aVL|aVF|V[1-6])\b", re.IGNORECASE
)
_LEAD_CANONICAL = {
    "i": "I",
    "ii": "II",
    "iii": "III",
    "avr": "AVR",
    "avl": "AVL",
    "avf": "AVF",
    **{f"v{index}": f"V{index}" for index in range(1, 7)},
}


def load_ecg_image_document(contents: bytes, filename: str) -> ECGImageDocument:
    """Decode a PNG/JPEG image or render every PDF page for preview."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".pdf"}:
        raise ValueError("Supported image documents are PNG, JPG, JPEG, and PDF.")
    if not contents:
        raise ValueError("The uploaded ECG document is empty.")

    if suffix == ".pdf":
        try:
            document = pdfium.PdfDocument(contents)
            if len(document) == 0:
                raise ValueError("The uploaded PDF contains no pages.")
            pages = []
            for index in range(len(document)):
                page = document[index]
                text_page = page.get_textpage()
                embedded_text = text_page.get_text_range()
                image = page.render(scale=2.0).to_pil().convert("RGB")
                pages.append(
                    ECGImagePage(
                        image=image,
                        page_number=index + 1,
                        embedded_text=embedded_text,
                    )
                )
            return ECGImageDocument(filename, tuple(pages))
        except (pdfium.PdfiumError, OSError, ValueError) as exc:
            if isinstance(exc, ValueError) and str(exc) == "The uploaded PDF contains no pages.":
                raise
            raise ValueError(f"Could not read uploaded PDF: {exc}") from exc

    try:
        with Image.open(BytesIO(contents)) as source:
            expected_formats = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
            if source.format != expected_formats[suffix]:
                raise ValueError(
                    f"The {suffix[1:].upper()} filename does not contain a matching image."
                )
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not decode uploaded ECG image: {exc}") from exc

    return ECGImageDocument(
        filename,
        (ECGImagePage(image=image, page_number=1, embedded_text=""),),
    )


def identify_leads_from_text(text: str) -> tuple[str, ...]:
    """Return canonical lead names only when the PDF text explicitly labels them."""
    found = {
        _LEAD_CANONICAL[match.group(1).lower()]
        for match in _PDF_LEAD_LABEL.finditer(text)
    }
    return tuple(lead for lead in MODEL_LEADS if lead in found)


def detect_grid_lines(image: Image.Image) -> tuple[bool, tuple[int, ...]]:
    """Detect repeated pink/red grid-color bands; this is not physical calibration."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    colored_grid = (
        (red > 105)
        & (red.astype(np.int16) > green.astype(np.int16) * 1.08)
        & (blue.astype(np.int16) > green.astype(np.int16) * 1.02)
        & ((red.astype(np.int16) - green.astype(np.int16)) > 12)
    )
    row_strength = colored_grid.mean(axis=1)
    column_strength = colored_grid.mean(axis=0)
    row_candidates = np.flatnonzero(row_strength >= max(0.08, float(row_strength.max()) * 0.55))
    column_candidates = np.flatnonzero(
        column_strength >= max(0.08, float(column_strength.max()) * 0.55)
    )
    spacing = _repeated_line_spacing(row_candidates)
    spacing += _repeated_line_spacing(column_candidates)
    return bool(spacing), tuple(sorted(set(spacing)))


def _repeated_line_spacing(candidates: np.ndarray) -> list[int]:
    if len(candidates) < 3:
        return []
    groups: list[list[int]] = [[int(candidates[0])]]
    for candidate in candidates[1:]:
        value = int(candidate)
        if value - groups[-1][-1] <= 2:
            groups[-1].append(value)
        else:
            groups.append([value])
    centers = np.asarray([round(float(np.mean(group))) for group in groups])
    if len(centers) < 3:
        return []
    differences = np.diff(centers)
    usable = differences[(differences >= 3) & (differences <= 100)]
    if len(usable) < 2:
        return []
    spacing = int(round(float(np.median(usable))))
    consistent = np.abs(usable - spacing) <= max(2, spacing * 0.18)
    return [spacing] if int(consistent.sum()) >= 2 else []


def inspect_ecg_image_page(
    page: ECGImagePage,
    *,
    manual_rotation_degrees: int | None = None,
) -> ImageInspection:
    """Inspect rotation, OCR, ECG grid, calibration marks, and lead regions."""
    return _inspection_from_result(
        analyze_ecg_image(
            page.image,
            page.embedded_text,
            manual_rotation_degrees=manual_rotation_degrees,
        )
    )


def _inspection_from_result(result: ImageProcessingResult) -> ImageInspection:
    leads = tuple(
        lead
        for lead in MODEL_LEADS
        if lead in result.explicit_leads or lead in result.inferred_leads
    )
    return ImageInspection(
        identified_leads=leads,
        paper_speed_mm_s=result.paper_speed_mm_s,
        gain_mm_per_mv=result.gain_mm_per_mv,
        calibration_confirmed=(
            result.paper_speed_mm_s == 25.0
            and result.gain_mm_per_mv == 10.0
            and result.calibration_confidence >= 0.8
            and result.grid.detected
            and result.grid.pixels_per_mm is not None
            and len(result.calibration_pulses) >= 3
        ),
        grid_detected=result.grid.detected,
        grid_spacing_pixels=tuple(
            int(round(value))
            for value in (result.grid.small_horizontal_px, result.grid.small_vertical_px)
            if value is not None
        ),
        warnings=result.warnings,
        orientation_degrees=result.rotation_degrees,
        orientation_score=result.orientation_score,
        orientation_margin=result.orientation_margin,
        ocr_text=result.ocr_text,
        ocr_confidence=result.ocr_confidence,
        ocr_spans=tuple(result.ocr_spans),
        explicit_leads=result.explicit_leads,
        inferred_leads=result.inferred_leads,
        pixels_per_mm=result.grid.pixels_per_mm,
        large_grid_spacing_pixels=(
            result.grid.large_horizontal_px,
            result.grid.large_vertical_px,
        ),
        grid_confidence=float(result.grid.confidence),
        grid_distortion_fraction=result.grid.distortion_fraction,
        calibration_pulse_count=len(result.calibration_pulses),
        lead_durations=dict(result.lead_durations),
        lead_trace_confidences=dict(result.lead_trace_confidences),
        lead_extraction_confidences=dict(result.lead_extraction_confidences),
        lead_processing_status={
            lead: trace.processing_status
            for lead, trace in result.lead_digitizations.items()
        },
        lead_missing_segments=dict(result.lead_missing_segments),
        lead_digitization_warnings=dict(result.lead_digitization_warnings),
        detected_layout=result.detected_layout,
        boundary_corrected=result.boundary_corrected,
        calibration_confidence=result.calibration_confidence,
        calibration_text_recognized=(
            result.paper_speed_mm_s is not None
            and result.gain_mm_per_mv is not None
            and result.calibration_confidence >= 0.8
        ),
        explicit_lead_confidences=dict(result.explicit_lead_confidences or {}),
        inferred_lead_confidences=dict(result.inferred_lead_confidences or {}),
        rhythm_strips=tuple(result.rhythm_strips),
        rhythm_durations=dict(result.rhythm_durations or {}),
        orientation_confirmed=result.orientation_confirmed,
        deskew_degrees=result.deskew_degrees,
        candidate_pulse_count=len(result.candidate_pulses),
        grid_failure_reason=result.grid.failure_reason,
        printed_measurements={
            name: dict(value)
            for name, value in result.printed_measurements.items()
        },
    )


def process_ecg_image_page(
    page: ECGImagePage,
    *,
    manual_rotation_degrees: int | None = None,
) -> ECGImagePageProcessing:
    """Analyze one page once and validate any complete signal before inference."""
    result = analyze_ecg_image(
        page.image,
        page.embedded_text,
        manual_rotation_degrees=manual_rotation_degrees,
    )
    inspection = _inspection_from_result(result)
    confidence_values = (
        result.ocr_confidence,
        inspection.grid_confidence,
        result.calibration_confidence,
        *result.lead_extraction_confidences.values(),
    )
    confidence = min(confidence_values, default=0.0)
    signal = result.reconstructed_signal
    warnings = list(result.warnings)
    reason = None
    validation_error = None

    if signal is not None:
        try:
            signal, _ = validate_reconstructed_signal(
                signal,
                500.0,
                MODEL_LEADS,
                ("mV",) * len(MODEL_LEADS),
                calibration_confirmed=inspection.calibration_confirmed,
                confidence=confidence,
            )
        except ValueError as exc:
            validation_error = str(exc)
            warnings.append(
                f"Reconstructed signal failed model-contract validation: {validation_error}"
            )
            signal = None

    if signal is None:
        reasons = []
        if inspection.detected_layout == "unconfirmed":
            reasons.append("ECG lead-strip layout could not be reliably confirmed")
        if len(result.explicit_leads) < len(MODEL_LEADS):
            reasons.append(
                f"only {len(result.explicit_leads)} of 12 lead labels were OCR-confirmed"
            )
        if len(result.lead_waveforms) < len(MODEL_LEADS):
            reasons.append(
                f"only {len(result.lead_waveforms)} of 12 lead strips have calibrated time and voltage samples"
            )
        short_durations = [
            duration
            for duration in result.lead_durations.values()
            if duration < 10.0
        ]
        if short_durations:
            reasons.append(
                "observed lead strips span "
                f"{min(short_durations):.2f}-{max(short_durations):.2f} seconds, "
                "not the required 10 seconds"
            )
        missing_leads = [
            lead for lead, gaps in result.lead_missing_segments.items() if gaps
        ]
        if missing_leads:
            reasons.append(
                "untraced waveform gaps remain in leads " + ", ".join(missing_leads)
            )
        if not inspection.grid_detected:
            grid_msg = (
                f"ECG grid periodicity was not confirmed ({inspection.grid_failure_reason})"
                if inspection.grid_failure_reason
                else "ECG grid spacing was not established"
            )
            reasons.append(grid_msg)
        if not inspection.calibration_confirmed:
            if inspection.calibration_text_recognized:
                reasons.append(
                    "printed calibration metadata was recognized, but physical calibration "
                    "was not confirmed by grid scale and at least three row-aligned pulses"
                )
            else:
                reasons.append("paper speed and gain were not confirmed as 25 mm/s and 10 mm/mV")
        elif inspection.calibration_pulse_count < 3:
            reasons.append(
                f"only {inspection.calibration_pulse_count} row-aligned 1 mV calibration pulses were confirmed"
            )
        if validation_error is not None:
            reasons.append(f"model-contract validation failed: {validation_error}")
        if signal is None:
            reasons.append(
                "raster-derived samples resampled onto a display grid do not "
                "establish native 500 Hz acquisition"
            )
        if not reasons:
            reasons.append("required signal properties were not all established")
        reason = (
            "Automated model inference is disabled because complete 12-lead ECG "
            "digitization could not be validated by the image digitization method: "
            + "; ".join(reasons)
            + "."
        )

    reconstruction = ReconstructionResult(
        signal=signal,
        confidence=(
            confidence
            if result.lead_regions or result.calibration_pulses
            else None
        ),
        warnings=tuple(warnings),
        reason=reason,
        lead_waveforms=dict(result.lead_waveforms),
        lead_regions={
            region.lead: region
            for region in result.lead_regions
            if region.lead in MODEL_LEADS and region.label_source in {"OCR", "OCR-individual"}
        },
        lead_durations=dict(result.lead_durations),
        lead_trace_confidences=dict(result.lead_trace_confidences),
        lead_missing_segments=dict(result.lead_missing_segments),
        lead_digitization_warnings=dict(result.lead_digitization_warnings),
        lead_digitizations=dict(result.lead_digitizations),
        lead_extraction_confidences=dict(result.lead_extraction_confidences),
        rhythm_waveforms=dict(result.rhythm_waveforms or {}),
        rhythm_durations=dict(result.rhythm_durations or {}),
    )
    return ECGImagePageProcessing(
        inspection=inspection,
        reconstruction=reconstruction,
        enhanced_image=result.enhanced_image,
        diagnostic_images=dict(result.diagnostic_images or {}),
        preprocessing_diagnostics=dict(getattr(result, "preprocessing_diagnostics", None) or {}),
    )


def reconstruct_ecg_image(
    page: ECGImagePage,
    *,
    manual_rotation_degrees: int | None = None,
) -> ReconstructionResult:
    """Return partial traces and a signal only when the full contract is validated."""
    return process_ecg_image_page(
        page, manual_rotation_degrees=manual_rotation_degrees
    ).reconstruction


def validate_reconstructed_signal(
    signal: np.ndarray,
    sampling_rate_hz: float,
    lead_names: Sequence[str],
    units: Sequence[str],
    *,
    calibration_confirmed: bool,
    confidence: float,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Enforce explicit image metadata and the existing model input contract."""
    if not calibration_confirmed:
        raise ValueError("Image calibration must be explicitly confirmed.")
    if not np.isfinite(confidence) or not 0.82 <= confidence <= 1.0:
        raise ValueError("Image reconstruction confidence must be at least 0.82.")
    normalized_units = tuple(str(unit).strip().lower() for unit in units)
    if len(normalized_units) != len(lead_names) or any(
        unit not in {"mv", "millivolt", "millivolts"} for unit in normalized_units
    ):
        raise ValueError("Reconstructed signal units must be explicitly established as mV.")
    ordered, canonical_leads = validate_ecg_signal(
        signal, sampling_rate_hz, lead_names
    )
    return ordered, canonical_leads


def inspection_as_dict(inspection: ImageInspection) -> dict[str, Any]:
    """Convert inspection evidence to a JSON-friendly mapping."""
    return {
        "identified_leads": list(inspection.identified_leads),
        "detected_layout": inspection.detected_layout,
        "boundary_corrected": inspection.boundary_corrected,
        "paper_speed_mm_s": inspection.paper_speed_mm_s,
        "gain_mm_per_mv": inspection.gain_mm_per_mv,
        "calibration_confirmed": inspection.calibration_confirmed,
        "calibration_text_recognized": inspection.calibration_text_recognized,
        "calibration_confidence": inspection.calibration_confidence,
        "grid_detected": inspection.grid_detected,
        "grid_spacing_pixels": list(inspection.grid_spacing_pixels),
        "large_grid_spacing_pixels": list(inspection.large_grid_spacing_pixels),
        "pixels_per_mm": inspection.pixels_per_mm,
        "grid_confidence": inspection.grid_confidence,
        "grid_distortion_fraction": inspection.grid_distortion_fraction,
        "orientation_degrees": inspection.orientation_degrees,
        "orientation_confirmed": inspection.orientation_confirmed,
        "orientation_score": inspection.orientation_score,
        "orientation_margin": inspection.orientation_margin,
        "deskew_degrees": inspection.deskew_degrees,
        "ocr_confidence": inspection.ocr_confidence,
        "explicit_leads": list(inspection.explicit_leads),
        "explicit_lead_confidences": inspection.explicit_lead_confidences,
        "inferred_leads": list(inspection.inferred_leads),
        "inferred_lead_confidences": inspection.inferred_lead_confidences,
        "calibration_pulse_count": inspection.calibration_pulse_count,
        "candidate_pulse_count": inspection.candidate_pulse_count,
        "grid_failure_reason": inspection.grid_failure_reason,
        "lead_durations_seconds": inspection.lead_durations,
        "lead_trace_confidences": inspection.lead_trace_confidences,
        "lead_extraction_confidences": inspection.lead_extraction_confidences,
        "lead_processing_status": inspection.lead_processing_status,
        "lead_missing_segments_seconds": inspection.lead_missing_segments,
        "lead_digitization_warnings": inspection.lead_digitization_warnings,
        "rhythm_strips": list(inspection.rhythm_strips),
        "rhythm_durations_seconds": inspection.rhythm_durations,
        "warnings": list(inspection.warnings),
    }
