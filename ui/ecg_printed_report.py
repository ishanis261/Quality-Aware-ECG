"""Structured OCR extraction for printed 12-lead ECG report headers and footers.

This module reads text printed on the source ECG printout (patient/report metadata,
printed measurements, paper speed/gain, and printed machine interpretation) while
keeping OCR values strictly separate from independently calculated waveform values
and trained-model inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from ui.ecg_image_processing import (
    OCRSpan,
    _merge_same_line_spans,
    _normalize_ink_for_ocr,
    _normalize_lead_token,
    _ocr_engine,
    _parse_ocr,
    _rotate,
    _to_bgr,
)


MIN_OCR_FIELD_CONFIDENCE = 0.55
MIN_OCR_TEXT_CONFIDENCE = 0.50
OCR_SOURCE_LABEL = "Printed on ECG report (OCR-extracted — unconfirmed machine printout)"


@dataclass(frozen=True)
class PrintedOCRField:
    """One field parsed from printed text on the ECG report or embedded PDF text."""

    label: str
    value: str
    status: str  # "extracted_unconfirmed" or "unavailable"
    source_text: str | None = None
    confidence: float | None = None
    source_region: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class PrintedECGReport:
    """Printed metadata, printout measurements, and machine text extracted via OCR."""

    patient_metadata: tuple[PrintedOCRField, ...]
    printed_hr: PrintedOCRField
    printed_pr: PrintedOCRField
    printed_qrs: PrintedOCRField
    printed_qt_qtc: PrintedOCRField
    printed_axes: PrintedOCRField
    printed_paper_speed: PrintedOCRField
    printed_gain: PrintedOCRField
    printed_interpretation: PrintedOCRField
    raw_header_lines: tuple[tuple[str, float, str], ...]
    ocr_engine_name: str = "RapidOCR (ONNXRuntime)"
    source_label: str = OCR_SOURCE_LABEL


_HR_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])|(?<=ms)|(?<=bpm))(?:HR|Heart\s*Rate|Vent\.?\s*rate|Ventricular\s*rate)\s*[:=\-：]?\s*(\d{2,3})\s*(?:bpm|/min)?(?![0-9])",
    re.IGNORECASE,
)
_PR_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])|(?<=bpm)|(?<=ms)|(?<=/min))(?:P[\-\s]?R(?:\s*int(?:erval)?)?|PR\s*int)\s*[:=\-：]?\s*(\d{2,3})\s*(?:ms)?(?![0-9])",
    re.IGNORECASE,
)
_QRS_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])|(?<=bpm)|(?<=ms)|(?<=/min))(?:QRSd?|QRS\s*dur(?:ation)?)\s*[:=\-：]?\s*(\d{2,3})\s*(?:ms)?(?![0-9])",
    re.IGNORECASE,
)
_QT_QTC_SLASH_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])|(?<=bpm)|(?<=ms)|(?<=/min))QT\s*/\s*QTc(?:[BFH])?\s*[:=\-：]?\s*(\d{3})\s*/\s*(\d{3})\s*(?:ms)?(?![0-9])",
    re.IGNORECASE,
)
_QT_ONLY_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])|(?<=bpm)|(?<=ms)|(?<=/min))QT(?:\s*int(?:erval)?)?\s*[:=\-：]?\s*(\d{3})\s*(?:ms)?(?![0-9])",
    re.IGNORECASE,
)
_QTC_ONLY_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])|(?<=bpm)|(?<=ms)|(?<=/min))QTc[BFH]?\s*[:=\-：]?\s*(\d{3})\s*(?:ms)?(?![0-9])",
    re.IGNORECASE,
)
_AXES_PATTERN = re.compile(
    r"(?:P[\-\s/]+R[\-\s/]+T|P[\-\s/]+QRS[\-\s/]+T|Axes?|Axis)\s*[:=\-：]?\s*([+-]?\d{1,3}\s*°?(?:\s+[+-]?\d{1,3}\s*°?){0,2})",
    re.IGNORECASE,
)
_SPEED_PATTERN = re.compile(
    r"(?<![0-9.])(12\.5|25|50)\s*mm\s*/\s*s(?:ec(?:ond)?s?)?(?![A-Za-z])",
    re.IGNORECASE,
)
_GAIN_PATTERN = re.compile(
    r"(?<![0-9.])(2\.5|5|10|20)\s*mm\s*/\s*m[vV](?![A-Za-z0-9])",
    re.IGNORECASE,
)
_ID_PATTERN = re.compile(
    r"\b(?:Patient\s*ID|Pat\.?\s*ID|PID|MRN|ID)\s*[:=\-：#]?\s*((?:(?!(?:HR|PR|QRS|QT)\s*[:=\-：\d])[A-Za-z0-9\-_]){2,24})",
    re.IGNORECASE,
)
_DATE_TIME_PATTERN = re.compile(
    r"\b(\d{4}[-/]\d{2}[-/]\d{2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?)\b"
)
_AGE_SEX_PATTERN = re.compile(
    r"\b(\d{1,3}\s*(?:yrs?|yo|years?)(?:\s*(?:Male|Female|M|F))?|(?:Male|Female|Sex\s*[:=]?\s*(?:Male|Female|M|F)))\b",
    re.IGNORECASE,
)
_FILTER_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?\s*[-–~]\s*\d+(?:\.\d+)?\s*Hz|AC\s*\d{2}\s*Hz|(?:LP|HP|EMG)\s*[:=]?\s*\d+(?:\.\d+)?\s*Hz|50\s*Hz|60\s*Hz|500\s*Hz)\b",
    re.IGNORECASE,
)
_INTERP_NOISE_PATTERN = re.compile(
    r"^(?:[:：=\-]?\s*\d+(?:[./\-:]\d+)*\s*(?:bpm|ms|mm/s|mm/mv|hz)?|mm/s|mm/mv|bpm|ms|hz|lead\s+[a-z0-9]+|(?:axis|axes|interpretation|hr|pr|qrs|qtc?)\s*[:：\-]?)$",
    re.IGNORECASE,
)
_LABEL_ONLY_PREFIX = re.compile(
    r"^(?:HR|PR|P[\-\s]?R|QRS|QT|QTc[BFH]?|Axis)\s*[:：\-=]?$",
    re.IGNORECASE,
)
_VALUE_FRAGMENT = re.compile(
    r"^[:：\-=]?\s*\d+(?:\.\d+)?(?:\s*(?:ms|bpm|°))?$",
    re.IGNORECASE,
)


def _line_chains_from_spans(spans: Sequence[OCRSpan]) -> list[OCRSpan]:
    """Assemble closely spaced spans on the same baseline without merging distinct columns."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: ((s.box[1] + s.box[3]) / 2.0, s.box[0]))
    chains: list[list[OCRSpan]] = []
    for span in ordered:
        sh = max(8.0, span.box[3] - span.box[1])
        scy = (span.box[1] + span.box[3]) / 2.0
        placed = False
        for chain in reversed(chains):
            last = chain[-1]
            lh = max(8.0, last.box[3] - last.box[1])
            lcy = (last.box[1] + last.box[3]) / 2.0
            gap = span.box[0] - last.box[2]
            if (
                abs(scy - lcy) <= max(8.0, 0.55 * min(sh, lh))
                and -6.0 <= gap <= max(26.0, 2.4 * max(sh, lh))
            ):
                chain.append(span)
                placed = True
                break
        if not placed:
            chains.append([span])

    assembled: list[OCRSpan] = list(spans)
    seen = {(s.text, round(s.box[0], 1), round(s.box[1], 1)) for s in spans}
    for chain in chains:
        if len(chain) < 2:
            continue
        text = " ".join(part.text.strip() for part in chain if part.text.strip())
        key = (text, round(chain[0].box[0], 1), round(chain[0].box[1], 1))
        if key in seen:
            continue
        seen.add(key)
        assembled.append(
            OCRSpan(
                text=text,
                confidence=float(min(part.confidence for part in chain)),
                box=(
                    min(part.box[0] for part in chain),
                    min(part.box[1] for part in chain),
                    max(part.box[2] for part in chain),
                    max(part.box[3] for part in chain),
                ),
                source=chain[0].source,
            )
        )
    for idx, anchor in enumerate(ordered):
        if _LABEL_ONLY_PREFIX.match(anchor.text.strip()):
            ah = max(8.0, anchor.box[3] - anchor.box[1])
            acy = (anchor.box[1] + anchor.box[3]) / 2.0
            for follower in ordered[idx + 1 : idx + 10]:
                fh = max(8.0, follower.box[3] - follower.box[1])
                fcy = (follower.box[1] + follower.box[3]) / 2.0
                gap = follower.box[0] - anchor.box[2]
                if (
                    abs(acy - fcy) <= max(14.0, max(ah, fh))
                    and -6.0 <= gap <= max(110.0, 5.5 * max(ah, fh))
                    and _VALUE_FRAGMENT.match(follower.text.strip())
                ):
                    text = f"{anchor.text.strip()} {follower.text.strip()}"
                    key = (text, round(anchor.box[0], 1), round(anchor.box[1], 1))
                    if key not in seen:
                        seen.add(key)
                        assembled.append(
                            OCRSpan(
                                text=text,
                                confidence=float(min(anchor.confidence, follower.confidence)),
                                box=(
                                    min(anchor.box[0], follower.box[0]),
                                    min(anchor.box[1], follower.box[1]),
                                    max(anchor.box[2], follower.box[2]),
                                    max(anchor.box[3], follower.box[3]),
                                ),
                                source=anchor.source,
                            )
                        )
    return assembled


def scan_printed_banner_spans(
    image: Image.Image | np.ndarray,
    *,
    rotation_degrees: int = 0,
) -> list[OCRSpan]:
    """Run targeted illumination-normalized OCR on top header and bottom footer strips."""
    bgr = _to_bgr(image) if isinstance(image, Image.Image) else image
    if bgr is None or bgr.size == 0:
        return []
    oriented = _rotate(bgr, rotation_degrees) if rotation_degrees in (90, 180, 270) else bgr
    height, width = oriented.shape[:2]
    if min(height, width) < 120:
        return []

    pad = 16
    bands = (
        ("printed-header", 0, max(60, int(round(height * 0.24)))),
        ("printed-footer", max(0, int(round(height * 0.80))), height),
    )
    all_spans: list[OCRSpan] = []
    max_tile_w = 1540
    tile_step = 1200

    for source, y0, y1 in bands:
        crop = oriented[y0:y1, :]
        if crop.size == 0:
            continue
        x_starts = (
            list(range(0, max(1, width - tile_step + 1), tile_step))
            if width > max_tile_w
            else [0]
        )
        if x_starts[-1] + max_tile_w < width:
            x_starts.append(max(0, width - max_tile_w))

        band_spans: list[OCRSpan] = []
        for x0 in x_starts:
            x1 = min(width, x0 + max_tile_w) if width > max_tile_w else width
            tile = crop[:, x0:x1]
            norm = _normalize_ink_for_ocr(tile)
            scale = min(2.0, max(1.25, 320.0 / float(max(tile.shape[0], 1))))
            scale = min(scale, 1300.0 / float(max(norm.shape[:2])))
            scale = max(1.0, scale)
            resized = (
                cv2.resize(norm, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                if scale > 1.05
                else norm
            )
            raw_spans = _parse_ocr(
                _ocr_engine()(resized, use_cls=False),
                source=source,
                scale=scale if scale > 1.05 else 1.0,
                offset=(x0 - pad, y0 - pad),
            )
            if not raw_spans:
                otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
                otsu_img = (
                    cv2.resize(otsu, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    if scale > 1.05
                    else otsu
                )
                raw_spans = _parse_ocr(
                    _ocr_engine()(otsu_img, use_cls=False),
                    source=source,
                    scale=scale if scale > 1.05 else 1.0,
                    offset=(x0 - pad, y0 - pad),
                )
            band_spans.extend(raw_spans)
        all_spans.extend(_merge_same_line_spans(_line_chains_from_spans(band_spans)))
    return all_spans


def _dedupe_spans(spans: Sequence[OCRSpan]) -> list[OCRSpan]:
    best: dict[tuple[str, int, int], OCRSpan] = {}
    for span in spans:
        text = " ".join(span.text.split()).strip()
        if not text:
            continue
        key = (text.lower(), int(round(span.box[0] / 12.0)), int(round(span.box[1] / 12.0)))
        if key not in best or span.confidence > best[key].confidence:
            best[key] = OCRSpan(text=text, confidence=span.confidence, box=span.box, source=span.source)
    return sorted(best.values(), key=lambda s: ((s.box[1] + s.box[3]) / 2.0, s.box[0]))


def _best_pattern_match(
    label: str,
    pattern: re.Pattern[str],
    spans: Sequence[OCRSpan],
    embedded_lines: Sequence[str],
    *,
    formatter: Any,
    validator: Any = None,
    min_confidence: float = MIN_OCR_FIELD_CONFIDENCE,
) -> PrintedOCRField:
    candidates: list[tuple[float, str, str, str]] = []
    for span in spans:
        for match in pattern.finditer(span.text):
            formatted = formatter(match)
            if formatted is None:
                continue
            if validator is not None and not validator(match):
                continue
            candidates.append((float(span.confidence), formatted, span.text, span.source))
    for line in embedded_lines:
        for match in pattern.finditer(line):
            formatted = formatter(match)
            if formatted is None:
                continue
            if validator is not None and not validator(match):
                continue
            candidates.append((1.0, formatted, line.strip(), "embedded-pdf-text"))

    if not candidates:
        return PrintedOCRField(
            label=label,
            value="Unavailable",
            status="unavailable",
            reason="Not detected in printed OCR or PDF text layer.",
        )

    candidates.sort(key=lambda item: (item[0] >= min_confidence, item[0], len(item[2])), reverse=True)
    conf, value, source_text, source_region = candidates[0]
    if conf < min_confidence:
        return PrintedOCRField(
            label=label,
            value="Unavailable",
            status="unavailable",
            source_text=source_text,
            confidence=conf,
            source_region=source_region,
            reason=f"Candidate OCR confidence {conf:.0%} is below the {min_confidence:.0%} threshold.",
        )
    return PrintedOCRField(
        label=label,
        value=value,
        status="extracted_unconfirmed",
        source_text=source_text,
        confidence=conf,
        source_region=source_region,
    )


_REPEATED_CHAR_RUN_PATTERN = re.compile(r"(.)\1\1")


def _is_interpretation_candidate(
    span: OCRSpan,
    image_height: int | None,
    consumed_texts: set[str],
) -> bool:
    text = span.text.strip()
    if len(text) < 4 or not re.search(r"[A-Za-z]{3,}", text):
        return False
    if text in consumed_texts:
        return False
    if _normalize_lead_token(text, allow_label_zone_aliases=True) is not None:
        return False
    if _INTERP_NOISE_PATTERN.match(text):
        return False
    # Reject single-token waveform/grid OCR hallucinations (e.g., "MOYYY", "LLL").
    if not re.search(r"\s", text):
        if _REPEATED_CHAR_RUN_PATTERN.search(text):
            return False
        if float(span.confidence) < 0.75:
            return False
    in_banner_source = span.source in {"printed-header", "printed-footer", "metadata-header", "metadata-footer"}
    if not in_banner_source and image_height:
        cy = (span.box[1] + span.box[3]) / 2.0
        if 0.25 * image_height < cy < 0.80 * image_height:
            return False
    if (
        _HR_PATTERN.search(text)
        or _PR_PATTERN.search(text)
        or _QRS_PATTERN.search(text)
        or _QT_QTC_SLASH_PATTERN.search(text)
        or _QT_ONLY_PATTERN.search(text)
        or _QTC_ONLY_PATTERN.search(text)
        or _SPEED_PATTERN.search(text)
        or _GAIN_PATTERN.search(text)
        or _ID_PATTERN.search(text)
        or _DATE_TIME_PATTERN.fullmatch(text)
        or _AGE_SEX_PATTERN.fullmatch(text)
        or _FILTER_PATTERN.fullmatch(text)
        or _AXES_PATTERN.search(text)
    ):
        return False
    return True


def _collapse_overlapping_lines(spans: Sequence[OCRSpan]) -> list[OCRSpan]:
    """Keep best-spaced, longest lines when OCR emits overlapping/compressed duplicates."""
    ordered = sorted(
        spans,
        key=lambda s: (s.text.count(" "), len(s.text), s.confidence),
        reverse=True,
    )
    kept: list[OCRSpan] = []
    for span in ordered:
        compact = re.sub(r"\s+", "", span.text).lower()
        if any(
            compact in re.sub(r"\s+", "", existing.text).lower()
            and abs((span.box[1] + span.box[3]) - (existing.box[1] + existing.box[3])) <= 24.0
            for existing in kept
        ):
            continue
        kept.append(span)
    return sorted(kept, key=lambda s: (s.box[1], s.box[0]))


def parse_printed_ecg_report(
    spans: Sequence[OCRSpan],
    *,
    embedded_text: str = "",
    image_height: int | None = None,
    min_confidence: float = MIN_OCR_FIELD_CONFIDENCE,
) -> PrintedECGReport:
    """Parse OCR spans and embedded text into structured unconfirmed printout fields."""
    deduped = _dedupe_spans(spans)
    chained = _dedupe_spans(_merge_same_line_spans(_line_chains_from_spans(deduped)))
    embedded_lines = [line.strip() for line in embedded_text.splitlines() if line.strip()]

    printed_hr = _best_pattern_match(
        "Printed heart rate",
        _HR_PATTERN,
        chained,
        embedded_lines,
        formatter=lambda m: f"{int(m.group(1))} bpm",
        validator=lambda m: 20 <= int(m.group(1)) <= 300,
        min_confidence=min_confidence,
    )
    printed_pr = _best_pattern_match(
        "Printed PR interval",
        _PR_PATTERN,
        chained,
        embedded_lines,
        formatter=lambda m: f"{int(m.group(1))} ms",
        validator=lambda m: 40 <= int(m.group(1)) <= 600,
        min_confidence=min_confidence,
    )
    printed_qrs = _best_pattern_match(
        "Printed QRS duration",
        _QRS_PATTERN,
        chained,
        embedded_lines,
        formatter=lambda m: f"{int(m.group(1))} ms",
        validator=lambda m: 30 <= int(m.group(1)) <= 350,
        min_confidence=min_confidence,
    )

    qt_qtc_slash = _best_pattern_match(
        "Printed QT / QTc",
        _QT_QTC_SLASH_PATTERN,
        chained,
        embedded_lines,
        formatter=lambda m: f"{int(m.group(1))} / {int(m.group(2))} ms",
        validator=lambda m: 150 <= int(m.group(1)) <= 900 and 150 <= int(m.group(2)) <= 900,
        min_confidence=min_confidence,
    )
    if qt_qtc_slash.status == "extracted_unconfirmed":
        printed_qt_qtc = qt_qtc_slash
    else:
        qt_only = _best_pattern_match(
            "Printed QT",
            _QT_ONLY_PATTERN,
            chained,
            embedded_lines,
            formatter=lambda m: f"{int(m.group(1))} ms",
            validator=lambda m: 150 <= int(m.group(1)) <= 900,
            min_confidence=min_confidence,
        )
        qtc_only = _best_pattern_match(
            "Printed QTc",
            _QTC_ONLY_PATTERN,
            chained,
            embedded_lines,
            formatter=lambda m: f"{int(m.group(1))} ms",
            validator=lambda m: 150 <= int(m.group(1)) <= 900,
            min_confidence=min_confidence,
        )
        if qt_only.status == "extracted_unconfirmed" and qtc_only.status == "extracted_unconfirmed":
            confs = [c for c in (qt_only.confidence, qtc_only.confidence) if c is not None]
            printed_qt_qtc = PrintedOCRField(
                label="Printed QT / QTc",
                value=f"{qt_only.value.removesuffix(' ms')} / {qtc_only.value}",
                status="extracted_unconfirmed",
                source_text=f"{qt_only.source_text or ''} | {qtc_only.source_text or ''}".strip(" |"),
                confidence=min(confs) if confs else None,
                source_region=qt_only.source_region or qtc_only.source_region,
            )
        elif qt_only.status == "extracted_unconfirmed":
            printed_qt_qtc = PrintedOCRField(
                label="Printed QT / QTc",
                value=f"QT {qt_only.value} (QTc unavailable)",
                status="extracted_unconfirmed",
                source_text=qt_only.source_text,
                confidence=qt_only.confidence,
                source_region=qt_only.source_region,
            )
        elif qtc_only.status == "extracted_unconfirmed":
            printed_qt_qtc = PrintedOCRField(
                label="Printed QT / QTc",
                value=f"QTc {qtc_only.value} (QT unavailable)",
                status="extracted_unconfirmed",
                source_text=qtc_only.source_text,
                confidence=qtc_only.confidence,
                source_region=qtc_only.source_region,
            )
        else:
            printed_qt_qtc = qt_qtc_slash

    printed_axes = _best_pattern_match(
        "Printed P / QRS / T axes",
        _AXES_PATTERN,
        chained,
        embedded_lines,
        formatter=lambda m: " ".join(m.group(1).replace("°", "").split()) + "°",
        min_confidence=min_confidence,
    )
    printed_speed = _best_pattern_match(
        "Printed paper speed",
        _SPEED_PATTERN,
        chained,
        embedded_lines,
        formatter=lambda m: f"{float(m.group(1)):g} mm/s",
        min_confidence=min_confidence,
    )
    printed_gain = _best_pattern_match(
        "Printed gain",
        _GAIN_PATTERN,
        chained,
        embedded_lines,
        formatter=lambda m: f"{float(m.group(1)):g} mm/mV",
        min_confidence=min_confidence,
    )

    patient_metadata: list[PrintedOCRField] = [
        _best_pattern_match(
            "Patient / record ID",
            _ID_PATTERN,
            chained,
            embedded_lines,
            formatter=lambda m: m.group(1).strip(),
            min_confidence=min_confidence,
        ),
        _best_pattern_match(
            "Recorded date / time",
            _DATE_TIME_PATTERN,
            chained,
            embedded_lines,
            formatter=lambda m: m.group(1).strip(),
            min_confidence=min_confidence,
        ),
        _best_pattern_match(
            "Age / sex metadata",
            _AGE_SEX_PATTERN,
            chained,
            embedded_lines,
            formatter=lambda m: " ".join(m.group(1).split()),
            min_confidence=min_confidence,
        ),
        _best_pattern_match(
            "Filter / acquisition settings",
            _FILTER_PATTERN,
            chained,
            embedded_lines,
            formatter=lambda m: " ".join(m.group(1).split()),
            min_confidence=min_confidence,
        ),
    ]
    if printed_axes.status == "extracted_unconfirmed":
        patient_metadata.append(printed_axes)

    consumed = {
        field.source_text
        for field in (
            printed_hr,
            printed_pr,
            printed_qrs,
            printed_qt_qtc,
            printed_axes,
            printed_speed,
            printed_gain,
            *patient_metadata,
        )
        if field.source_text
    }

    interp_spans = _collapse_overlapping_lines(
        [
            span
            for span in chained
            if span.confidence >= MIN_OCR_TEXT_CONFIDENCE
            and _is_interpretation_candidate(span, image_height, consumed)
        ]
    )
    if interp_spans:
        interp_text = "\n".join(span.text for span in interp_spans)
        printed_interpretation = PrintedOCRField(
            label="Printed automated ECG interpretation",
            value=interp_text,
            status="extracted_unconfirmed",
            source_text=interp_text,
            confidence=float(np.mean([span.confidence for span in interp_spans])),
            source_region=", ".join(sorted({span.source for span in interp_spans})),
        )
    else:
        low_interp = _collapse_overlapping_lines(
            [
                span
                for span in chained
                if _is_interpretation_candidate(span, image_height, consumed)
            ]
        )
        if low_interp:
            printed_interpretation = PrintedOCRField(
                label="Printed automated ECG interpretation",
                value="Unavailable",
                status="unavailable",
                source_text="\n".join(span.text for span in low_interp),
                confidence=float(np.mean([span.confidence for span in low_interp])),
                source_region=", ".join(sorted({span.source for span in low_interp})),
                reason=(
                    "Detected header text did not reach minimum OCR confidence "
                    f"({MIN_OCR_TEXT_CONFIDENCE:.0%})."
                ),
            )
        else:
            printed_interpretation = PrintedOCRField(
                label="Printed automated ECG interpretation",
                value="Unavailable",
                status="unavailable",
                reason="No printed automated ECG interpretation text was confidently recognized.",
            )

    raw_banner_spans = _collapse_overlapping_lines(
        [
            span
            for span in chained
            if (
                span.source in {"printed-header", "printed-footer", "metadata-header", "metadata-footer"}
                or (image_height is not None and (span.box[1] + span.box[3]) / 2.0 <= 0.25 * image_height)
                or (image_height is not None and (span.box[1] + span.box[3]) / 2.0 >= 0.80 * image_height)
            )
        ]
    )
    raw_header_lines = tuple(
        (span.text, float(span.confidence), span.source)
        for span in raw_banner_spans
    )

    return PrintedECGReport(
        patient_metadata=tuple(patient_metadata),
        printed_hr=printed_hr,
        printed_pr=printed_pr,
        printed_qrs=printed_qrs,
        printed_qt_qtc=printed_qt_qtc,
        printed_axes=printed_axes,
        printed_paper_speed=printed_speed,
        printed_gain=printed_gain,
        printed_interpretation=printed_interpretation,
        raw_header_lines=raw_header_lines,
        ocr_engine_name=(
            "Embedded PDF text + RapidOCR (ONNXRuntime)"
            if embedded_lines
            else "RapidOCR (ONNXRuntime)"
        ),
    )


def extract_printed_ecg_report(
    image: Image.Image | np.ndarray | None,
    *,
    ocr_spans: Sequence[OCRSpan] = (),
    ocr_text: str = "",
    embedded_text: str = "",
    rotation_degrees: int = 0,
    run_targeted_ocr: bool = True,
) -> PrintedECGReport:
    """Combine existing OCR spans with targeted header/footer OCR when needed."""
    spans = list(ocr_spans)
    image_height: int | None = None
    if image is not None:
        if isinstance(image, Image.Image):
            image_height = image.height if rotation_degrees not in (90, 270) else image.width
        else:
            image_height = (
                image.shape[0] if rotation_degrees not in (90, 270) else image.shape[1]
            )
        has_printed_banner = any(
            span.source in {"printed-header", "printed-footer"} for span in spans
        )
        if run_targeted_ocr and not has_printed_banner:
            spans.extend(
                scan_printed_banner_spans(image, rotation_degrees=rotation_degrees)
            )

    if not spans and ocr_text.strip():
        for idx, line in enumerate(ocr_text.splitlines()):
            clean = line.strip()
            if clean:
                spans.append(
                    OCRSpan(
                        text=clean,
                        confidence=0.75,
                        box=(0.0, float(idx * 24), 400.0, float(idx * 24 + 20)),
                        source="page-text-fallback",
                    )
                )

    return parse_printed_ecg_report(
        spans,
        embedded_text=embedded_text,
        image_height=image_height,
    )


def printed_report_as_dict(report: PrintedECGReport) -> dict[str, Any]:
    """Serialize printed OCR extraction fields cleanly."""
    def _field_dict(field: PrintedOCRField) -> dict[str, Any]:
        return {
            "label": field.label,
            "value": field.value,
            "status": field.status,
            "source_text": field.source_text,
            "confidence": field.confidence,
            "source_region": field.source_region,
            "reason": field.reason,
        }

    return {
        "source_label": report.source_label,
        "ocr_engine": report.ocr_engine_name,
        "patient_metadata": [_field_dict(f) for f in report.patient_metadata],
        "printed_hr": _field_dict(report.printed_hr),
        "printed_pr": _field_dict(report.printed_pr),
        "printed_qrs": _field_dict(report.printed_qrs),
        "printed_qt_qtc": _field_dict(report.printed_qt_qtc),
        "printed_axes": _field_dict(report.printed_axes),
        "printed_paper_speed": _field_dict(report.printed_paper_speed),
        "printed_gain": _field_dict(report.printed_gain),
        "printed_interpretation": _field_dict(report.printed_interpretation),
        "raw_header_lines": [
            {"text": text, "confidence": conf, "source_region": region}
            for text, conf, region in report.raw_header_lines
        ],
    }
