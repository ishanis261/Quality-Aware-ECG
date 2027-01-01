"""Structured, non-diagnostic clinical knowledge for the five PTB-XL superclasses.

Provides deterministic, human-reviewable educational context for ``NORM``, ``MI``,
``STTC``, ``HYP``, and ``CD`` outputs produced by the research models.

Safety boundaries:
- Never generates diagnoses or equates a model/waveform pattern with a confirmed disease.
- Never recommends medications, dosages, or specific treatment prescriptions.
- Only surfaces class-level knowledge when backed by validated, available evidence.
- Handles inconclusive results, low-reliability signals, and model disagreement safely
  without false reassurance.
- Uses friendly model names and never exposes raw uncalibrated probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ui.risk_assessment import (
    ABNORMAL_CLASSES,
    CLASS_GUIDANCE,
    EMERGENCY_WARNING,
    MODEL_CLASSES,
    NORMAL_GUIDANCE,
)

FRIENDLY_MODEL_NAMES: dict[str, str] = {
    "cnn": "1D CNN",
    "random_forest": "Random Forest",
    "xgboost": "Baseline XGBoost",
    "reliability_guided_xgboost_full": "Reliability-Guided XGBoost",
}

GENERAL_EMERGENCY_WARNING_SIGNS: tuple[str, ...] = (
    "New or worsening chest pain, pressure, tightness, or discomfort",
    "Severe shortness of breath or difficulty breathing at rest",
    "Fainting, collapse, or sudden severe dizziness",
    "Sudden severe palpitations or an unusually fast, slow, or irregular pulse with symptoms",
)

NON_DIAGNOSTIC_DISCLAIMER = (
    "Educational research guidance only — not a clinical diagnosis, triage decision, "
    "or treatment recommendation. Model predictions and waveform findings do not confirm "
    "or rule out disease and do not replace evaluation by a qualified clinician. "
    "This system does not recommend medications."
)

EVIDENCE_DISTINCTION_BASE = (
    "Evidence distinction: Model outputs are research flags from saved PTB-XL models; "
    "waveform estimates are algorithm-derived signal features; printed report text (if "
    "present) is unverified OCR extraction. None of these are confirmed clinical diagnoses."
)


def _friendly_model_name(model_key: str) -> str:
    return FRIENDLY_MODEL_NAMES.get(model_key, "Evaluated model")


@dataclass(frozen=True)
class ClinicalKnowledgeEntry:
    """Static, reviewed educational knowledge for one PTB-XL superclass."""

    class_code: str
    title: str
    plain_language_explanation: str
    ecg_pattern_overview: str
    possible_clinical_significance: str
    suggested_investigations: tuple[str, ...]
    specialist_consultation: str
    urgency_by_category: Mapping[str, str]
    emergency_warning_signs: tuple[str, ...]
    non_diagnostic_note: str


@dataclass(frozen=True)
class ClinicalInterpretationItem:
    """Evidence-gated clinical knowledge attached to one active assessment finding."""

    class_code: str
    title: str
    evidence_source: str  # "model_prediction"
    evidence_status: str  # "unanimous_positive" | "partial_support" | "disagreement" | "low_reliability_flagged" | "unanimous_norm"
    evidence_summary: str
    supporting_models: tuple[str, ...]
    supporting_model_count: int
    valid_model_count: int
    plain_language_explanation: str
    ecg_pattern_overview: str
    possible_clinical_significance: str
    suggested_investigations: tuple[str, ...]
    specialist_consultation: str
    urgency_guidance: str
    emergency_warning_signs: tuple[str, ...]
    non_diagnostic_note: str


@dataclass(frozen=True)
class ClinicalKnowledgeSummary:
    """Structured clinical summary derived safely from an assessment dictionary."""

    category: str
    headline: str
    summary_message: str
    urgency_guidance: str
    specialist_summary: str
    emergency_warning: str
    emergency_warning_signs: tuple[str, ...]
    items: tuple[ClinicalInterpretationItem, ...]
    has_model_disagreement: bool
    is_inconclusive: bool
    is_low_reliability: bool
    waveform_findings_note: str | None
    evidence_distinction_note: str
    non_diagnostic_disclaimer: str


CLINICAL_KNOWLEDGE: dict[str, ClinicalKnowledgeEntry] = {
    "NORM": ClinicalKnowledgeEntry(
        class_code="NORM",
        title=NORMAL_GUIDANCE["title"],
        plain_language_explanation=(
            "The evaluated ECG models found patterns resembling tracings grouped as "
            "normal in the PTB-XL research dataset. This means no evaluated abnormal "
            "pattern crossed the models' saved thresholds."
        ),
        ecg_pattern_overview=(
            "In PTB-XL, the NORM superclass represents tracings without annotated "
            "abnormal diagnostic superclasses. It does not guarantee that every aspect "
            "of heart structure, rhythm, or blood flow is normal."
        ),
        possible_clinical_significance=(
            "A normal-range research output is consistent with the absence of the "
            "specific abnormal patterns the models were trained to flag, though it "
            "does not rule out disease—especially if symptoms are present or evolving."
        ),
        suggested_investigations=(
            "No additional testing is indicated by this research output alone",
            "Symptom-guided clinical evaluation or repeat ECG if new or persistent symptoms occur",
        ),
        specialist_consultation=(
            "Routine primary care or follow-up with the ordering clinician as appropriate; "
            "seek clinician review if symptoms or personal risk factors warrant it."
        ),
        urgency_by_category={
            "Low": "Routine — no urgent follow-up is flagged by this output alone unless symptoms are present.",
            "Moderate": "Clinician review — models did not fully agree; do not rely on a normal output as reassurance.",
            "High": "Prompt clinical assessment — conflicting abnormal model flags require clinician review.",
            "Inconclusive": "Non-reassuring — signal reliability or complete model outputs are insufficient for a reliable result.",
        },
        emergency_warning_signs=(
            "Chest pain, pressure, or tightness despite a normal-looking ECG output",
            "New severe shortness of breath, fainting, or sudden dizziness",
            "Symptoms that worsen or do not resolve",
        ),
        non_diagnostic_note=(
            "A normal model output is not medical clearance and does not rule out "
            "cardiac or non-cardiac illness. Clinical symptoms always take priority."
        ),
    ),
    "MI": ClinicalKnowledgeEntry(
        class_code="MI",
        title=CLASS_GUIDANCE["MI"]["title"],
        plain_language_explanation=(
            "The models flagged electrical wave patterns similar to those seen when "
            "part of the heart muscle may have reduced blood flow or previous injury. "
            "This flag cannot confirm whether an injury is happening now, happened in "
            "the past, or represents a look-alike pattern."
        ),
        ecg_pattern_overview=(
            "The PTB-XL MI superclass groups multiple myocardial infarction-related "
            "ECG annotations (such as Q-wave, ST, or T-wave pattern changes across lead "
            "groups). It does not distinguish acute from prior events or specify a vessel."
        ),
        possible_clinical_significance=(
            "Patterns in this group may be associated with prior or acute myocardial "
            "injury, but can also appear due to other conditions, lead placement, or "
            "artifact. Qualified clinician interpretation is essential."
        ),
        suggested_investigations=(
            "Comparison with prior 12-lead ECGs and a repeat resting ECG when indicated",
            "Targeted clinical history and physical examination focused on cardiac symptoms",
            "Laboratory cardiac biomarker evaluation (such as troponin) when clinically appropriate",
            "Cardiac imaging (such as echocardiography) if determined appropriate by a clinician",
        ),
        specialist_consultation=(
            "Urgent evaluation by a physician or cardiologist; use emergency medical "
            "services immediately if active symptoms are present."
        ),
        urgency_by_category={
            "High": "Prompt clinical assessment recommended — all evaluated models crossed threshold for this pattern.",
            "Moderate": "Timely clinician review recommended — partial or conflicting model evidence requires verification.",
            "Inconclusive": "Do not ignore or rely on this flag — obtain a reliable repeat ECG and arrange clinician review promptly if symptomatic.",
            "Low": "Routine care unless symptoms are present.",
        },
        emergency_warning_signs=(
            "Chest pain, pressure, squeezing, or discomfort spreading to arm, jaw, neck, or back",
            "Severe shortness of breath, cold sweats, nausea, or sudden fatigue",
            "Fainting, collapse, or lightheadedness",
        ),
        non_diagnostic_note=(
            "This MI superclass flag is a research pattern alert, not a confirmed "
            "heart attack diagnosis. Only a clinician using full clinical context and "
            "testing can confirm or exclude myocardial infarction."
        ),
    ),
    "STTC": ClinicalKnowledgeEntry(
        class_code="STTC",
        title=CLASS_GUIDANCE["STTC"]["title"],
        plain_language_explanation=(
            "The models flagged possible variations in the ST segment or T wave—the "
            "parts of the heartbeat showing how the heart muscle resets electrically "
            "after each beat. Many different benign and serious causes can produce "
            "these changes."
        ),
        ecg_pattern_overview=(
            "The PTB-XL STTC superclass combines heterogeneous ST-segment and T-wave "
            "annotations (including non-specific ST-T changes and strain/ischemia-like "
            "patterns). It does not identify a specific subtype or underlying cause."
        ),
        possible_clinical_significance=(
            "ST/T variations can relate to altered blood flow, strain on the heart "
            "muscle, electrolyte or metabolic shifts, heart-rate changes, or benign "
            "normal variants. Clinical context and comparison with prior tracings are "
            "needed to interpret them."
        ),
        suggested_investigations=(
            "Comparison with previous 12-lead ECG tracings and repeat ECG if clinically indicated",
            "Review of symptoms, medical history, and relevant laboratory tests (such as electrolytes) if ordered by a clinician",
            "Further ischemia or structural evaluation (for example stress testing or echocardiography) when clinically appropriate",
        ),
        specialist_consultation=(
            "Primary care physician or cardiologist for contextual ECG review; seek "
            "immediate emergency care if chest pain or acute symptoms are present."
        ),
        urgency_by_category={
            "High": "Prompt clinician assessment recommended — all evaluated models flagged ST/T pattern changes.",
            "Moderate": "Clinician review recommended — model evidence is partial or conflicting and requires visual ECG review.",
            "Inconclusive": "Non-conclusive — repeat a better-quality 12-lead ECG and arrange clinician review if concerns or symptoms exist.",
            "Low": "Routine care unless symptoms are present.",
        },
        emergency_warning_signs=(
            "New or worsening chest discomfort, pressure, or tightness",
            "Shortness of breath, sweating, or unexplained nausea",
            "Fainting, severe dizziness, or rapid worsening of symptoms",
        ),
        non_diagnostic_note=(
            "ST/T pattern flags are non-specific research outputs and do not identify "
            "a single disease or confirm ischemia. Waveform findings and model flags "
            "require direct clinician review."
        ),
    ),
    "HYP": ClinicalKnowledgeEntry(
        class_code="HYP",
        title=CLASS_GUIDANCE["HYP"]["title"],
        plain_language_explanation=(
            "The models flagged electrical patterns sometimes seen when heart chambers "
            "are thicker or under extra pressure/workload. An ECG can suggest this "
            "pattern, but it cannot measure actual heart wall thickness."
        ),
        ecg_pattern_overview=(
            "The PTB-XL HYP superclass groups voltage and repolarization annotations "
            "linked to ventricular hypertrophy or atrial overload. It does not confirm "
            "chamber enlargement or identify why it may be present."
        ),
        possible_clinical_significance=(
            "Such patterns may reflect longstanding elevated blood pressure, valve "
            "conditions, athletic adaptation, body habitus, or normal voltage variation "
            "in some individuals. An imaging test is required to evaluate heart structure."
        ),
        suggested_investigations=(
            "Blood pressure assessment and review of cardiovascular history",
            "Comparison with prior 12-lead ECGs to look for change over time",
            "Cardiac imaging such as echocardiography to assess chamber size and wall thickness when clinically appropriate",
        ),
        specialist_consultation=(
            "Primary care physician or cardiologist for follow-up evaluation and "
            "blood pressure/structural assessment as clinically appropriate."
        ),
        urgency_by_category={
            "High": "Prompt outpatient or clinical assessment recommended — all evaluated models flagged this pattern.",
            "Moderate": "Scheduled clinician review recommended — partial or conflicting model output requires confirmation.",
            "Inconclusive": "Non-conclusive — obtain a better-quality ECG and review with a clinician rather than relying on this output.",
            "Low": "Routine care unless symptoms are present.",
        },
        emergency_warning_signs=(
            "Chest pain or pressure, especially with exertion or at rest",
            "Severe shortness of breath or sudden inability to lie flat comfortably",
            "Fainting, near-fainting, or sudden palpitations",
        ),
        non_diagnostic_note=(
            "An ECG hypertrophy superclass flag does not prove anatomical enlargement "
            "or establish its cause. Structural confirmation requires appropriate "
            "clinical evaluation and imaging."
        ),
    ),
    "CD": ClinicalKnowledgeEntry(
        class_code="CD",
        title=CLASS_GUIDANCE["CD"]["title"],
        plain_language_explanation=(
            "The models flagged possible slowing, delay, or variation in how electrical "
            "signals travel through the heart's wiring system. Some conduction patterns "
            "are harmless, while others need closer medical monitoring."
        ),
        ecg_pattern_overview=(
            "The PTB-XL CD superclass groups multiple conduction-disturbance annotations "
            "(such as bundle branch or fascicular blocks and AV conduction delays). "
            "This model output cannot identify the exact block type or severity."
        ),
        possible_clinical_significance=(
            "Conduction variations can be benign or longstanding, or they can reflect "
            "underlying structural, age-related, ischemic, or electrical changes. "
            "Comparing with older ECGs helps clinicians determine whether a finding is new."
        ),
        suggested_investigations=(
            "Comparison with prior 12-lead ECGs to assess whether the pattern is new or longstanding",
            "Targeted clinician review of interval durations (PR, QRS) and rhythm morphology",
            "Ambulatory rhythm monitoring (such as a Holter or event monitor) if symptoms or intermittent block are suspected",
            "Structural cardiac imaging (such as echocardiography) when clinically indicated",
        ),
        specialist_consultation=(
            "Cardiologist or cardiac electrophysiologist (or ordering physician for initial "
            "triage), especially if the pattern is new or accompanied by symptoms."
        ),
        urgency_by_category={
            "High": "Prompt clinical assessment recommended — all evaluated models flagged a conduction pattern.",
            "Moderate": "Clinician review recommended — partial or conflicting model output requires direct tracing inspection.",
            "Inconclusive": "Non-conclusive — signal quality or missing outputs limit interpretation; repeat ECG and seek review if symptomatic.",
            "Low": "Routine care unless symptoms are present.",
        },
        emergency_warning_signs=(
            "Fainting, near-fainting, or sudden unexplained collapses",
            "Severe dizziness, confusion, or extreme weakness with a slow or irregular pulse",
            "Chest pain or severe shortness of breath",
        ),
        non_diagnostic_note=(
            "A conduction-disturbance superclass flag cannot identify a specific block, "
            "rhythm disorder, or clinical severity. Only direct tracing review by a "
            "qualified clinician can determine significance."
        ),
    ),
}


def get_clinical_knowledge(class_code: str) -> ClinicalKnowledgeEntry | None:
    """Return structured clinical knowledge for a supported PTB-XL superclass."""
    normalized = str(class_code or "").strip().upper()
    return CLINICAL_KNOWLEDGE.get(normalized)


def _dedupe_preserve_order(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if text and text not in seen:
            seen.add(text)
            ordered.append(text)
    return tuple(ordered)


def _evidence_status_for_pattern(
    pattern: Mapping[str, Any],
    category: str,
    conflicting_class_codes: set[str],
    is_low_reliability: bool,
) -> str:
    class_code = str(pattern.get("class_code", "")).upper()
    if category == "Inconclusive" and is_low_reliability:
        return "low_reliability_flagged"
    if category == "Inconclusive":
        return "partial_support"
    if pattern.get("unanimous_positive") and class_code not in conflicting_class_codes:
        return "unanimous_positive"
    if class_code in conflicting_class_codes:
        return "disagreement"
    return "partial_support"


def _evidence_summary_text(
    evidence_status: str,
    supporting_models: tuple[str, ...],
    valid_model_count: int,
    negative_models: tuple[str, ...] = (),
) -> str:
    count = len(supporting_models)
    pos_text = ", ".join(supporting_models) if supporting_models else "None"
    if evidence_status == "unanimous_norm":
        return (
            f"All {count}/{valid_model_count} valid models met threshold for NORM "
            "with no abnormal superclass flags."
        )
    if evidence_status == "unanimous_positive":
        return f"All {count}/{valid_model_count} valid models met threshold: {pos_text}."
    if evidence_status == "disagreement":
        neg_text = ", ".join(negative_models) if negative_models else "None"
        return (
            f"Model disagreement — threshold met by {count}/{valid_model_count} "
            f"valid models ({pos_text}); below threshold: {neg_text}."
        )
    if evidence_status == "low_reliability_flagged":
        return (
            f"Preliminary flag under low signal reliability — threshold met by "
            f"{count}/{valid_model_count} valid models ({pos_text}). Not conclusive."
        )
    return (
        f"Incomplete/partial model evidence — threshold met by "
        f"{count}/{valid_model_count} valid models ({pos_text})."
    )


def _item_from_entry(
    entry: ClinicalKnowledgeEntry,
    *,
    category: str,
    evidence_status: str,
    supporting_models: tuple[str, ...],
    supporting_model_count: int,
    valid_model_count: int,
    negative_models: tuple[str, ...] = (),
) -> ClinicalInterpretationItem:
    urgency = entry.urgency_by_category.get(
        category,
        "Arrange clinician review as appropriate; do not treat this output as a confirmed diagnosis.",
    )
    return ClinicalInterpretationItem(
        class_code=entry.class_code,
        title=entry.title,
        evidence_source="model_prediction",
        evidence_status=evidence_status,
        evidence_summary=_evidence_summary_text(
            evidence_status,
            supporting_models,
            valid_model_count,
            negative_models=negative_models,
        ),
        supporting_models=supporting_models,
        supporting_model_count=supporting_model_count,
        valid_model_count=valid_model_count,
        plain_language_explanation=entry.plain_language_explanation,
        ecg_pattern_overview=entry.ecg_pattern_overview,
        possible_clinical_significance=entry.possible_clinical_significance,
        suggested_investigations=entry.suggested_investigations,
        specialist_consultation=entry.specialist_consultation,
        urgency_guidance=urgency,
        emergency_warning_signs=entry.emergency_warning_signs,
        non_diagnostic_note=entry.non_diagnostic_note,
    )


def build_clinical_knowledge_summary(
    assessment: Mapping[str, Any] | None,
    *,
    waveform_findings_available: bool = False,
    waveform_valid_lead_count: int = 0,
    printed_report_available: bool = False,
) -> ClinicalKnowledgeSummary:
    """Build evidence-gated, non-diagnostic clinical guidance from a risk assessment.

    Only generates class-level interpretation items for classes supported by actual
    model output evidence in ``assessment``. Never invents findings or provides
    false reassurance when results are inconclusive, conflicting, or low-reliability.
    """
    safe_assessment = assessment if isinstance(assessment, Mapping) else {}
    category = str(safe_assessment.get("category") or "Inconclusive")
    reliability = safe_assessment.get("reliability")
    reliability_map = reliability if isinstance(reliability, Mapping) else {}
    reasons_insufficient = reliability_map.get("reasons_insufficient") or ()
    is_low_reliability = bool(reasons_insufficient)
    complete_outputs = bool(safe_assessment.get("model_outputs_complete", False))
    conflicts_raw = safe_assessment.get("conflicting_classes") or ()
    conflicts = [c for c in conflicts_raw if isinstance(c, Mapping)]
    conflict_by_class: dict[str, Mapping[str, Any]] = {
        str(c.get("class_code", "")).upper(): c for c in conflicts
    }
    has_disagreement = bool(conflicts)
    is_inconclusive = category == "Inconclusive" or not complete_outputs

    patterns_raw = safe_assessment.get("detected_patterns") or ()
    patterns = [
        p for p in patterns_raw
        if isinstance(p, Mapping) and str(p.get("class_code", "")).upper() in ABNORMAL_CLASSES
    ]

    items: list[ClinicalInterpretationItem] = []
    for pattern in patterns:
        class_code = str(pattern["class_code"]).upper()
        entry = CLINICAL_KNOWLEDGE.get(class_code)
        if entry is None:
            continue
        raw_support = pattern.get("supporting_models") or ()
        supporting_models = tuple(
            _friendly_model_name(str(name)) for name in raw_support
        )
        supporting_count = int(pattern.get("supporting_model_count", len(supporting_models)))
        valid_count = int(pattern.get("valid_model_count", len(supporting_models)))
        conflict = conflict_by_class.get(class_code)
        negative_models = tuple(
            _friendly_model_name(str(name))
            for name in (conflict.get("negative_models") or ())
        ) if conflict is not None else ()
        evidence_status = _evidence_status_for_pattern(
            pattern,
            category,
            set(conflict_by_class),
            is_low_reliability,
        )
        items.append(
            _item_from_entry(
                entry,
                category=category,
                evidence_status=evidence_status,
                supporting_models=supporting_models,
                supporting_model_count=supporting_count,
                valid_model_count=valid_count,
                negative_models=negative_models,
            )
        )

    normal_models_raw = safe_assessment.get("normal_class_positive_models") or ()
    normal_models = tuple(_friendly_model_name(str(name)) for name in normal_models_raw)
    if (
        not items
        and category == "Low"
        and complete_outputs
        and not is_low_reliability
        and not has_disagreement
        and normal_models
    ):
        norm_entry = CLINICAL_KNOWLEDGE["NORM"]
        items.append(
            _item_from_entry(
                norm_entry,
                category="Low",
                evidence_status="unanimous_norm",
                supporting_models=normal_models,
                supporting_model_count=len(normal_models),
                valid_model_count=len(normal_models),
            )
        )

    waveform_note: str | None = None
    if waveform_findings_available or waveform_valid_lead_count > 0:
        waveform_note = (
            f"Image-derived waveform estimates are available for {int(waveform_valid_lead_count)}/12 "
            "lead(s). These are calibration-dependent signal estimates, separate from "
            "12-lead model predictions and confirmed clinical diagnoses."
        )

    evidence_distinction = EVIDENCE_DISTINCTION_BASE
    if printed_report_available:
        evidence_distinction += (
            " Printed ECG report text is shown separately as unverified OCR extraction "
            "pending clinician review."
        )

    if category == "High" and items:
        headline = "What these flagged patterns mean"
        summary_message = (
            "All evaluated models crossed their saved thresholds for the abnormal "
            "superclass pattern(s) below with adequate signal reliability. These remain "
            "non-validated research flags, not confirmed clinical diagnoses."
        )
        urgency_guidance = (
            "Prompt clinical assessment is recommended. Do not delay emergency care "
            "if symptoms are present."
        )
        specialist_summary = _dedupe_specialist_summary(items)
    elif category == "Moderate" and items:
        headline = "Possible patterns with uncertain evidence"
        summary_message = (
            "One or more abnormal superclass patterns were flagged by part of the "
            "model suite"
            + (" with model disagreement." if has_disagreement else ".")
            + " Treat these findings as uncertain research signals requiring clinician review."
        )
        urgency_guidance = (
            "Timely clinician review of the ECG and clinical context is recommended."
        )
        specialist_summary = _dedupe_specialist_summary(items)
    elif category == "Moderate" and has_disagreement:
        conflict_names = ", ".join(
            str(c.get("class_code", "")).upper() for c in conflicts if c.get("class_code")
        )
        headline = "Uncertain result due to model disagreement"
        summary_message = (
            "No abnormal superclass crossed threshold, but the evaluated models "
            f"disagreed on: {conflict_names}. Because the models did not agree, "
            "no disease-specific conclusion can be drawn and this output is not reassurance."
        )
        urgency_guidance = (
            "Arrange clinician review of the original 12-lead ECG and symptoms."
        )
        specialist_summary = (
            "Primary care physician or cardiologist for direct review of the ECG tracing."
        )
    elif category == "Low" and items:
        headline = "No abnormal pattern flagged by evaluated models"
        summary_message = (
            "All evaluated models agreed with no abnormal superclass threshold met. "
            "This is a research output, not medical clearance, and does not rule out disease."
        )
        urgency_guidance = items[0].urgency_guidance
        specialist_summary = items[0].specialist_consultation
    elif category == "Low":
        headline = "No abnormal pattern flagged by evaluated models"
        summary_message = (
            "No evaluated abnormal superclass crossed threshold and complete model "
            "outputs agreed. This does not rule out disease or replace clinician evaluation."
        )
        urgency_guidance = (
            "Routine care remains appropriate unless symptoms or clinical concerns are present."
        )
        specialist_summary = (
            "Routine follow-up with the ordering clinician or primary care physician as needed."
        )
    elif is_inconclusive and items:
        reason_part = (
            "signal reliability was insufficient"
            if is_low_reliability
            else "complete valid model outputs were unavailable"
        )
        headline = "Preliminary flags under inconclusive evidence"
        summary_message = (
            f"One or more models flagged pattern(s) below, but {reason_part}. "
            "These flags cannot be treated as conclusive or diagnostic; review with "
            "a clinician and address the data/quality issue first."
        )
        urgency_guidance = (
            "Obtain or repeat a better-quality 12-lead ECG and arrange clinician review "
            "without relying on this result as reassurance."
            if is_low_reliability
            else "Resolve the missing or invalid model output issue and arrange clinician review."
        )
        specialist_summary = _dedupe_specialist_summary(items)
    else:
        reason_part = (
            "signal reliability or lead coverage is insufficient"
            if is_low_reliability
            else "validated model predictions are unavailable or incomplete"
        )
        headline = "Interpretation unavailable — inconclusive evidence"
        summary_message = (
            f"No class-level disease interpretation is generated because {reason_part}. "
            "Do not treat the absence of a finding as a normal result or reassurance."
        )
        urgency_guidance = (
            "Obtain or repeat a better-quality 12-lead ECG and seek clinician review "
            "if symptoms or concerns are present."
            if is_low_reliability
            else "Complete validated ECG acquisition/analysis or seek direct clinician review "
            "of the original ECG tracing."
        )
        specialist_summary = (
            "Primary care physician or cardiologist for direct review of the original ECG "
            "tracing and clinical context."
        )

    combined_warning_signs = _dedupe_preserve_order(
        [
            sign
            for item in items
            for sign in item.emergency_warning_signs
        ]
        or GENERAL_EMERGENCY_WARNING_SIGNS
    )

    return ClinicalKnowledgeSummary(
        category=category,
        headline=headline,
        summary_message=summary_message,
        urgency_guidance=urgency_guidance,
        specialist_summary=specialist_summary,
        emergency_warning=EMERGENCY_WARNING,
        emergency_warning_signs=combined_warning_signs,
        items=tuple(items),
        has_model_disagreement=has_disagreement,
        is_inconclusive=is_inconclusive,
        is_low_reliability=is_low_reliability,
        waveform_findings_note=waveform_note,
        evidence_distinction_note=evidence_distinction,
        non_diagnostic_disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
    )


def _dedupe_specialist_summary(items: Sequence[ClinicalInterpretationItem]) -> str:
    return " ".join(_dedupe_preserve_order([item.specialist_consultation for item in items]))


__all__ = [
    "CLINICAL_KNOWLEDGE",
    "ClinicalInterpretationItem",
    "ClinicalKnowledgeEntry",
    "ClinicalKnowledgeSummary",
    "EVIDENCE_DISTINCTION_BASE",
    "FRIENDLY_MODEL_NAMES",
    "GENERAL_EMERGENCY_WARNING_SIGNS",
    "NON_DIAGNOSTIC_DISCLAIMER",
    "build_clinical_knowledge_summary",
    "get_clinical_knowledge",
]
