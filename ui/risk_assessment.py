"""Conservative, non-validated research flags over saved model outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


EXPECTED_MODELS = (
    "xgboost",
    "reliability_guided_xgboost",
    "reliability_guided_xgboost_full",
    "cnn",
)
MODEL_CLASSES = ("NORM", "MI", "STTC", "HYP", "CD")
ABNORMAL_CLASSES = ("MI", "STTC", "HYP", "CD")
RELIABILITY_CAUTION_BOUNDARY = 0.50
EMERGENCY_WARNING = (
    "Severe symptoms such as chest pain, severe breathlessness, or fainting "
    "require immediate emergency medical attention. Do not wait for or rely "
    "on an ECG model output."
)

CLASS_GUIDANCE: dict[str, dict[str, str]] = {
    "MI": {
        "title": "Myocardial infarction (MI) superclass pattern",
        "may_indicate": (
            "The broad PTB-XL MI superclass groups ECG annotations associated "
            "with myocardial infarction patterns. This output cannot establish "
            "whether an infarction is current or previous, or confirm one."
        ),
        "next_step": (
            "Discuss this ECG with a healthcare professional. New or severe "
            "symptoms require emergency care regardless of this model output."
        ),
        "clinician_assessments": (
            "A healthcare professional may review symptoms and history, compare "
            "prior or repeat ECGs, and consider cardiac biomarkers or imaging "
            "when clinically appropriate."
        ),
    },
    "STTC": {
        "title": "ST/T change (STTC) superclass pattern",
        "may_indicate": (
            "The PTB-XL STTC superclass combines multiple ST-segment and "
            "T-wave annotations. It does not identify a specific change or its cause."
        ),
        "next_step": (
            "Arrange clinician review of the ECG in the context of symptoms, "
            "medical history, and any previous tracings."
        ),
        "clinician_assessments": (
            "A healthcare professional may compare prior or repeat ECGs and "
            "consider further tests based on the complete clinical picture."
        ),
    },
    "HYP": {
        "title": "Hypertrophy (HYP) superclass pattern",
        "may_indicate": (
            "The PTB-XL HYP superclass groups ECG annotations such as ventricular "
            "hypertrophy and atrial overload. An ECG model output does not confirm "
            "anatomical enlargement or identify its cause."
        ),
        "next_step": (
            "Review the finding with a healthcare professional; do not treat this "
            "model flag as a diagnosis."
        ),
        "clinician_assessments": (
            "A healthcare professional may review blood pressure and history, "
            "compare prior ECGs, and consider cardiac imaging such as "
            "echocardiography when appropriate."
        ),
    },
    "CD": {
        "title": "Conduction disturbance (CD) superclass pattern",
        "may_indicate": (
            "The PTB-XL CD superclass groups several electrical conduction "
            "annotations. This model output cannot identify a specific block, "
            "rhythm, or clinical significance."
        ),
        "next_step": (
            "Arrange clinician review, especially if this is a new finding or "
            "symptoms are present."
        ),
        "clinician_assessments": (
            "A healthcare professional may compare prior or repeat ECGs and "
            "consider rhythm monitoring or other investigations based on the "
            "specific tracing and clinical context."
        ),
    },
}

NORMAL_GUIDANCE = {
    "title": "Normal ECG (NORM) superclass output",
    "may_indicate": (
        "The model output resembles patterns annotated under the PTB-XL NORM "
        "superclass. This is not medical clearance and does not rule out a "
        "condition or override symptoms."
    ),
    "next_step": (
        "Routine care remains appropriate. Discuss ongoing concerns or symptoms "
        "with a healthcare professional, regardless of this output."
    ),
    "clinician_assessments": (
        "This output alone does not establish a need for further testing; any "
        "assessment depends on symptoms, history, and the clinician's review."
    ),
}

RESEARCH_CATEGORY_DEFINITIONS = {
    "Low": (
        "No evaluated abnormal superclass was threshold-positive; complete "
        "model outputs agree. Routine care remains appropriate."
    ),
    "Moderate": (
        "A possible abnormal pattern or uncertain/conflicting model output "
        "was observed; clinician review is recommended."
    ),
    "High": (
        "All four models agree on at least one potentially concerning abnormal "
        "superclass; prompt clinical assessment is recommended."
    ),
    "Inconclusive": (
        "Signal reliability is insufficient or required model outputs are "
        "missing/invalid; do not treat this result as reassurance."
    ),
}

ASSESSMENT_RULES = (
    "These are non-validated research workflow flags, not clinical triage, "
    "diagnoses, or patient-risk estimates. The existing 0.50 reliability "
    "boundary is an engineering caution value, not a clinically validated "
    "signal-quality cutoff. High requires all four model outputs, adequate "
    "signal reliability, unanimous threshold-positive output for at least one "
    "abnormal superclass, and no class-level disagreement. Moderate covers "
    "possible abnormal patterns or model disagreement. Low requires complete "
    "outputs, adequate signal reliability, and no disagreements or abnormal "
    "superclass outputs. Missing outputs or insufficient signal reliability "
    "produce an inconclusive result."
)


def _row_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and value
        and isinstance(value[0], Mapping)
    ):
        return value[0]
    return None


def _bounded_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _parse_model_output(output: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(output, Mapping):
        return None, "Output is missing or is not a mapping."

    class_names = output.get("class_names")
    if not isinstance(class_names, Sequence) or isinstance(class_names, (str, bytes)):
        return None, "Class names are unavailable."
    if tuple(class_names) != MODEL_CLASSES:
        return None, "Class names or order do not match the supported model contract."

    predictions = _row_mapping(output.get("predictions"))
    if predictions is None:
        return None, "Threshold decisions are unavailable."

    probabilities_value = output.get("probabilities")
    probabilities = _row_mapping(probabilities_value)
    if probabilities is None:
        return None, "Scores are unavailable or malformed."

    thresholds_value = output.get("thresholds")
    thresholds = thresholds_value if isinstance(thresholds_value, Mapping) else {}
    if thresholds_value is not None and not isinstance(thresholds_value, Mapping):
        return None, "Saved thresholds are malformed."

    classes: dict[str, dict[str, Any]] = {}
    for class_name in MODEL_CLASSES:
        predicted_value = predictions.get(class_name)
        if not isinstance(predicted_value, bool):
            return None, f"Threshold decision for {class_name} is unavailable."

        score: float | None = None
        if class_name not in probabilities:
            return None, f"Score for {class_name} is unavailable."
        score = _bounded_number(probabilities[class_name])
        if score is None:
            return None, f"Score for {class_name} is invalid."

        threshold: float | None = None
        if class_name in thresholds:
            threshold = _bounded_number(thresholds[class_name])
            if threshold is None:
                return None, f"Saved threshold for {class_name} is invalid."

        if (
            score is not None
            and threshold is not None
            and predicted_value != (score >= threshold)
        ):
            return None, f"Score and threshold decision disagree for {class_name}."

        classes[class_name] = {
            "predicted": predicted_value,
            "score": score,
            "threshold": threshold,
        }

    calibrated = output.get("probabilities_calibrated")
    return {
        "classes": classes,
        "probabilities_calibrated": (
            calibrated if isinstance(calibrated, bool) else None
        ),
    }, None


def build_risk_assessment(
    predictions: Mapping[str, Any] | None,
    record_reliability: Any,
    lead_reliability: Mapping[str, Any] | None,
    expected_leads: Sequence[str] | None,
) -> dict[str, Any]:
    """Build research workflow flags from actual saved-model output fields."""
    outputs = predictions if isinstance(predictions, Mapping) else {}
    parsed_models: dict[str, dict[str, Any]] = {}
    missing_models: list[str] = []
    invalid_models: dict[str, str] = {}
    model_status: list[dict[str, Any]] = []

    for model_name in EXPECTED_MODELS:
        if model_name not in outputs:
            missing_models.append(model_name)
            model_status.append(
                {"model": model_name, "available": False, "reason": "No output returned."}
            )
            continue
        parsed, error = _parse_model_output(outputs[model_name])
        if error is not None or parsed is None:
            invalid_models[model_name] = error or "Output could not be parsed."
            model_status.append(
                {"model": model_name, "available": False, "reason": invalid_models[model_name]}
            )
            continue
        parsed_models[model_name] = parsed
        model_status.append(
            {
                "model": model_name,
                "available": True,
                "reason": None,
                "probabilities_calibrated": parsed["probabilities_calibrated"],
            }
        )

    record_score = _bounded_number(record_reliability)
    lead_names = tuple(expected_leads) if expected_leads is not None else ()
    lead_values = lead_reliability if isinstance(lead_reliability, Mapping) else {}
    lead_rows: list[dict[str, Any]] = []
    missing_leads: list[str] = []
    low_quality_leads: list[str] = []
    for lead_name in lead_names:
        score = _bounded_number(lead_values.get(lead_name))
        if score is None:
            missing_leads.append(lead_name)
        elif score < RELIABILITY_CAUTION_BOUNDARY:
            low_quality_leads.append(lead_name)
        lead_rows.append(
            {
                "lead": lead_name,
                "score": score,
                "below_engineering_caution_boundary": (
                    score is not None and score < RELIABILITY_CAUTION_BOUNDARY
                ),
            }
        )

    lead_coverage_valid = (
        len(lead_names) == 12
        and len(set(lead_names)) == 12
        and not missing_leads
    )
    reliability_reasons: list[str] = []
    if record_score is None:
        reliability_reasons.append("Overall signal reliability is unavailable or invalid.")
    elif record_score < RELIABILITY_CAUTION_BOUNDARY:
        reliability_reasons.append(
            "Overall signal reliability is below the existing 0.50 engineering caution boundary."
        )
    if not lead_coverage_valid:
        reliability_reasons.append(
            "Complete reliability scores for the validated 12 leads are unavailable."
        )
    if low_quality_leads:
        reliability_reasons.append(
            "One or more lead reliability scores are below the existing 0.50 engineering caution boundary."
        )
    reliability_insufficient = bool(reliability_reasons)

    valid_model_count = len(parsed_models)
    complete_model_outputs = (
        valid_model_count == len(EXPECTED_MODELS)
        and not missing_models
        and not invalid_models
    )
    model_evidence: list[dict[str, Any]] = []
    class_votes: dict[str, list[bool]] = {name: [] for name in MODEL_CLASSES}
    for model_name in EXPECTED_MODELS:
        parsed = parsed_models.get(model_name)
        for class_name in MODEL_CLASSES:
            result = parsed["classes"][class_name] if parsed else None
            predicted = result["predicted"] if result else None
            if isinstance(predicted, bool):
                class_votes[class_name].append(predicted)
            model_evidence.append(
                {
                    "model": model_name,
                    "class_code": class_name,
                    "score": result["score"] if result else None,
                    "saved_threshold": result["threshold"] if result else None,
                    "predicted": predicted,
                    "status": (
                        "Threshold met"
                        if predicted is True
                        else "Below threshold"
                        if predicted is False
                        else "Unavailable"
                    ),
                }
            )

    conflicting_classes = [
        {
            "class_code": class_name,
            "positive_models": [
                model_name
                for model_name in EXPECTED_MODELS
                if model_name in parsed_models
                and parsed_models[model_name]["classes"][class_name]["predicted"]
            ],
            "negative_models": [
                model_name
                for model_name in EXPECTED_MODELS
                if model_name in parsed_models
                and not parsed_models[model_name]["classes"][class_name]["predicted"]
            ],
        }
        for class_name, votes in class_votes.items()
        if len(set(votes)) > 1
    ]

    patterns: list[dict[str, Any]] = []
    for class_name in ABNORMAL_CLASSES:
        evidence = [
            row for row in model_evidence if row["class_code"] == class_name
        ]
        supporting = [row for row in evidence if row["predicted"] is True]
        if not supporting:
            continue
        patterns.append(
            {
                "class_code": class_name,
                **CLASS_GUIDANCE[class_name],
                "supporting_models": [row["model"] for row in supporting],
                "supporting_model_count": len(supporting),
                "valid_model_count": valid_model_count,
                "unanimous_positive": (
                    complete_model_outputs
                    and len(supporting) == len(EXPECTED_MODELS)
                ),
                "evidence": evidence,
            }
        )

    normal_models = [
        model_name
        for model_name, parsed in parsed_models.items()
        if parsed["classes"]["NORM"]["predicted"]
    ]
    normal_guidance = (
        {
            **NORMAL_GUIDANCE,
            "supporting_models": normal_models,
            "evidence": [
                row for row in model_evidence if row["class_code"] == "NORM"
            ],
        }
        if normal_models
        else None
    )

    unanimous_abnormal = any(
        pattern["unanimous_positive"] for pattern in patterns
    )
    if reliability_insufficient or not complete_model_outputs:
        category = "Inconclusive"
    elif unanimous_abnormal and not conflicting_classes:
        category = "High"
    elif patterns or conflicting_classes:
        category = "Moderate"
    else:
        category = "Low"

    if reliability_insufficient:
        reason = " ".join(reliability_reasons)
        if not complete_model_outputs:
            unavailable = missing_models + list(invalid_models)
            reason += (
                " Model outputs are also incomplete: "
                + ", ".join(unavailable)
                + "."
            )
    elif not complete_model_outputs:
        details = [
            f"{name}: {invalid_models[name]}" for name in EXPECTED_MODELS
            if name in invalid_models
        ]
        if missing_models:
            details.append("Missing model outputs: " + ", ".join(missing_models) + ".")
        reason = (
            "The assessment is inconclusive because all four model outputs are "
            "required for this research workflow. " + " ".join(details)
        ).strip()
    elif category == "High":
        agreed_patterns = ", ".join(
            pattern["class_code"]
            for pattern in patterns
            if pattern["unanimous_positive"]
        )
        reason = (
            "All four models crossed their own saved thresholds for "
            f"{agreed_patterns}, with no class-level disagreement and sufficient "
            "engineering signal reliability. This remains a non-validated research flag."
        )
    elif category == "Moderate" and patterns:
        names = ", ".join(pattern["class_code"] for pattern in patterns)
        reason = (
            f"One or more models flagged possible PTB-XL superclass pattern(s): {names}. "
            "This is uncertain model evidence, not a confirmed condition."
        )
        if conflicting_classes:
            reason += " Model outputs also disagree for one or more classes."
    elif category == "Moderate":
        classes = ", ".join(
            conflict["class_code"] for conflict in conflicting_classes
        )
        reason = (
            "No abnormal superclass was threshold-positive, but model outputs "
            f"disagree for: {classes}. Treat this result as uncertain."
        )
    else:
        reason = (
            "No evaluated abnormal PTB-XL superclass was threshold-positive, "
            "and all four models agreed. This does not rule out disease."
        )

    follow_up = {
        "Low": (
            "No evaluated abnormal pattern was detected by these models; routine "
            "care remains appropriate. This result is not medical clearance and "
            "does not rule out disease."
        ),
        "Moderate": (
            "A possible abnormality or model disagreement was observed. Arrange "
            "clinician review of the ECG."
        ),
        "High": (
            "The same potentially concerning superclass was flagged by all four "
            "models. Prompt clinical assessment is recommended; this is not a "
            "diagnosis or an emergency determination."
        ),
        "Inconclusive": (
            "Do not interpret this result as reassurance. Address the signal-quality "
            "or missing-output issue and seek clinical review as appropriate."
        ),
    }[category]
    if category == "Inconclusive" and reliability_insufficient:
        follow_up = (
            "Obtain or repeat a better-quality 12-lead ECG and arrange clinical "
            "review. Do not interpret this result as reassurance."
        )
    elif category == "Inconclusive":
        follow_up = (
            "The required model outputs are incomplete or invalid. Resolve the "
            "output issue before interpreting this research result; seek clinical "
            "review as appropriate."
        )

    return {
        "research_only": True,
        "non_validated": True,
        "emergency_warning": EMERGENCY_WARNING,
        "category": category,
        "category_definitions": RESEARCH_CATEGORY_DEFINITIONS,
        "decision_reason": reason,
        "follow_up_guidance": follow_up,
        "medical_review_recommended": category != "Low",
        "repeat_ecg_recommended": reliability_insufficient,
        "rules_note": ASSESSMENT_RULES,
        "reliability": {
            "record_score": record_score,
            "engineering_caution_boundary": RELIABILITY_CAUTION_BOUNDARY,
            "sufficient_for_research_flag": not reliability_insufficient,
            "reasons_insufficient": reliability_reasons,
            "lead_scores": lead_rows,
            "missing_leads": missing_leads,
            "low_quality_leads": low_quality_leads,
        },
        "model_outputs_complete": complete_model_outputs,
        "model_status": model_status,
        "missing_models": missing_models,
        "invalid_models": invalid_models,
        "conflicting_classes": conflicting_classes,
        "detected_patterns": patterns,
        "normal_class_positive_models": normal_models,
        "normal_class_guidance": normal_guidance,
        "model_evidence": model_evidence,
        "mapping_limitation": (
            "Guidance is mapped only to the five supported PTB-XL diagnostic "
            "superclasses (NORM, MI, STTC, HYP, CD). The models do not provide "
            "specific SCP-code subtypes or confirm a medical condition."
        ),
    }
