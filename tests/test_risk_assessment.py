"""Tests for research-only interpretation of the saved model output contract."""

from __future__ import annotations

import json
import unittest

from deployment.inference_pipeline import MODEL_LEADS
from ui.risk_assessment import (
    EXPECTED_MODELS,
    MODEL_CLASSES,
    build_risk_assessment,
)


def _outputs(positive_by_model: dict[str, set[str]] | None = None) -> dict:
    positives = positive_by_model or {}
    outputs = {}
    for model_name in EXPECTED_MODELS:
        positive_classes = positives.get(model_name, set())
        thresholds = {class_name: 0.5 for class_name in MODEL_CLASSES}
        probabilities = {
            class_name: 0.8 if class_name in positive_classes else 0.2
            for class_name in MODEL_CLASSES
        }
        outputs[model_name] = {
            "model": model_name,
            "class_names": list(MODEL_CLASSES),
            "probabilities": [probabilities],
            "predictions": [
                {
                    class_name: probabilities[class_name] >= thresholds[class_name]
                    for class_name in MODEL_CLASSES
                }
            ],
            "thresholds": thresholds,
            "probabilities_calibrated": False,
        }
    return outputs


def _lead_scores(low_leads: set[str] | None = None) -> dict[str, float]:
    low = low_leads or set()
    return {
        lead: 0.2 if lead in low else 0.9
        for lead in MODEL_LEADS
    }


class RiskAssessmentTests(unittest.TestCase):
    def test_consumes_all_four_models_and_retains_scores_and_thresholds(self) -> None:
        assessment = build_risk_assessment(
            _outputs({"xgboost": {"MI"}}),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        self.assertTrue(assessment["model_outputs_complete"])
        self.assertEqual(
            {row["model"] for row in assessment["model_status"]},
            set(EXPECTED_MODELS),
        )
        self.assertEqual(len(assessment["model_evidence"]), 20)
        mi_xgboost = next(
            row
            for row in assessment["model_evidence"]
            if row["model"] == "xgboost" and row["class_code"] == "MI"
        )
        self.assertEqual(mi_xgboost["score"], 0.8)
        self.assertEqual(mi_xgboost["saved_threshold"], 0.5)
        self.assertTrue(mi_xgboost["predicted"])

    def test_unanimous_abnormal_superclass_is_high_research_flag(self) -> None:
        assessment = build_risk_assessment(
            _outputs({model: {"MI"} for model in EXPECTED_MODELS}),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        self.assertEqual(assessment["category"], "High")
        self.assertEqual(
            [pattern["class_code"] for pattern in assessment["detected_patterns"]],
            ["MI"],
        )
        self.assertTrue(assessment["medical_review_recommended"])

    def test_multiple_possible_patterns_are_reported_without_patient_risk_scores(self) -> None:
        assessment = build_risk_assessment(
            _outputs(
                {
                    "xgboost": {"MI"},
                    "cnn": {"STTC"},
                }
            ),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        self.assertEqual(assessment["category"], "Moderate")
        self.assertEqual(
            [pattern["class_code"] for pattern in assessment["detected_patterns"]],
            ["MI", "STTC"],
        )
        self.assertNotIn("patient_risk_percentage", assessment)
        self.assertTrue(all(pattern["supporting_models"] for pattern in assessment["detected_patterns"]))

    def test_no_abnormal_outputs_and_agreement_is_low_research_flag(self) -> None:
        assessment = build_risk_assessment(
            _outputs({model: {"NORM"} for model in EXPECTED_MODELS}),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        self.assertEqual(assessment["category"], "Low")
        self.assertEqual(assessment["detected_patterns"], [])
        self.assertFalse(assessment["medical_review_recommended"])
        self.assertEqual(assessment["normal_class_positive_models"], list(EXPECTED_MODELS))
        self.assertIsNotNone(assessment["normal_class_guidance"])
        self.assertIn("does not rule out", assessment["normal_class_guidance"]["may_indicate"])

    def test_conflicting_model_predictions_are_moderate(self) -> None:
        assessment = build_risk_assessment(
            _outputs({"xgboost": {"MI"}}),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        self.assertEqual(assessment["category"], "Moderate")
        self.assertEqual(
            [item["class_code"] for item in assessment["conflicting_classes"]],
            ["MI"],
        )

    def test_insufficient_overall_or_lead_reliability_is_inconclusive(self) -> None:
        outputs = _outputs({model: {"MI"} for model in EXPECTED_MODELS})
        low_record = build_risk_assessment(
            outputs,
            0.49,
            _lead_scores(),
            MODEL_LEADS,
        )
        low_lead = build_risk_assessment(
            outputs,
            0.9,
            _lead_scores({"V1"}),
            MODEL_LEADS,
        )

        self.assertEqual(low_record["category"], "Inconclusive")
        self.assertTrue(low_record["repeat_ecg_recommended"])
        self.assertIn("better-quality 12-lead ECG", low_record["follow_up_guidance"])
        self.assertEqual(low_lead["category"], "Inconclusive")
        self.assertEqual(low_lead["reliability"]["low_quality_leads"], ["V1"])

    def test_missing_model_outputs_are_inconclusive(self) -> None:
        outputs = _outputs({"xgboost": {"MI"}})
        del outputs["cnn"]

        assessment = build_risk_assessment(
            outputs,
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        self.assertEqual(assessment["category"], "Inconclusive")
        self.assertEqual(assessment["missing_models"], ["cnn"])
        self.assertTrue(assessment["detected_patterns"])

    def test_inconsistent_score_and_threshold_output_is_not_trusted(self) -> None:
        outputs = _outputs({"xgboost": {"MI"}})
        outputs["xgboost"]["probabilities"][0]["MI"] = 0.4

        assessment = build_risk_assessment(
            outputs,
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        self.assertEqual(assessment["category"], "Inconclusive")
        self.assertIn("xgboost", assessment["invalid_models"])

    def test_assessment_is_json_serializable_for_research_report_export(self) -> None:
        assessment = build_risk_assessment(
            _outputs({"xgboost": {"MI"}}),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )

        exported = json.loads(json.dumps(assessment, allow_nan=False))
        self.assertTrue(exported["research_only"])
        self.assertIn("model_evidence", exported)
        self.assertIn("reliability", exported)
        self.assertIn("follow_up_guidance", exported)


if __name__ == "__main__":
    unittest.main()
