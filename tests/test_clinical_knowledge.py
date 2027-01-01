"""Tests for M5 structured clinical knowledge module and safe dashboard integration."""

from __future__ import annotations

import re
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from deployment.inference_pipeline import MODEL_LEADS
from ui.clinical_knowledge import (
    CLINICAL_KNOWLEDGE,
    FRIENDLY_MODEL_NAMES,
    build_clinical_knowledge_summary,
    get_clinical_knowledge,
)
from ui.risk_assessment import (
    ABNORMAL_CLASSES,
    EXPECTED_MODELS,
    MODEL_CLASSES,
    build_risk_assessment,
)


MEDICATION_TERM_PATTERN = re.compile(
    r"\b("
    r"aspirin|statin|beta[- ]?blocker|ace inhibitor|arb|anticoagulant|warfarin|"
    r"heparin|clopidogrel|nitroglycerin|metoprolol|lisinopril|atorvastatin|"
    r"amiodarone|digoxin|dosage|prescribe|medication|drug therapy"
    r")\b",
    re.IGNORECASE,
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
    return {lead: 0.2 if lead in low else 0.9 for lead in MODEL_LEADS}


def _analysis_stub(score: float = 0.9) -> SimpleNamespace:
    return SimpleNamespace(
        reliability_score=score,
        raw_signal=np.zeros((5000, len(MODEL_LEADS))),
        filtered_signal=np.zeros((5000, len(MODEL_LEADS))),
        sampling_rate=500.0,
        lead_names=MODEL_LEADS,
        lead_reliability=pd.DataFrame(
            {
                "lead": MODEL_LEADS,
                "normalized_lead_reliability_score": [score] * len(MODEL_LEADS),
            }
        ),
        quality_report=pd.DataFrame(
            {
                "lead": MODEL_LEADS,
                "quality_score": [score] * len(MODEL_LEADS),
                "snr_db": [18.0] * len(MODEL_LEADS),
                "baseline_wander_rms_mv": [0.02] * len(MODEL_LEADS),
                "high_frequency_noise_rms_mv": [0.01] * len(MODEL_LEADS),
            }
        ),
        intervals=pd.DataFrame(
            columns=(
                "rr_interval_ms",
                "rr_status",
                "pr_interval_ms",
                "pr_status",
                "qrs_duration_ms",
                "qrs_status",
                "qt_interval_ms",
                "qt_status",
            )
        ),
        hrv_features={
            "sdnn_ms": np.nan,
            "rmssd_ms": np.nan,
            "pnn50_percent": np.nan,
            "hrv_valid_rr_count": 0,
            "hrv_successive_difference_count": 0,
        },
    )


def _render_clinical_summary_view(analysis, predictions, image_processing=None) -> None:
    import streamlit as st

    from ui.dashboard import _render_clinical_summary

    st.session_state["ecg_image_processing"] = image_processing
    st.session_state["ecg_printed_report"] = None
    st.session_state["ecg_analysis"] = analysis
    st.session_state["ecg_predictions"] = predictions
    _render_clinical_summary(analysis)


def _render_dashboard_status_view(analysis, predictions) -> None:
    import streamlit as st

    from ui.dashboard import _render_clinical_findings

    st.session_state["ecg_image_processing"] = None
    st.session_state["ecg_printed_report"] = None
    st.session_state["ecg_analysis"] = analysis
    st.session_state["ecg_predictions"] = predictions
    _render_clinical_findings(analysis, show_detailed_guidance=False)


class ClinicalKnowledgeUnitTests(unittest.TestCase):
    def test_all_five_classes_are_complete_specific_and_medication_free(self) -> None:
        self.assertEqual(set(CLINICAL_KNOWLEDGE.keys()), set(MODEL_CLASSES))

        investigation_sets = set()
        for class_code in MODEL_CLASSES:
            entry = get_clinical_knowledge(class_code.lower())
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.class_code, class_code)
            self.assertTrue(entry.title.strip())
            self.assertTrue(entry.plain_language_explanation.strip())
            self.assertTrue(entry.ecg_pattern_overview.strip())
            self.assertTrue(entry.possible_clinical_significance.strip())
            self.assertGreaterEqual(len(entry.suggested_investigations), 2)
            self.assertTrue(entry.specialist_consultation.strip())
            self.assertGreaterEqual(len(entry.emergency_warning_signs), 3)
            self.assertTrue(entry.non_diagnostic_note.strip())
            self.assertEqual(
                set(entry.urgency_by_category.keys()),
                {"Low", "Moderate", "High", "Inconclusive"},
            )
            investigation_sets.add(entry.suggested_investigations)

            # Verify no medication recommendations or prescriptions appear.
            combined = " ".join(
                [
                    entry.title,
                    entry.plain_language_explanation,
                    entry.ecg_pattern_overview,
                    entry.possible_clinical_significance,
                    " ".join(entry.suggested_investigations),
                    entry.specialist_consultation,
                    " ".join(entry.urgency_by_category.values()),
                    " ".join(entry.emergency_warning_signs),
                    entry.non_diagnostic_note,
                ]
            )
            self.assertIsNone(
                MEDICATION_TERM_PATTERN.search(combined),
                f"Unexpected medication term found in {class_code}: {combined}",
            )

        # Each class must provide tailored, non-boilerplate investigation lists.
        self.assertEqual(len(investigation_sets), len(MODEL_CLASSES))
        self.assertIsNone(get_clinical_knowledge("UNKNOWN"))

    def test_unanimous_abnormal_classes_generate_evidence_backed_items(self) -> None:
        for class_code in ABNORMAL_CLASSES:
            assessment = build_risk_assessment(
                _outputs({model: {class_code} for model in EXPECTED_MODELS}),
                0.9,
                _lead_scores(),
                MODEL_LEADS,
            )
            summary = build_clinical_knowledge_summary(assessment)
            self.assertEqual(summary.category, "High")
            self.assertFalse(summary.is_inconclusive)
            self.assertFalse(summary.is_low_reliability)
            self.assertFalse(summary.has_model_disagreement)
            self.assertEqual([item.class_code for item in summary.items], [class_code])
            item = summary.items[0]
            self.assertEqual(item.evidence_status, "unanimous_positive")
            self.assertEqual(item.evidence_source, "model_prediction")
            self.assertEqual(item.supporting_model_count, 4)
            self.assertEqual(item.valid_model_count, 4)
            for internal_key in EXPECTED_MODELS:
                self.assertNotIn(internal_key, item.evidence_summary)
            for friendly_name in FRIENDLY_MODEL_NAMES.values():
                self.assertIn(friendly_name, item.evidence_summary)

    def test_unanimous_norm_is_non_diagnostic_and_does_not_rule_out_disease(self) -> None:
        assessment = build_risk_assessment(
            _outputs({model: {"NORM"} for model in EXPECTED_MODELS}),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )
        summary = build_clinical_knowledge_summary(assessment)
        self.assertEqual(summary.category, "Low")
        self.assertFalse(summary.is_inconclusive)
        self.assertEqual([item.class_code for item in summary.items], ["NORM"])
        item = summary.items[0]
        self.assertEqual(item.evidence_status, "unanimous_norm")
        self.assertIn("does not rule out", summary.summary_message.lower())
        self.assertIn("not medical clearance", item.non_diagnostic_note.lower())
        self.assertIn("routine", summary.urgency_guidance.lower())

    def test_abnormal_model_disagreement_marks_item_uncertain_without_norm_reassurance(self) -> None:
        assessment = build_risk_assessment(
            _outputs(
                {
                    "cnn": {"NORM"},
                    "random_forest": {"HYP"},
                    "xgboost": {"HYP"},
                    "reliability_guided_xgboost_full": {"HYP"},
                }
            ),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )
        summary = build_clinical_knowledge_summary(assessment)
        self.assertEqual(summary.category, "Moderate")
        self.assertTrue(summary.has_model_disagreement)
        self.assertEqual([item.class_code for item in summary.items], ["HYP"])
        item = summary.items[0]
        self.assertEqual(item.evidence_status, "disagreement")
        self.assertIn("disagreement", item.evidence_summary.lower())
        self.assertIn("1D CNN", item.evidence_summary)
        self.assertIn("below threshold", item.evidence_summary.lower())

    def test_norm_only_disagreement_produces_no_reassuring_class_item(self) -> None:
        assessment = build_risk_assessment(
            _outputs(
                {
                    "cnn": {"NORM"},
                    "random_forest": {"NORM"},
                    "xgboost": set(),
                    "reliability_guided_xgboost_full": {"NORM"},
                }
            ),
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )
        summary = build_clinical_knowledge_summary(assessment)
        self.assertEqual(summary.category, "Moderate")
        self.assertTrue(summary.has_model_disagreement)
        self.assertEqual(summary.items, ())
        self.assertIn("not reassurance", summary.summary_message.lower())
        self.assertIn("NORM", summary.summary_message)

    def test_low_reliability_without_abnormal_flags_returns_no_class_items(self) -> None:
        assessment = build_risk_assessment(
            _outputs({model: {"NORM"} for model in EXPECTED_MODELS}),
            0.39,
            _lead_scores({"V1", "V2"}),
            MODEL_LEADS,
        )
        summary = build_clinical_knowledge_summary(assessment)
        self.assertEqual(summary.category, "Inconclusive")
        self.assertTrue(summary.is_inconclusive)
        self.assertTrue(summary.is_low_reliability)
        self.assertEqual(summary.items, ())
        self.assertIn("better-quality 12-lead ECG", summary.urgency_guidance)
        self.assertIn("not treat", summary.summary_message.lower())

    def test_low_lead_reliability_with_mi_flag_marks_flag_preliminary(self) -> None:
        assessment = build_risk_assessment(
            _outputs(
                {
                    "cnn": {"MI"},
                    "random_forest": {"MI"},
                    "xgboost": {"NORM"},
                    "reliability_guided_xgboost_full": {"MI"},
                }
            ),
            0.65,
            _lead_scores({"AVF"}),
            MODEL_LEADS,
        )
        summary = build_clinical_knowledge_summary(assessment)
        self.assertEqual(summary.category, "Inconclusive")
        self.assertTrue(summary.is_low_reliability)
        self.assertEqual([item.class_code for item in summary.items], ["MI"])
        self.assertEqual(summary.items[0].evidence_status, "low_reliability_flagged")
        self.assertIn("not conclusive", summary.items[0].evidence_summary.lower())
        self.assertIn("repeat a better-quality 12-lead ECG", summary.urgency_guidance)

    def test_missing_model_outputs_stay_inconclusive(self) -> None:
        outputs = _outputs({"cnn": {"CD"}})
        del outputs["xgboost"]
        assessment = build_risk_assessment(
            outputs,
            0.9,
            _lead_scores(),
            MODEL_LEADS,
        )
        summary = build_clinical_knowledge_summary(assessment)
        self.assertTrue(summary.is_inconclusive)
        self.assertFalse(summary.is_low_reliability)
        self.assertEqual([item.class_code for item in summary.items], ["CD"])
        self.assertEqual(summary.items[0].evidence_status, "partial_support")
        self.assertIn("missing or invalid", summary.urgency_guidance.lower())

    def test_waveform_and_printed_provenance_notes_remain_distinct(self) -> None:
        summary = build_clinical_knowledge_summary(
            None,
            waveform_findings_available=True,
            waveform_valid_lead_count=2,
            printed_report_available=True,
        )
        self.assertTrue(summary.is_inconclusive)
        self.assertEqual(summary.items, ())
        self.assertIsNotNone(summary.waveform_findings_note)
        assert summary.waveform_findings_note is not None
        self.assertIn("2/12", summary.waveform_findings_note)
        self.assertIn("separate from 12-lead model predictions", summary.waveform_findings_note)
        self.assertIn("unverified OCR extraction", summary.evidence_distinction_note)
        self.assertIn("not recommend medications", summary.non_diagnostic_disclaimer.lower())


class ClinicalKnowledgeDashboardTests(unittest.TestCase):
    def test_clinical_summary_renders_detailed_m5_guidance_without_raw_scores(self) -> None:
        analysis = _analysis_stub(0.9)
        predictions = _outputs(
            {
                "cnn": {"NORM"},
                "random_forest": {"STTC"},
                "xgboost": {"STTC"},
                "reliability_guided_xgboost_full": {"STTC"},
            }
        )
        app = AppTest.from_function(
            _render_clinical_summary_view,
            args=(analysis, predictions),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        subheaders = [item.value for item in app.subheader]
        self.assertIn("Disease / abnormality status", subheaders)
        self.assertIn("What does this mean?", subheaders)
        visible_text = "\n".join(
            item.value
            for item in (*app.markdown, *app.caption, *app.subheader, *app.warning)
        )
        self.assertIn("ST/T change (STTC) superclass pattern", visible_text)
        self.assertIn("Possible clinical significance:", visible_text)
        self.assertIn("Suggested follow-up investigations", visible_text)
        self.assertIn("Specialist consultation:", visible_text)
        self.assertIn("Urgency guidance:", visible_text)
        self.assertIn("Important precautions and emergency warning signs", visible_text)
        self.assertIn("does not recommend medications", visible_text.lower())
        self.assertNotIn("0.8", visible_text)
        self.assertNotIn("0.2", visible_text)
        self.assertNotIn("random_forest", visible_text)
        self.assertNotIn("reliability_guided_xgboost_full", visible_text)

    def test_clinical_summary_low_reliability_renders_safe_non_reassuring_guidance(self) -> None:
        analysis = _analysis_stub(0.35)
        predictions = _outputs({model: {"NORM"} for model in EXPECTED_MODELS})
        app = AppTest.from_function(
            _render_clinical_summary_view,
            args=(analysis, predictions),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        visible_text = "\n".join(
            item.value
            for item in (*app.markdown, *app.caption, *app.subheader, *app.warning)
        )
        self.assertIn("No class-level disease interpretation is generated", visible_text)
        self.assertIn("better-quality 12-lead ECG", visible_text)
        self.assertNotIn("Normal ECG (NORM) superclass output", visible_text)

    def test_dashboard_compact_abnormality_status_includes_urgency_and_emergency_note(self) -> None:
        analysis = _analysis_stub(0.9)
        predictions = _outputs({model: {"CD"} for model in EXPECTED_MODELS})
        app = AppTest.from_function(
            _render_dashboard_status_view,
            args=(analysis, predictions),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("What this means:", captions)
        self.assertIn("Urgency:", captions)
        self.assertIn("Emergency signs:", captions)
        self.assertNotIn("What does this mean?", [item.value for item in app.subheader])

    def test_unvalidated_image_clinical_summary_stays_inconclusive_without_info_alert(self) -> None:
        processing = SimpleNamespace(reconstruction=SimpleNamespace(signal=None))
        app = AppTest.from_function(
            _render_clinical_summary_view,
            args=(None, None, processing),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertEqual(app.info, [])
        self.assertEqual(
            {metric.label: metric.value for metric in app.metric}["Assessment"],
            "Inconclusive · insufficient data",
        )
        visible_text = "\n".join(
            item.value for item in (*app.markdown, *app.caption, *app.warning)
        )
        self.assertIn("No class-level disease interpretation is generated", visible_text)
        self.assertIn("emergency", visible_text.lower())


if __name__ == "__main__":
    unittest.main()
