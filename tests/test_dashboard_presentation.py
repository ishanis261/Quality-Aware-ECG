from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from deployment.inference_pipeline import MODEL_LEADS
from ui.dashboard import (
    DOCTOR_NAVIGATION,
    _lead_reliability_table,
    _render_lead_reliability,
    _leadwise_mean_heart_rates,
    _quality_band_label,
    _render_clinical_summary,
    _render_clinical_summary_metrics,
    _summary_features,
    _validated_reliability_score,
    _valid_interval_landmark_samples,
)
from ui.ecg_image_loader import ImageInspection
from ui.ecg_image_processing import OCRSpan
from ui.ecg_printed_report import extract_printed_ecg_report
from ui.risk_assessment import EXPECTED_MODELS, MODEL_CLASSES


def _render_digital_quality(analysis) -> None:
    import streamlit as st

    from ui.dashboard import _render_signal_quality

    st.session_state["ecg_image_processing"] = None
    _render_signal_quality(analysis)


def _render_image_quality(processing) -> None:
    import streamlit as st

    from ui.dashboard import _render_signal_quality

    st.session_state["ecg_image_processing"] = processing
    _render_signal_quality(None)


def _render_missing_clinical_summary() -> None:
    from ui.dashboard import _render_clinical_summary_metrics

    _render_clinical_summary_metrics(None)


def _render_unvalidated_image_summary(processing) -> None:
    import streamlit as st

    from ui.dashboard import _render_clinical_summary

    st.session_state["ecg_image_processing"] = processing
    _render_clinical_summary(None)


def _render_image_clinical_summary(processing, printed_report) -> None:
    import streamlit as st

    from ui.dashboard import _render_clinical_summary

    st.session_state["ecg_image_processing"] = processing
    st.session_state["ecg_printed_report"] = printed_report
    _render_clinical_summary(None)


def _render_digital_clinical_summary(analysis, predictions) -> None:
    import streamlit as st

    from ui.dashboard import _render_clinical_summary

    st.session_state["ecg_image_processing"] = None
    st.session_state["ecg_analysis"] = analysis
    st.session_state["ecg_predictions"] = predictions
    _render_clinical_summary(analysis)


def _render_digital_dashboard(analysis, predictions) -> None:
    import streamlit as st

    from ui.dashboard import _render_doctor_dashboard

    st.session_state["ecg_image_processing"] = None
    st.session_state["ecg_analysis"] = analysis
    st.session_state["ecg_predictions"] = predictions
    st.session_state["analysis_record_name"] = "Synthetic ECG"
    _render_doctor_dashboard(analysis)


def _render_reliability_dashboard(analysis, invalid_image_processing) -> None:
    import streamlit as st

    from ui.dashboard import (
        _render_doctor_dashboard,
        _render_lead_reliability,
        _render_overall_reliability,
    )

    st.session_state["ecg_image_processing"] = None
    st.session_state["ecg_analysis"] = analysis
    st.session_state["ecg_predictions"] = None
    st.session_state["analysis_record_name"] = "Reliability test ECG"
    _render_doctor_dashboard(analysis)
    _render_lead_reliability(analysis)
    _render_overall_reliability(
        analysis,
        image_processing=invalid_image_processing,
    )


def _render_digital_ecg_analysis(analysis) -> None:
    import streamlit as st

    from ui.dashboard import _render_ecg_analysis_page

    st.session_state["ecg_image_processing"] = None
    _render_ecg_analysis_page(analysis)


def _analysis_with_reliability(score: float = 0.9):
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


def _analysis_with_measurements():
    analysis = _analysis_with_reliability()
    analysis.intervals = pd.DataFrame(
        {
            "r_peak_sample": [100, 550, 1000, 1450],
            "rr_interval_ms": [900.0, 900.0, 900.0, np.nan],
            "rr_status": ["available", "available", "available", "no_following_r_peak"],
            "pr_interval_ms": [160.0, 160.0, 160.0, np.nan],
            "pr_status": ["valid", "valid", "valid", "missing_boundary"],
            "qrs_duration_ms": [92.0, 92.0, 92.0, np.nan],
            "qrs_status": ["valid", "valid", "valid", "missing_boundary"],
            "qt_interval_ms": [400.0, 400.0, 400.0, np.nan],
            "qt_status": ["valid", "valid", "valid", "missing_boundary"],
        }
    )
    analysis.hrv_features.update(
        {
            "sdnn_ms": 42.0,
            "rmssd_ms": 31.0,
            "pnn50_percent": 50.0,
            "hrv_valid_rr_count": 3,
            "hrv_successive_difference_count": 2,
            "hrv_limitation": "Exploratory short-record HRV.",
        }
    )
    return analysis


def _model_outputs(flagged_class: str | None = None) -> dict:
    outputs = {}
    for model_name in EXPECTED_MODELS:
        probabilities = {
            class_name: 0.8 if class_name == flagged_class else 0.2
            for class_name in MODEL_CLASSES
        }
        thresholds = {class_name: 0.5 for class_name in MODEL_CLASSES}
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


class DashboardPresentationTests(unittest.TestCase):
    def test_clinician_navigation_hides_model_results_and_prioritizes_summary(self) -> None:
        self.assertEqual(
            DOCTOR_NAVIGATION,
            (
                "Dashboard",
                "Clinical Summary",
                "ECG Analysis",
                "Signal Quality",
                "Reports",
            ),
        )

    def test_missing_clinical_measurements_do_not_create_empty_cards(self) -> None:
        app = AppTest.from_function(
            _render_missing_clinical_summary,
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertEqual(app.metric, [])

    def test_clinical_summary_uses_session_predictions_for_findings(self) -> None:
        analysis = _analysis_with_reliability()
        predictions = _model_outputs("MI")
        app = AppTest.from_function(
            _render_digital_clinical_summary,
            args=(analysis, predictions),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertEqual(
            {metric.label: metric.value for metric in app.metric}["Assessment"],
            "Abnormality signal detected",
        )
        visible_text = "\n".join(
            item.value
            for item in (*app.markdown, *app.caption, *app.subheader)
        )
        self.assertIn("Myocardial infarction (MI) superclass pattern", visible_text)
        self.assertIn("Medical review:** Recommended", visible_text)
        self.assertNotIn("0.8", visible_text)
        self.assertNotIn("random_forest", visible_text)

    def test_dashboard_shows_available_measurements_reliability_and_status(self) -> None:
        app = AppTest.from_function(
            _render_digital_dashboard,
            args=(_analysis_with_measurements(), _model_outputs()),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Heart Rate"], "66.7 bpm")
        self.assertEqual(metrics["PR Interval"], "160.0 ms")
        self.assertEqual(metrics["QRS Duration"], "92.0 ms")
        self.assertEqual(metrics["QT Interval"], "400.0 ms")
        self.assertEqual(metrics["HRV · SDNN"], "42.0 ms")
        self.assertEqual(metrics["ECG Reliability Score"], "90%")
        self.assertEqual(
            metrics["Assessment"],
            "No abnormality detected by evaluated models",
        )
        self.assertEqual(len(app.get("plotly_chart")), 1)

    def test_reliability_dashboard_displays_overall_and_all_leads_without_fabrication(self) -> None:
        analysis = _analysis_with_reliability()
        invalid_image_processing = SimpleNamespace(
            inspection=SimpleNamespace(calibration_confirmed=False),
            reconstruction=SimpleNamespace(signal=None),
        )
        app = AppTest.from_function(
            _render_reliability_dashboard,
            args=(analysis, invalid_image_processing),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        reliability_metrics = [
            metric
            for metric in app.metric
            if metric.label == "ECG Reliability Score"
        ]
        self.assertEqual([metric.value for metric in reliability_metrics], ["90%"])
        self.assertTrue(
            any(
                "I" in str(dataframe.value)
                and "aVR" in str(dataframe.value)
                and "V6" in str(dataframe.value)
                and "90.0%" in str(dataframe.value)
                for dataframe in app.dataframe
            )
        )
        self.assertTrue(
            any(
                "30% mean lead reliability" in caption.value
                for caption in app.caption
            )
        )
        self.assertTrue(
            any(
                "calibration was not confirmed" in caption.value
                for caption in app.caption
            )
        )
        self.assertIsNone(
            _validated_reliability_score(
                analysis,
                invalid_image_processing,
            )
        )
        incomplete = _analysis_with_reliability()
        missing_index = MODEL_LEADS.index("V2")
        incomplete.lead_names = tuple(
            lead for lead in MODEL_LEADS if lead != "V2"
        )
        incomplete.raw_signal = np.delete(
            incomplete.raw_signal,
            missing_index,
            axis=1,
        )
        incomplete.lead_reliability = incomplete.lead_reliability.loc[
            incomplete.lead_reliability["lead"] != "V2"
        ].copy()
        incomplete.lead_reliability.loc[
            incomplete.lead_reliability["lead"] == "V3",
            "normalized_lead_reliability_score",
        ] = np.nan
        lead_table = _lead_reliability_table(incomplete)
        self.assertEqual(len(lead_table), 12)
        for lead in ("V2", "V3"):
            unavailable = lead_table.loc[lead_table["Lead"] == lead].iloc[0]
            self.assertEqual(unavailable["Reliability score"], "Unavailable")
            self.assertEqual(unavailable["Signal quality"], "Insufficient data")

    def test_ecg_analysis_shows_waveform_and_leadwise_heart_rates(self) -> None:
        analysis = _analysis_with_measurements()
        lead_rows = tuple(
            {
                "Lead": lead,
                "Mean heart rate": "66.7 bpm",
                "Valid RR intervals": 3,
                "Status": "Available",
            }
            for lead in MODEL_LEADS
        )
        with patch(
            "ui.dashboard._leadwise_mean_heart_rates",
            return_value=(lead_rows, 66.7),
        ):
            app = AppTest.from_function(
                _render_digital_ecg_analysis,
                args=(analysis,),
                default_timeout=30,
            ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertIn("12-lead waveform", [item.value for item in app.subheader])
        self.assertIn("Lead-wise mean heart rate", [item.value for item in app.subheader])
        self.assertIn(
            "66.7 bpm",
            [metric.value for metric in app.metric],
        )
        self.assertTrue(
            any(
                "aVR" in str(dataframe.value)
                and "90.0%" in str(dataframe.value)
                for dataframe in app.dataframe
            )
        )
        self.assertEqual(len(app.get("plotly_chart")), 1)

    def test_lead_reliability_table_orders_all_leads_and_marks_missing_or_invalid(self) -> None:
        analysis = _analysis_with_reliability()
        missing_lead = "V2"
        invalid_lead = "V3"
        missing_index = MODEL_LEADS.index(missing_lead)
        analysis.lead_names = tuple(
            lead for lead in MODEL_LEADS if lead != missing_lead
        )
        analysis.raw_signal = np.delete(
            analysis.raw_signal,
            missing_index,
            axis=1,
        )
        analysis.lead_reliability = analysis.lead_reliability.loc[
            analysis.lead_reliability["lead"] != missing_lead
        ].copy()
        analysis.lead_reliability.loc[
            analysis.lead_reliability["lead"] == "I",
            "normalized_lead_reliability_score",
        ] = 0.4
        analysis.lead_reliability.loc[
            analysis.lead_reliability["lead"] == invalid_lead,
            "normalized_lead_reliability_score",
        ] = np.nan
        analysis.quality_report.loc[
            analysis.quality_report["lead"] == "I",
            "snr_db",
        ] = -3.2

        table = _lead_reliability_table(analysis)

        self.assertEqual(
            table["Lead"].tolist(),
            ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
        )
        self.assertEqual(
            table.loc[table["Lead"] == "V2", "Reliability score"].iloc[0],
            "Unavailable",
        )
        self.assertEqual(
            table.loc[table["Lead"] == "V2", "Signal quality"].iloc[0],
            "Insufficient data",
        )
        self.assertEqual(
            table.loc[table["Lead"] == "V3", "Reliability score"].iloc[0],
            "Unavailable",
        )
        self.assertTrue(
            table.loc[table["Lead"] == "I", "Reliability score"].iloc[0].endswith("%")
        )
        self.assertEqual(
            table.loc[table["Lead"] == "I", "Signal quality"].iloc[0],
            "Poor signal quality",
        )
        self.assertEqual(
            table.loc[table["Lead"] == "I", "Reason / status"].iloc[0],
            "Low estimated SNR (-3.2 dB)",
        )

    def test_clinical_summary_states_when_no_abnormality_is_detected(self) -> None:
        analysis = _analysis_with_reliability()
        app = AppTest.from_function(
            _render_digital_clinical_summary,
            args=(analysis, _model_outputs()),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(
            metrics["Assessment"],
            "No abnormality detected by evaluated models",
        )
        self.assertTrue(
            any(
                "does not rule out disease" in item.value.lower()
                for item in app.markdown
            )
        )

    def test_partial_model_outputs_keep_findings_inconclusive(self) -> None:
        analysis = _analysis_with_reliability()
        predictions = _model_outputs("MI")
        predictions.pop("random_forest")
        app = AppTest.from_function(
            _render_digital_clinical_summary,
            args=(analysis, predictions),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(
            metrics["Assessment"],
            "Possible abnormality flagged · overall result inconclusive",
        )
        visible_text = "\n".join(item.value for item in app.info).lower()
        self.assertIn("complete valid model outputs are unavailable", visible_text)
        self.assertIn("Medical review:** Recommended", "\n".join(item.value for item in app.markdown))

    def test_hrv_summary_uses_only_existing_finite_values(self) -> None:
        analysis = _analysis_with_reliability()
        analysis.hrv_features.update(
            {
                "sdnn_ms": 42.0,
                "rmssd_ms": np.nan,
                "pnn50_percent": 12.5,
                "hrv_valid_rr_count": 4,
                "hrv_successive_difference_count": 3,
            }
        )

        summary = _summary_features(analysis)

        self.assertEqual(summary["hrv_sdnn_ms"], 42.0)
        self.assertIsNone(summary["hrv_rmssd_ms"])
        self.assertEqual(summary["hrv_pnn50_percent"], 12.5)

    def test_leadwise_mean_heart_rate_uses_valid_rr_and_reliability(self) -> None:
        signal = np.zeros((5000, len(MODEL_LEADS)))
        scores = tuple(0.4 if lead == "V1" else 0.9 for lead in MODEL_LEADS)
        detected = {
            "P": [None, None, None],
            "Q": [None, None, None],
            "R": [100, 600, 1600],
            "S": [None, None, None],
            "T": [None, None, None],
        }
        with patch(
            "ui.dashboard.waveform_delineation.delineate_pqrst",
            return_value=detected,
        ) as delineate:
            rows, overall_mean = _leadwise_mean_heart_rates(
                signal,
                500.0,
                MODEL_LEADS,
                scores,
            )

        self.assertEqual(overall_mean, 40.0)
        self.assertEqual(rows[0]["Mean heart rate"], "40.0 bpm")
        self.assertEqual(rows[0]["Valid RR intervals"], 2)
        self.assertEqual(rows[MODEL_LEADS.index("V1")]["Mean heart rate"], "Not available")
        self.assertEqual(delineate.call_count, len(MODEL_LEADS) - 1)

    def test_partial_image_reconstruction_is_not_treated_as_analyzed(self) -> None:
        processing = SimpleNamespace(
            reconstruction=SimpleNamespace(signal=np.zeros((2500, 12)))
        )
        app = AppTest.from_function(
            _render_unvalidated_image_summary,
            args=(processing,),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertFalse(
            any(
                "Not available" in metric.value
                for metric in app.metric
            )
        )
        self.assertTrue(
            any(
                "Waveform-based measurements are unavailable because image validation "
                "was incomplete. Printed report measurements are shown separately "
                "where available."
                == item.value
                for item in app.caption
            )
        )
        self.assertEqual(
            {metric.label: metric.value for metric in app.metric}["Assessment"],
            "Inconclusive · insufficient data",
        )

    def test_clinical_summary_renders_printed_ocr_when_waveform_is_unvalidated(self) -> None:
        processing = SimpleNamespace(reconstruction=SimpleNamespace(signal=None))
        printed_report = extract_printed_ecg_report(
            None,
            ocr_spans=(
                OCRSpan(
                    "HR: 112 bpm",
                    0.95,
                    (360.0, 24.0, 500.0, 48.0),
                    "printed-header",
                ),
                OCRSpan(
                    "PR: 156 ms",
                    0.93,
                    (360.0, 54.0, 500.0, 78.0),
                    "printed-header",
                ),
                OCRSpan(
                    "QRS: 94 ms",
                    0.92,
                    (360.0, 84.0, 500.0, 108.0),
                    "printed-header",
                ),
                OCRSpan(
                    "QT/QTc: 340/462 ms",
                    0.90,
                    (360.0, 114.0, 560.0, 138.0),
                    "printed-header",
                ),
            ),
            run_targeted_ocr=False,
        )

        app = AppTest.from_function(
            _render_image_clinical_summary,
            args=(processing, printed_report),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Heart Rate"], "112 bpm")
        self.assertEqual(metrics["PR Interval"], "156 ms")
        self.assertEqual(metrics["QRS Duration"], "94 ms")
        self.assertEqual(metrics["QT Interval"], "340 ms")
        self.assertEqual(metrics["QTc Interval"], "462 ms")
        self.assertNotIn("RR Interval", metrics)
        self.assertNotIn("HRV · SDNN", metrics)
        self.assertNotIn("Signal Quality", metrics)
        self.assertNotIn("ECG Reliability Score", metrics)
        self.assertTrue(
            any(
                "Waveform-based measurements are unavailable because image validation "
                "was incomplete. Printed report measurements are shown separately "
                "where available."
                == item.value
                for item in app.caption
            )
        )
        self.assertIn(
            "Extracted from printed ECG report (OCR)",
            [item.value for item in app.subheader],
        )

    def test_waveform_annotations_use_only_valid_detected_samples(self) -> None:
        intervals = pd.DataFrame(
            {
                "p_onset_sample": [8, 18, 30, -1, 500],
                "pr_status": ["valid", "missing_boundary", "valid", "valid", "valid"],
            }
        )

        samples = _valid_interval_landmark_samples(
            intervals,
            "p_onset_sample",
            "pr_status",
            {"valid"},
            sample_count=100,
        )

        np.testing.assert_array_equal(samples, np.asarray([8, 30]))

    def test_digital_reliability_labels_use_high_moderate_low_bands(self) -> None:
        self.assertEqual(_quality_band_label(0.75), "High")
        self.assertEqual(_quality_band_label(0.50), "Moderate")
        self.assertEqual(_quality_band_label(0.49), "Low")
        self.assertEqual(_quality_band_label(None), "Low")
        self.assertEqual(_quality_band_label(0.90, complete=False), "Incomplete")

    def test_digital_quality_page_shows_record_score_and_non_diagnostic_context(self) -> None:
        analysis = SimpleNamespace(
            reliability_score=0.82,
            lead_reliability=pd.DataFrame(
                {
                    "lead": MODEL_LEADS,
                    "normalized_lead_reliability_score": [0.82] * len(MODEL_LEADS),
                }
            ),
            lead_names=MODEL_LEADS,
            raw_signal=np.zeros((5000, len(MODEL_LEADS))),
            sampling_rate=500.0,
            quality_report=pd.DataFrame(
                {
                    "lead": MODEL_LEADS,
                    "snr_db": [18.0] * len(MODEL_LEADS),
                    "baseline_wander_rms_mv": [0.02] * len(MODEL_LEADS),
                    "high_frequency_noise_rms_mv": [0.01] * len(MODEL_LEADS),
                }
            ),
        )
        app = AppTest.from_function(
            _render_digital_quality,
            args=(analysis,),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertIn("High", [metric.value for metric in app.metric])
        self.assertIn("82%", [metric.value for metric in app.metric])
        self.assertIn(
            "not diagnostic confidence",
            "\n".join(item.value for item in app.caption).lower(),
        )
        self.assertTrue(
            any(
                "82.0%" in str(dataframe.value)
                for dataframe in app.dataframe
            )
        )
        table = _lead_reliability_table(analysis)
        self.assertIn("Baseline wander RMS (mV)", table.columns)
        self.assertEqual(
            table.loc[table["Lead"] == "I", "Baseline wander RMS (mV)"].iloc[0],
            "0.020",
        )

    def test_image_quality_page_never_displays_a_numerical_reliability_score(self) -> None:
        processing = SimpleNamespace(
            inspection=ImageInspection(
                identified_leads=(),
                paper_speed_mm_s=None,
                gain_mm_per_mv=None,
                calibration_confirmed=False,
                grid_detected=False,
                grid_spacing_pixels=(),
                warnings=(),
            ),
            reconstruction=SimpleNamespace(
                signal=None,
                reason="Incomplete 10-second 12-lead reconstruction.",
                warnings=(),
                lead_waveforms={"I": np.zeros(100)},
                lead_durations={"I": 3.5},
                lead_missing_segments={"I": ()},
            ),
        )
        app = AppTest.from_function(
            _render_image_quality,
            args=(processing,),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        values = [metric.value for metric in app.metric]
        self.assertIn("Not passed", values)
        self.assertTrue(any("Limited" in value for value in values))
        self.assertFalse(any("/ 1.00" in value for value in values))
        self.assertNotIn(
            "ECG Reliability Score",
            [metric.label for metric in app.metric],
        )
        self.assertIn(
            "qualitative and separate",
            "\n".join(item.value for item in app.caption).lower(),
        )
        self.assertTrue(
            any(
                "reliability scoring is unavailable" in item.value.lower()
                for item in app.caption
            )
        )

    def test_clinical_findings_shows_model_support_disagreement_and_threshold_table(self) -> None:
        analysis = _analysis_with_reliability()
        predictions = _model_outputs("HYP")
        # CNN stays NORM while the three tabular models flag HYP (disagreement on both HYP & NORM).
        predictions["cnn"]["probabilities"] = [
            {"NORM": 0.91, "MI": 0.02, "STTC": 0.02, "HYP": 0.22, "CD": 0.03}
        ]
        predictions["cnn"]["predictions"] = [
            {"NORM": True, "MI": False, "STTC": False, "HYP": False, "CD": False}
        ]
        # Drop one model's output? No — test complete disagreement first, and verify table + no raw probs.
        app = AppTest.from_function(
            _render_digital_clinical_summary,
            args=(analysis, predictions),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        visible_text = "\n".join(
            item.value
            for item in (*app.markdown, *app.caption, *app.subheader)
        )
        self.assertIn("Flagged by 3/4 models", visible_text)
        for friendly_name in (
            "1D CNN",
            "Random Forest",
            "Baseline XGBoost",
            "Reliability-Guided XGBoost",
        ):
            self.assertIn(friendly_name, visible_text)
        self.assertIn("Model disagreement:", visible_text)
        self.assertIn("**NORM**", visible_text)
        self.assertIn("**HYP**", visible_text)
        self.assertNotIn("random_forest", visible_text)
        self.assertNotIn("reliability_guided_xgboost_full", visible_text)
        self.assertNotIn("0.91", visible_text)
        self.assertNotIn("0.22", visible_text)
        self.assertIn("Per-model threshold results", [exp.label for exp in app.expander])
        threshold_tables = [df.value for df in app.dataframe if "Model" in df.value.columns]
        self.assertEqual(len(threshold_tables), 1)
        table = threshold_tables[0]
        self.assertEqual(list(table.columns), ["Model", "NORM", "MI", "STTC", "HYP", "CD"])
        self.assertEqual(list(table["Model"]), [
            "1D CNN",
            "Random Forest",
            "Baseline XGBoost",
            "Reliability-Guided XGBoost",
        ])
        self.assertEqual(list(table["HYP"]), [
            "Below threshold",
            "Threshold met",
            "Threshold met",
            "Threshold met",
        ])

    def test_reported_ecg_findings_integrated_in_status_card_without_blue_alert(self) -> None:
        processing = SimpleNamespace(reconstruction=SimpleNamespace(signal=None))
        interp_text = "Sinus tachycardia · Left Axis Deviation · Possible LBBB"
        printed_report = extract_printed_ecg_report(
            None,
            ocr_spans=(
                OCRSpan(
                    "HR: 112 bpm",
                    0.95,
                    (360.0, 24.0, 500.0, 48.0),
                    "printed-header",
                ),
                OCRSpan(
                    interp_text,
                    0.94,
                    (360.0, 54.0, 920.0, 82.0),
                    "printed-header",
                ),
            ),
            run_targeted_ocr=False,
        )
        # Ensure we verify against whatever the parser actually returned, preserving confidence.
        extracted = printed_report.printed_interpretation
        self.assertEqual(extracted.status, "extracted_unconfirmed")
        self.assertIsNotNone(extracted.confidence)

        app = AppTest.from_function(
            _render_image_clinical_summary,
            args=(processing, printed_report),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Assessment"], "Inconclusive · insufficient data")
        self.assertEqual(app.info, [])
        all_markdown = "\n".join(item.value for item in app.markdown)
        all_captions = "\n".join(item.value for item in app.caption)
        self.assertIn("**Reported ECG Findings**", all_markdown)
        self.assertIn(extracted.value, all_markdown)
        self.assertIn("Reported interpretation · Pending verification", all_captions)
        self.assertNotIn("Printed machine interpretation", all_markdown)
        self.assertIn("Medical review:** Recommended", all_markdown)

    def test_reported_ecg_findings_hidden_when_no_interpretation_exists(self) -> None:
        processing = SimpleNamespace(reconstruction=SimpleNamespace(signal=None))
        # Case A: completely empty printed report (no measurements, no interpretation)
        empty_report = extract_printed_ecg_report(None, ocr_spans=(), run_targeted_ocr=False)
        app_empty = AppTest.from_function(
            _render_image_clinical_summary,
            args=(processing, empty_report),
            default_timeout=30,
        ).run()
        self.assertFalse(app_empty.exception, [item.message for item in app_empty.exception])
        self.assertEqual(
            {metric.label: metric.value for metric in app_empty.metric}["Assessment"],
            "Inconclusive · insufficient data",
        )
        self.assertNotIn("Reported ECG Findings", "\n".join(i.value for i in app_empty.markdown))
        self.assertNotIn("Pending verification", "\n".join(i.value for i in app_empty.caption))
        self.assertEqual(app_empty.info, [])

        # Case B: OCR measurements exist, but no printed machine interpretation
        meas_only_report = extract_printed_ecg_report(
            None,
            ocr_spans=(
                OCRSpan(
                    "HR: 112 bpm",
                    0.95,
                    (360.0, 24.0, 500.0, 48.0),
                    "printed-header",
                ),
            ),
            run_targeted_ocr=False,
        )
        app_meas = AppTest.from_function(
            _render_image_clinical_summary,
            args=(processing, meas_only_report),
            default_timeout=30,
        ).run()
        self.assertFalse(app_meas.exception, [item.message for item in app_meas.exception])
        metrics = {metric.label: metric.value for metric in app_meas.metric}
        self.assertEqual(metrics["Heart Rate"], "112 bpm")
        self.assertEqual(metrics["Assessment"], "Inconclusive · insufficient data")
        self.assertNotIn("Reported ECG Findings", "\n".join(i.value for i in app_meas.markdown))
        self.assertNotIn("Pending verification", "\n".join(i.value for i in app_meas.caption))
        self.assertEqual(app_meas.info, [])


if __name__ == "__main__":
    unittest.main()
