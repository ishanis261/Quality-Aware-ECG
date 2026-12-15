from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ui.dashboard import (
    MODEL_INITIALIZATION_MESSAGE,
    ModelInferenceError,
    ModelInitializationError,
    _analysis_error_message,
    _model_bundle,
    _model_bundle_state,
    _model_readiness_status,
    _predict_analysis,
)


class ModelReadinessTests(unittest.TestCase):
    def setUp(self) -> None:
        _model_bundle_state.clear()

    def tearDown(self) -> None:
        _model_bundle_state.clear()

    def test_readiness_comes_from_initialized_bundle_members_and_is_cached(self) -> None:
        bundle = SimpleNamespace(
            random_forest=object(),
            xgboost=object(),
            reliability_xgboost=object(),
            reliability_xgboost_full=object(),
            cnn=object(),
        )
        with patch("ui.dashboard.ECGModelBundle", return_value=bundle) as initialize:
            statuses, error_type = _model_readiness_status()
            cached_statuses, cached_error_type = _model_readiness_status()

        self.assertTrue(all(statuses.values()))
        self.assertEqual(cached_statuses, statuses)
        self.assertIsNone(error_type)
        self.assertIsNone(cached_error_type)
        initialize.assert_called_once_with()

    def test_missing_bundle_member_is_not_reported_ready(self) -> None:
        bundle = SimpleNamespace(
            random_forest=None,
            xgboost=object(),
            reliability_xgboost=object(),
            reliability_xgboost_full=object(),
            cnn=object(),
        )
        with patch("ui.dashboard.ECGModelBundle", return_value=bundle):
            statuses, error_type = _model_readiness_status()

        self.assertTrue(statuses["xgboost"])
        self.assertTrue(statuses["reliability_guided_xgboost_full"])
        self.assertTrue(statuses["cnn"])
        self.assertFalse(statuses["random_forest"])
        self.assertIsNone(error_type)

    def test_initialization_failure_is_cached_and_reported_without_details(self) -> None:
        with (
            patch(
                "ui.dashboard.ECGModelBundle",
                side_effect=FileNotFoundError("C:\\private\\model.joblib"),
            ) as initialize,
            patch("ui.dashboard.LOGGER.exception"),
        ):
            statuses, error_type = _model_readiness_status()
            with self.assertRaises(ModelInitializationError):
                _model_bundle()

        self.assertFalse(any(statuses.values()))
        self.assertEqual(error_type, "FileNotFoundError")
        self.assertEqual(
            _analysis_error_message(ModelInitializationError("sensitive path")),
            MODEL_INITIALIZATION_MESSAGE,
        )
        self.assertNotIn("private", MODEL_INITIALIZATION_MESSAGE)
        initialize.assert_called_once_with()

    def test_predict_all_is_used_and_inference_failures_are_classified(self) -> None:
        analysis = SimpleNamespace(
            model_features=object(),
            raw_signal=object(),
            sampling_rate=500.0,
            reliability_score=0.8,
        )
        bundle = Mock()
        bundle.predict_all.return_value = {"xgboost": {"ready": True}}
        with patch("ui.dashboard._model_bundle", return_value=bundle):
            result = _predict_analysis(analysis)

        bundle.predict_all.assert_called_once_with(
            analysis.model_features,
            analysis.raw_signal,
            analysis.sampling_rate,
            reliability_score=analysis.reliability_score,
        )
        self.assertEqual(result, {"xgboost": {"ready": True}})

        bundle.predict_all.return_value = {
            "cnn": {"ready": True},
            "random_forest": {"ready": True},
            "xgboost": {"ready": True},
            "reliability_guided_xgboost": {"ready": True},
            "reliability_guided_xgboost_full": {"ready": True},
        }
        with patch("ui.dashboard._model_bundle", return_value=bundle):
            report_results = _predict_analysis(analysis)
        self.assertEqual(
            set(report_results),
            {"cnn", "random_forest", "xgboost", "reliability_guided_xgboost_full"},
        )

        bundle.predict_all.side_effect = ValueError("private model detail")
        with (
            patch("ui.dashboard._model_bundle", return_value=bundle),
            patch("ui.dashboard.LOGGER.exception"),
            self.assertRaises(ModelInferenceError),
        ):
            _predict_analysis(analysis)

        self.assertNotIn(
            "private",
            _analysis_error_message(ModelInferenceError("private model detail")),
        )

    def test_input_validation_message_remains_distinct(self) -> None:
        message = _analysis_error_message(ValueError("The trained models require 500 Hz."))
        self.assertIn("input could not be validated", message)
        self.assertIn("500 Hz", message)


if __name__ == "__main__":
    unittest.main()
