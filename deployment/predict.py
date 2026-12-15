"""Inference utilities for the available trained ECG models.

The utility deliberately performs only model-input preparation. It does not
re-extract tabular ECG features or calculate reliability scores from a raw
waveform. The dashboard should call the existing feature/reliability pipeline
first, then pass the resulting ordered feature row and real reliability score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import torch

from models.cnn_model import load_cnn_checkpoint
from models.random_forest import RandomForestECGModel
from models.xgboost_model import XGBoostECGModel
from src.preprocessing import FILTER_ORDER, HIGHCUT_HZ, LOWCUT_HZ, preprocess_ecg_signal


CLASS_NAMES = ("NORM", "MI", "STTC", "HYP", "CD")


def _as_frame(features: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        frame = features.copy()
    else:
        frame = pd.DataFrame([dict(features)])
    if frame.empty:
        raise ValueError("At least one tabular feature row is required.")
    return frame


class ECGModelBundle:
    """Load available trained models and expose consistent prediction methods."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
        self.deployment_dir = self.project_root / "deployment"
        self.config = json.loads((self.deployment_dir / "model_config.json").read_text(encoding="utf-8"))
        if tuple(self.config["class_names"]) != CLASS_NAMES:
            raise ValueError("Configured class order does not match the trained class order.")

        model_cfg = self.config["models"]
        random_forest_path = self._config_path(model_cfg["random_forest"]["artifact"])
        self.unavailable_models: dict[str, str] = {}
        self.random_forest = (
            RandomForestECGModel.load(random_forest_path)
            if random_forest_path.is_file()
            else None
        )
        if self.random_forest is None:
            relative_path = random_forest_path.relative_to(self.project_root)
            self.unavailable_models["random_forest"] = (
                f"Trained model artifact not found: {relative_path.as_posix()}."
            )
        self.xgboost = XGBoostECGModel.load(self._config_path(model_cfg["xgboost"]["artifact"]))
        self.reliability_xgboost = XGBoostECGModel.load(
            self._config_path(model_cfg["reliability_guided_xgboost"]["artifact"])
        )
        self.reliability_xgboost_full = XGBoostECGModel.load(
            self._config_path(model_cfg["reliability_guided_xgboost_full"]["artifact"])
        )
        self.cnn, self.cnn_info = load_cnn_checkpoint(
            self._config_path(model_cfg["cnn"]["artifact"]), device="cpu"
        )

        self.thresholds = {
            "random_forest": (
                self._read_thresholds(model_cfg["random_forest"]["report"])
                if self.random_forest is not None
                else None
            ),
            "xgboost": self._read_thresholds(model_cfg["xgboost"]["report"]),
            "reliability_guided_xgboost": np.asarray(
                model_cfg["reliability_guided_xgboost"]["thresholds"], dtype=float
            ),
            "reliability_guided_xgboost_full": self._read_thresholds(
                model_cfg["reliability_guided_xgboost_full"]["report"]
            ),
            "cnn": np.asarray(model_cfg["cnn"]["thresholds"], dtype=float),
        }
        self._validate_artifact_contracts()

    def _read_thresholds(self, report_path: str) -> np.ndarray:
        report = json.loads(self._config_path(report_path).read_text(encoding="utf-8"))
        selected = report.get("selected_thresholds")
        if selected is None:
            raise ValueError(f"Report does not contain selected_thresholds: {report_path}")
        return np.asarray([float(selected[name]) for name in CLASS_NAMES], dtype=float)

    def _config_path(self, relative_path: str) -> Path:
        """Resolve paths in model_config.json relative to the deployment directory."""
        return (self.deployment_dir / relative_path).resolve()

    def _validate_artifact_contracts(self) -> None:
        rf_names = (
            list(self.random_forest.feature_names or [])
            if self.random_forest is not None
            else []
        )
        xgb_names = list(self.xgboost.feature_names or [])
        rel_names = list(self.reliability_xgboost.feature_names or [])
        full_rel_names = list(self.reliability_xgboost_full.feature_names or [])
        if not xgb_names:
            raise ValueError("XGBoost artifact does not contain trained feature names.")
        if self.random_forest is not None and (not rf_names or rf_names != xgb_names):
            raise ValueError("RF and XGBoost feature orders do not match.")
        if rel_names != xgb_names + ["reliability_score"]:
            raise ValueError("Reliability-guided feature order is not baseline order + reliability_score.")
        if full_rel_names != xgb_names + ["reliability_score"]:
            raise ValueError(
                "Full reliability-guided feature order is not baseline order + reliability_score."
            )
        feature_orders = [xgb_names, rel_names, full_rel_names]
        if rf_names:
            feature_orders.append(rf_names)
        for names in feature_orders:
            if len(set(names)) != len(names):
                raise ValueError("A trained artifact contains duplicate feature names.")
        if self.random_forest is not None and list(self.random_forest.class_names or []) != list(CLASS_NAMES):
            raise ValueError("Random Forest class order mismatch.")
        if list(self.xgboost.class_names or []) != list(CLASS_NAMES):
            raise ValueError("XGBoost class order mismatch.")
        if list(self.reliability_xgboost.class_names or []) != list(CLASS_NAMES):
            raise ValueError("Reliability XGBoost class order mismatch.")
        if list(self.reliability_xgboost_full.class_names or []) != list(CLASS_NAMES):
            raise ValueError("Full reliability XGBoost class order mismatch.")
        if tuple(self.cnn_info.get("class_names", [])) != CLASS_NAMES:
            raise ValueError("CNN class order mismatch.")
        if self.cnn_info.get("sampling_rate") != 500.0 or self.cnn_info.get("num_samples") != 5000:
            raise ValueError("CNN checkpoint input metadata is not the trained 500 Hz/5000-sample contract.")

    @property
    def baseline_feature_names(self) -> list[str]:
        return list(self.xgboost.feature_names or [])

    @property
    def reliability_feature_names(self) -> list[str]:
        return list(self.reliability_xgboost_full.feature_names or [])

    def _tabular_result(
        self, model_name: str, probabilities: np.ndarray, thresholds: np.ndarray
    ) -> dict[str, Any]:
        probabilities = np.asarray(probabilities, dtype=float)
        predictions = probabilities >= thresholds[None, :]
        return {
            "model": model_name,
            "class_names": list(CLASS_NAMES),
            "probabilities": [
                {name: float(probabilities[row, col]) for col, name in enumerate(CLASS_NAMES)}
                for row in range(probabilities.shape[0])
            ],
            "predictions": [
                {name: bool(predictions[row, col]) for col, name in enumerate(CLASS_NAMES)}
                for row in range(predictions.shape[0])
            ],
            "thresholds": {name: float(thresholds[col]) for col, name in enumerate(CLASS_NAMES)},
            "probabilities_calibrated": False,
        }

    def predict_tabular(
        self,
        features: pd.DataFrame | Mapping[str, Any],
        reliability_score: float | np.ndarray | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Predict available tabular models from extracted features.

        ``features`` may contain extra metadata columns, but every trained feature
        column must be present. For the reliability model, a real finite score is
        mandatory either as ``reliability_score`` or as a column in ``features``.
        No reliability score is fabricated here.
        """
        frame = _as_frame(features)
        baseline = self.baseline_feature_names
        missing = [name for name in baseline if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing trained feature columns: {missing}")
        x_baseline = frame[baseline].to_numpy(dtype=np.float32)
        result: dict[str, dict[str, Any]] = {
            "xgboost": self._tabular_result(
                "xgboost", self.xgboost.predict_proba(x_baseline), self.thresholds["xgboost"]
            ),
        }
        if self.random_forest is not None:
            result["random_forest"] = self._tabular_result(
                "random_forest",
                self.random_forest.predict_proba(x_baseline),
                self.thresholds["random_forest"],
            )

        if reliability_score is None and "reliability_score" in frame.columns:
            rel = frame["reliability_score"].to_numpy(dtype=np.float32)
        elif reliability_score is not None:
            rel = np.asarray(reliability_score, dtype=np.float32)
            if rel.ndim == 0:
                rel = np.full(len(frame), float(rel), dtype=np.float32)
        else:
            raise ValueError(
                "A real reliability_score is required for the reliability-guided model; "
                "provide it explicitly or include a reliability_score column."
            )
        if rel.shape != (len(frame),) or not np.isfinite(rel).all() or not ((rel >= 0.0) & (rel <= 1.0)).all():
            raise ValueError("reliability_score must be one finite value in [0, 1] per input row.")
        x_reliability = np.column_stack([x_baseline, rel]).astype(np.float32)
        result["reliability_guided_xgboost"] = self._tabular_result(
            "reliability_guided_xgboost",
            self.reliability_xgboost.predict_proba(x_reliability),
            self.thresholds["reliability_guided_xgboost"],
        )
        result["reliability_guided_xgboost_full"] = self._tabular_result(
            "reliability_guided_xgboost_full",
            self.reliability_xgboost_full.predict_proba(x_reliability),
            self.thresholds["reliability_guided_xgboost_full"],
        )
        return result

    def predict_cnn(self, raw_signal: np.ndarray, fs: float) -> dict[str, Any]:
        """Predict CNN outputs from one raw physical ECG waveform."""
        raw = np.asarray(raw_signal, dtype=np.float64)
        if raw.shape != (5000, 12):
            raise ValueError(f"CNN expects raw_signal shape (5000, 12), got {raw.shape}.")
        if not np.isfinite(raw).all() or not np.isclose(fs, 500.0):
            raise ValueError("CNN expects finite 500 Hz ECG data.")
        filtered, _ = preprocess_ecg_signal(
            raw, fs=fs, lowcut_hz=LOWCUT_HZ, highcut_hz=HIGHCUT_HZ, order=FILTER_ORDER
        )
        waveform = filtered.astype(np.float32).T
        mean = waveform.mean(axis=-1, keepdims=True)
        std = waveform.std(axis=-1, keepdims=True) + 1e-6
        normalized = (waveform - mean) / std
        with torch.no_grad():
            logits = self.cnn(torch.from_numpy(normalized[None, ...]))
            probabilities = torch.sigmoid(logits).cpu().numpy()
        return self._tabular_result("cnn", probabilities, self.thresholds["cnn"])

    def predict_all(
        self,
        features: pd.DataFrame | Mapping[str, Any],
        raw_signal: np.ndarray,
        fs: float,
        reliability_score: float | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Return predictions from every available model for the same ECG record."""
        result = self.predict_tabular(features, reliability_score=reliability_score)
        result["cnn"] = self.predict_cnn(raw_signal, fs)
        return result
