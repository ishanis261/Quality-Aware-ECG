"""Multi-label XGBoost classifier (one binary boosted tree ensemble per diagnostic superclass)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier


class XGBoostECGModel:
    """Multi-label XGBoost wrapper supporting per-label early stopping and sample weighting."""

    def __init__(
        self,
        num_classes: int = 5,
        n_estimators: int = 400,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        auto_scale_pos_weight: bool = True,
        random_state: int = 42,
        n_jobs: int = -1,
        feature_names: Optional[Sequence[str]] = None,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.num_classes = num_classes
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.auto_scale_pos_weight = auto_scale_pos_weight
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.feature_names: Optional[List[str]] = list(feature_names) if feature_names is not None else None
        self.class_names: Optional[List[str]] = list(class_names) if class_names is not None else None

        self.imputer = SimpleImputer(strategy="median")
        self.estimators: List[Optional[XGBClassifier]] = []
        self.constant_predictions_: List[Optional[float]] = []

    def _make_estimator(self, scale_pos_weight: float, early_stopping_rounds: Optional[int]) -> XGBClassifier:
        kwargs: Dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "scale_pos_weight": scale_pos_weight,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
        }
        if early_stopping_rounds is not None:
            kwargs["early_stopping_rounds"] = early_stopping_rounds
        return XGBClassifier(**kwargs)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        Y_val: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        early_stopping_rounds: Optional[int] = 30,
        verbose: bool = False,
    ) -> "XGBoostECGModel":
        """Fit one binary XGBoost classifier per label column in ``Y`` of shape ``(N, C)``."""
        Y_arr = np.asarray(Y, dtype=int)
        if Y_arr.ndim != 2:
            raise ValueError(f"Expected 2D multi-label target matrix (N, C), got shape {Y_arr.shape}.")
        if Y_arr.shape[1] != self.num_classes:
            self.num_classes = Y_arr.shape[1]

        X_clean = self.imputer.fit_transform(X)
        X_val_clean = self.imputer.transform(X_val) if (X_val is not None and len(X_val) > 0) else None
        Y_val_arr = np.asarray(Y_val, dtype=int) if Y_val is not None else None

        self.estimators = []
        self.constant_predictions_ = []

        for label_idx in range(self.num_classes):
            y_col = Y_arr[:, label_idx]
            unique_vals = np.unique(y_col)
            if len(unique_vals) < 2:
                self.estimators.append(None)
                self.constant_predictions_.append(float(unique_vals[0]))
                continue

            pos_count = float(np.sum(y_col == 1))
            neg_count = float(np.sum(y_col == 0))
            spw = (neg_count / max(pos_count, 1.0)) if self.auto_scale_pos_weight else 1.0

            use_es = (
                early_stopping_rounds
                if (X_val_clean is not None and Y_val_arr is not None and len(np.unique(Y_val_arr[:, label_idx])) == 2)
                else None
            )
            clf = self._make_estimator(scale_pos_weight=spw, early_stopping_rounds=use_es)

            fit_kwargs: Dict[str, Any] = {"verbose": verbose}
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
            if use_es is not None and X_val_clean is not None and Y_val_arr is not None:
                fit_kwargs["eval_set"] = [(X_val_clean, Y_val_arr[:, label_idx])]

            clf.fit(X_clean, y_col, **fit_kwargs)
            self.estimators.append(clf)
            self.constant_predictions_.append(None)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict positive probabilities of shape ``(N, C)``."""
        X_clean = self.imputer.transform(X)
        cols: List[np.ndarray] = []
        for clf, const_val in zip(self.estimators, self.constant_predictions_):
            if clf is None:
                fill_val = 0.0 if const_val is None else float(const_val)
                cols.append(np.full(X_clean.shape[0], fill_val, dtype=float))
            else:
                cols.append(clf.predict_proba(X_clean)[:, 1])
        return np.column_stack(cols)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary multi-label indicators ``(N, C)`` using ``threshold``."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def get_feature_importance(self, top_k: Optional[int] = None) -> List[Dict[str, float | str]]:
        """Return mean feature importances across all fitted label estimators."""
        valid = [clf.feature_importances_ for clf in self.estimators if clf is not None]
        if not valid:
            return []
        importances = np.mean(valid, axis=0)
        names = self.feature_names or [f"feature_{i}" for i in range(len(importances))]
        ranked = sorted(
            ({"feature": name, "importance": float(score)} for name, score in zip(names, importances)),
            key=lambda item: item["importance"],
            reverse=True,
        )
        return ranked[:top_k] if top_k is not None else ranked

    def save(self, path: Path | str) -> Path:
        """Serialize multi-label XGBoost artifact with joblib."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "xgboost_multilabel",
            "num_classes": self.num_classes,
            "imputer": self.imputer,
            "estimators": self.estimators,
            "constant_predictions": self.constant_predictions_,
            "feature_names": self.feature_names,
            "class_names": self.class_names,
        }
        joblib.dump(payload, dest)
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "XGBoostECGModel":
        """Load a serialized ``XGBoostECGModel`` artifact."""
        payload = joblib.load(Path(path))
        instance = cls(
            num_classes=payload.get("num_classes", 5),
            feature_names=payload.get("feature_names"),
            class_names=payload.get("class_names"),
        )
        instance.imputer = payload["imputer"]
        instance.estimators = payload["estimators"]
        instance.constant_predictions_ = payload["constant_predictions"]
        return instance


def build_xgboost_model(**kwargs: Any) -> XGBoostECGModel:
    """Factory helper to instantiate ``XGBoostECGModel``."""
    return XGBoostECGModel(**kwargs)
