"""Multi-label Random Forest classifier for extracted numerical ECG features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputClassifier


class RandomForestECGModel:
    """Multi-label Random Forest classifier wrapped with median imputation."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = 18,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
        class_weight: Optional[str | Dict[int, float]] = "balanced_subsample",
        random_state: int = 42,
        n_jobs: int = -1,
        feature_names: Optional[Sequence[str]] = None,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.feature_names: Optional[List[str]] = list(feature_names) if feature_names is not None else None
        self.class_names: Optional[List[str]] = list(class_names) if class_names is not None else None
        self.imputer = SimpleImputer(strategy="median")
        base_rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.classifier = MultiOutputClassifier(base_rf, n_jobs=1)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "RandomForestECGModel":
        """Fit multi-label Random Forest on ``X`` and binary matrix ``Y`` of shape ``(N, C)``."""
        Y_arr = np.asarray(Y, dtype=int)
        if Y_arr.ndim != 2:
            raise ValueError(f"Expected 2D multi-label target matrix (N, C), got shape {Y_arr.shape}.")

        X_clean = self.imputer.fit_transform(X)
        if sample_weight is not None:
            self.classifier.fit(X_clean, Y_arr, sample_weight=sample_weight)
        else:
            self.classifier.fit(X_clean, Y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return positive-class probabilities of shape ``(N, C)``."""
        X_clean = self.imputer.transform(X)
        per_label_probs = self.classifier.predict_proba(X_clean)

        cols: List[np.ndarray] = []
        for est, probs in zip(self.classifier.estimators_, per_label_probs):
            classes = list(est.classes_)
            if 1 in classes:
                cols.append(probs[:, classes.index(1)])
            else:
                cols.append(np.zeros(X_clean.shape[0], dtype=float))
        return np.column_stack(cols)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict multi-label binary matrix ``(N, C)`` using ``threshold``."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def get_feature_importance(self, top_k: Optional[int] = None) -> List[Dict[str, float | str]]:
        """Return mean feature importances averaged across all label estimators."""
        importances = np.mean(
            [est.feature_importances_ for est in self.classifier.estimators_],
            axis=0,
        )
        names = self.feature_names or [f"feature_{i}" for i in range(len(importances))]
        ranked = sorted(
            ({"feature": name, "importance": float(score)} for name, score in zip(names, importances)),
            key=lambda item: item["importance"],
            reverse=True,
        )
        return ranked[:top_k] if top_k is not None else ranked

    def save(self, path: Path | str) -> Path:
        """Serialize trained multi-label Random Forest artifact with joblib."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "random_forest_multilabel",
            "imputer": self.imputer,
            "classifier": self.classifier,
            "feature_names": self.feature_names,
            "class_names": self.class_names,
        }
        joblib.dump(payload, dest)
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "RandomForestECGModel":
        """Load a serialized ``RandomForestECGModel`` artifact."""
        payload = joblib.load(Path(path))
        instance = cls(
            feature_names=payload.get("feature_names"),
            class_names=payload.get("class_names"),
        )
        instance.imputer = payload["imputer"]
        instance.classifier = payload["classifier"]
        return instance


def build_random_forest(**kwargs: Any) -> RandomForestECGModel:
    """Factory helper to instantiate ``RandomForestECGModel``."""
    return RandomForestECGModel(**kwargs)
