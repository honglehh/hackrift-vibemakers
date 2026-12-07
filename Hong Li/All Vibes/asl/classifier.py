"""Static-letter classifier with strict rejection of inaccurate signs."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import joblib
import numpy as np

import config


@dataclass
class Prediction:
    label: str | None          # accepted letter, or None if rejected
    top_label: str             # raw best class (may be NONE)
    confidence: float
    margin: float
    top3: list = field(default_factory=list)
    reason: str = ""


class SignClassifier:
    def __init__(self, path=config.CLASSIFIER_PATH):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.classes = list(self.model.classes_)
        self.meta = bundle.get("meta", {})
        self._history: deque = deque(maxlen=config.SMOOTHING_FRAMES)

    def reset(self) -> None:
        self._history.clear()

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(features, dtype=np.float32).reshape(1, -1))[0]

    def predict(self, features: np.ndarray, min_confidence: dict | None = None,
                smooth: bool = True) -> Prediction:
        probs = self.probabilities(features)
        if smooth:
            self._history.append(probs)
            probs = np.mean(self._history, axis=0)
        order = np.argsort(probs)[::-1]
        top, second = order[0], order[1]
        label = self.classes[top]
        conf = float(probs[top])
        margin = float(probs[top] - probs[second])
        top3 = [(self.classes[i], float(probs[i])) for i in order[:3]]

        need = config.CONFIDENCE_THRESHOLD
        if min_confidence and label in min_confidence:
            need = max(need, float(min_confidence[label]))

        if label == config.NONE_LABEL:
            return Prediction(None, label, conf, margin, top3, "not an ASL letter")
        if conf < need:
            return Prediction(None, label, conf, margin, top3, f"confidence {conf:.2f} < {need:.2f}")
        if margin < config.MARGIN_THRESHOLD:
            return Prediction(None, label, conf, margin, top3,
                              f"ambiguous with {self.classes[second]} (margin {margin:.2f})")
        return Prediction(label, label, conf, margin, top3, "ok")
