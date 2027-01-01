from __future__ import annotations

import numpy as np


class FakeEstimator:
    """Small deterministic estimator for tests; it never calls MLflow."""

    def __init__(
        self,
        probabilities: tuple[float, float] = (0.25, 0.75),
        classes: tuple[int, int] = (0, 1),
    ) -> None:
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray([probabilities], dtype=np.float64)
        self.last_input = None

    def predict_proba(self, features):
        self.last_input = features.copy()
        return self.probabilities
