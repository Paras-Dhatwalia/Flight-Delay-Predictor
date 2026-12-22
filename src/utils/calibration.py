"""
calibration.py
--------------
Turns raw model scores into honest probabilities, and SHAP values into
percentage points. Shared by training, the API and the Streamlit app.

Calibration is a straight line in log-odds (Platt scaling), so SHAP values stay
additive after it: calibrated = slope * raw + intercept.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


@dataclass(frozen=True)
class Calibration:
    slope: float = 1.0
    intercept: float = 0.0

    @classmethod
    def fit(cls, raw_prob, y) -> "Calibration":
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6).fit(logit(raw_prob).reshape(-1, 1), y)
        return cls(float(lr.coef_[0, 0]), float(lr.intercept_[0]))

    @classmethod
    def from_params(cls, params: dict) -> "Calibration":
        c = params.get("calibration") or {}
        return cls(float(c.get("slope", 1.0)), float(c.get("intercept", 0.0)))

    def probability(self, raw_prob):
        return expit(self.slope * logit(raw_prob) + self.intercept)

    def shap(self, values: Dict[str, float], base: float):
        """Calibrated (SHAP values, base value), still in log-odds."""
        return {k: self.slope * v for k, v in values.items()}, self.slope * base + self.intercept


def to_percentage_points(shap_values: Dict[str, float], base_value: float) -> Dict[str, float]:
    """Share the gap between baseline and predicted probability across features.

    The results are in probability units (0.03 = 3 points) and sum exactly to
    ``prediction - baseline``.
    """
    total = sum(shap_values.values())
    p0, p1 = float(expit(base_value)), float(expit(base_value + total))
    scale = (p1 - p0) / total if abs(total) > 1e-6 else p0 * (1 - p0)
    return {k: v * scale for k, v in shap_values.items()}
