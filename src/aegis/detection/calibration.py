"""Probability calibration for the fast-lane detector.

Implements temperature scaling (a 1-parameter logistic regression on the
logit of the raw score) and isotonic regression, fit against the 300-example
human-judged comparison dataset as specified in the plan ("calibrated
against 300 human labels"). Calibration quality is evaluated with Expected
Calibration Error (see src/aegis/evaluation/metrics.py::expected_calibration_error).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from aegis.logging_config import get_logger

logger = get_logger("detection.calibration")

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class TemperatureScaler:
    def __init__(self):
        self.temperature: float = 1.0
        self.fitted = False

    def fit(self, raw_probs: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        logits = _logit(np.asarray(raw_probs))
        y = np.asarray(labels).astype(np.float64)

        def nll(t: float) -> float:
            t = max(t, 1e-3)
            p = _sigmoid(logits / t)
            p = np.clip(p, _EPS, 1 - _EPS)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
        self.temperature = float(result.x)
        self.fitted = True
        logger.info("Temperature scaling fit: T=%.4f (val NLL=%.4f)", self.temperature, result.fun)
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TemperatureScaler must be fit before transform")
        logits = _logit(np.asarray(raw_probs))
        return _sigmoid(logits / self.temperature)


class IsotonicCalibrator:
    def __init__(self):
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.fitted = False

    def fit(self, raw_probs: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(np.asarray(raw_probs), np.asarray(labels))
        self.fitted = True
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("IsotonicCalibrator must be fit before transform")
        return self._iso.predict(np.asarray(raw_probs))


def build_calibrator(method: str):
    if method == "temperature_scaling":
        return TemperatureScaler()
    if method == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unknown calibration method: {method}")
