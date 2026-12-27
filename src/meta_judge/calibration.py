"""Temperature scaling and threshold tuning on held-out calibration data."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax


class TemperatureScaler:
    """Fits one temperature by log loss, for binary log-odds (n,) or class logits (n, K)."""

    def __init__(self, min_temp: float = 0.05, max_temp: float = 20.0) -> None:
        self.bounds = (np.log(min_temp), np.log(max_temp))
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        logits, y = np.asarray(logits, dtype=np.float64), np.asarray(y_true, dtype=int)

        def loss(log_t: np.ndarray) -> float:
            scaled = logits / float(np.exp(log_t[0]))
            if logits.ndim == 1:
                return float(np.mean(np.maximum(scaled, 0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))))
            return float(-np.mean(log_softmax(scaled, axis=1)[np.arange(len(y)), y]))

        best = minimize(loss, x0=np.array([0.0]), method="L-BFGS-B", bounds=[self.bounds])
        self.temperature = float(np.exp(best.x[0]))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.asarray(logits, dtype=np.float64) / self.temperature
        return expit(scaled) if scaled.ndim == 1 else softmax(scaled, axis=1)


def best_accuracy_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    """The most accurate probability threshold. Ties go to the one nearest 0.5."""
    probs, y = np.asarray(probs, dtype=np.float64), np.asarray(y_true, dtype=int)
    best, best_accuracy = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        accuracy = float(np.mean((probs >= t) == y))
        tie = abs(accuracy - best_accuracy) <= 1e-12
        if accuracy > best_accuracy + 1e-12 or (tie and abs(t - 0.5) < abs(best - 0.5)):
            best, best_accuracy = float(t), accuracy
    return best
