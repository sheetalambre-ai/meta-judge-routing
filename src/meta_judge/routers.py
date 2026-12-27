"""Learned routers. Each predicts, from Tier-1 and text features, how much escalating an item would help.

- SADR: one model for harm / tie / rescue, scored as P(rescue) - beta * P(harm). Not novel, see docs/AUDIT.md.
- Diff-01 (Jitkrittum et al., NeurIPS 2023): regression on the difference in correctness.
- Cascade Routing (Dekoninck et al., ICML 2025): two separate models of each judge's correctness.

The confidence and random baselines need no training and live in validity.py and the benchmark.
"""

from __future__ import annotations

from typing import Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.special import softmax

from meta_judge.calibration import TemperatureScaler

HARM, TIE, RESCUE = 0, 1, 2
MIN_CALIBRATION_ITEMS = 10
TREES = dict(max_depth=4, num_leaves=15, learning_rate=0.05, min_child_samples=20, subsample=0.8,
             colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, n_jobs=1, verbose=-1)


def compute_ternary_targets(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """What escalating does: breaks a correct verdict, changes nothing, or fixes a wrong one."""
    return np.asarray(c2, dtype=int) - np.asarray(c1, dtype=int) + 1


class SADRRouter:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(self, X, c1, c2, X_cal, c1_cal, c2_cal) -> "SADRRouter":
        y = compute_ternary_targets(c1, c2)
        self.classes, self.model, self.scaler = np.unique(y), None, TemperatureScaler()
        if len(self.classes) > 1:
            self.model = lgb.LGBMClassifier(n_estimators=180, random_state=self.seed, **TREES).fit(X, y)
            if len(X_cal) >= MIN_CALIBRATION_ITEMS:
                self.scaler.fit(self._logits(X_cal), compute_ternary_targets(c1_cal, c2_cal))
        return self

    def _logits(self, X) -> np.ndarray:
        raw = self.model.predict(X, raw_score=True)
        if raw.ndim == 1:  # only two outcomes occurred in training
            raw = np.stack([-raw, raw], axis=1)
        out = np.full((len(X), 3), -12.0)
        out[:, self.classes] = raw
        return out

    def predict_probs(self, X) -> np.ndarray:
        """P(harm), P(tie), P(rescue)."""
        if self.model is None:
            return np.tile(np.eye(3)[self.classes[0]], (len(X), 1))
        return softmax(self._logits(X) / self.scaler.temperature, axis=1)

    def predict_advantage(self, X, beta: float = 1.0) -> np.ndarray:
        p = self.predict_probs(X)
        return p[:, RESCUE] - beta * p[:, HARM]


class Diff01Router:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(self, X, c1, c2) -> "Diff01Router":
        gain = np.asarray(c2, dtype=np.float64) - np.asarray(c1, dtype=np.float64)
        self.constant: Optional[float] = float(gain[0]) if np.allclose(gain, gain[0]) else None
        if self.constant is None:
            self.model = lgb.LGBMRegressor(n_estimators=150, random_state=self.seed, **TREES).fit(X, gain)
        return self

    def predict_advantage(self, X) -> np.ndarray:
        return self.model.predict(X) if self.constant is None else np.full(len(X), self.constant)


class _Correctness:
    """Calibrated probability that one judge is right."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def fit(self, X, c, X_cal, c_cal) -> "_Correctness":
        self.constant: Optional[float] = float(np.mean(c)) if len(np.unique(c)) < 2 else None
        self.scaler = TemperatureScaler()
        if self.constant is None:
            self.model = lgb.LGBMClassifier(n_estimators=150, random_state=self.seed, **TREES).fit(X, c)
            if len(X_cal) >= MIN_CALIBRATION_ITEMS:
                self.scaler.fit(self.model.predict(X_cal, raw_score=True), c_cal)
        return self

    def predict(self, X) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(X), self.constant)
        return self.scaler.transform(self.model.predict(X, raw_score=True))


class CascadeRoutingRouter:
    def __init__(self, seed: int = 42) -> None:
        self.judges = _Correctness(seed), _Correctness(seed + 101)

    def fit(self, X, c1, c2, X_cal, c1_cal, c2_cal) -> "CascadeRoutingRouter":
        for judge, c, c_cal in zip(self.judges, (c1, c2), (c1_cal, c2_cal)):
            judge.fit(X, c, X_cal, c_cal)
        return self

    def predict_quality(self, X) -> Tuple[np.ndarray, np.ndarray]:
        """P(Tier 1 is right), P(Tier 2 is right)."""
        return self.judges[0].predict(X), self.judges[1].predict(X)
