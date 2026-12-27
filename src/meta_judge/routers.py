"""Routing / deferral baselines and proposed SADR (Signed-Advantage Deferral Routing).

Core Theoretical Contribution — SADR:
Legacy routers (including the original prototype and naive one-sided deferral) predict
`P(rescue)` where `rescue = 1[J1 wrong & J2 right]`. That target conflates `tie`
(`J1=J2`) with `harm` (`J1 right & J2 wrong`) and ignores heterogeneous Tier-2 cost `c(x)`.

By Bayes optimality for budgeted deferral (extending Jitkrittum et al., NeurIPS 2023),
the optimal escalation priority per unit cost is:

    score*(x) = E[Acc(J2|x) - Acc(J1|x)] / c(x)
              = (P(rescue|x) - P(harm|x)) / c(x)

SADR explicitly decomposes the ternary outcome `u in {harm=0, tie=1, rescue=2}`,
predicts calibrated ternary probabilities via a lightweight model (Linear, shallow GBDT,
or 5-member PyTorch Residual MLP Deep Ensemble), and ranks escalations by expected
signed advantage per unit cost — optionally adding an epistemic uncertainty bonus
`gamma * sigma_Delta(x)` from the Deep Ensemble for distribution-shift robustness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from meta_judge.calibration import SplitConformalDeferral, TemperatureScaler


def compute_ternary_targets(j1_correct: np.ndarray, j2_correct: np.ndarray) -> np.ndarray:
    """Map paired correctness to ternary deferral outcome: 0=harm, 1=tie, 2=rescue."""
    c1 = np.asarray(j1_correct, dtype=int)
    c2 = np.asarray(j2_correct, dtype=int)
    y = np.ones(len(c1), dtype=int)  # default: tie (1)
    y[(c1 == 1) & (c2 == 0)] = 0     # harm (0)
    y[(c1 == 0) & (c2 == 1)] = 2     # rescue (2)
    return y


def _normalized_positive_cost(cost_vec: np.ndarray) -> np.ndarray:
    """Return strictly positive cost normalized by mean cost."""
    c = np.maximum(np.asarray(cost_vec, dtype=np.float64), 1e-6)
    return c / (float(np.mean(c)) + 1e-12)


def _cost_normalize_signed_score(
    adv: np.ndarray, cost_vec: Optional[np.ndarray]
) -> np.ndarray:
    """Cost-adjust a signed advantage without inverting negative-advantage ordering.

    - For `adv >= 0`: divide by normalized cost (prefer cheaper rescues first).
    - For `adv < 0`: multiply by normalized cost (push expensive harms further below
      cheaper harms; avoids the bug where `(-0.2) / 10 > (-0.2) / 1`).
    """
    adv_arr = np.asarray(adv, dtype=np.float64)
    if cost_vec is None:
        return adv_arr
    norm_cost = _normalized_positive_cost(cost_vec)
    return np.where(adv_arr >= 0.0, adv_arr / norm_cost, adv_arr * norm_cost)


def _pad_probs_to_3(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Ensure predicted probability array always has 3 columns [harm, tie, rescue]."""
    out = np.zeros((probs.shape[0], 3), dtype=np.float64)
    for col_idx, cls in enumerate(classes):
        out[:, int(cls)] = probs[:, col_idx]
    return out


class BaseRouter(ABC):
    """Unified interface for all routers; higher score => escalate to Tier-2 first."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        j1_correct_train: np.ndarray,
        j2_correct_train: np.ndarray,
        j1_prob_train: Optional[np.ndarray] = None,
        j2_prob_train: Optional[np.ndarray] = None,
        y_true_train: Optional[np.ndarray] = None,
        cost_train: Optional[np.ndarray] = None,
        X_cal: Optional[np.ndarray] = None,
        j1_correct_cal: Optional[np.ndarray] = None,
        j2_correct_cal: Optional[np.ndarray] = None,
        j1_prob_cal: Optional[np.ndarray] = None,
        j1_logits_cal: Optional[np.ndarray] = None,
        y_true_cal: Optional[np.ndarray] = None,
    ) -> "BaseRouter":
        ...

    @abstractmethod
    def score(
        self,
        X: np.ndarray,
        j1_prob: Optional[np.ndarray] = None,
        j1_logits: Optional[np.ndarray] = None,
        cost_vec: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ...


# ---------------------------------------------------------------------------
# Unsupervised / Uncertainty / Conformal Baselines
# ---------------------------------------------------------------------------

class RandomRouter(BaseRouter):
    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(self, X_train, j1_correct_train, j2_correct_train, **kwargs) -> "RandomRouter":
        return self

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.random(len(X))


class RawConfidenceRouter(BaseRouter):
    """Escalate lowest raw Tier-1 confidence `1 - max(p, 1-p)` first."""

    name = "raw_confidence"

    def fit(self, X_train, j1_correct_train, j2_correct_train, **kwargs) -> "RawConfidenceRouter":
        return self

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        p = np.asarray(j1_prob, dtype=np.float64)
        conf = np.maximum(p, 1.0 - p)
        return 1.0 - conf


class EntropyRouter(BaseRouter):
    """Escalate highest binary predictive entropy first."""

    name = "entropy"

    def fit(self, X_train, j1_correct_train, j2_correct_train, **kwargs) -> "EntropyRouter":
        return self

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        p = np.clip(np.asarray(j1_prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


class MarginRouter(BaseRouter):
    """Escalate smallest distance `|p - 0.5|` first (score = 0.5 - |p - 0.5|)."""

    name = "margin"

    def fit(self, X_train, j1_correct_train, j2_correct_train, **kwargs) -> "MarginRouter":
        return self

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        p = np.asarray(j1_prob, dtype=np.float64)
        return 0.5 - np.abs(p - 0.5)


class CalibratedConfidenceRouter(BaseRouter):
    """Temperature-scaled Tier-1 confidence deferral (Guo et al., ICML 2017, arXiv:1706.04599)."""

    name = "calibrated_confidence"

    def __init__(self) -> None:
        self.scaler = TemperatureScaler()

    @staticmethod
    def _to_logits(j1_prob: Optional[np.ndarray], j1_logits: Optional[np.ndarray]) -> np.ndarray:
        if j1_logits is not None:
            return np.asarray(j1_logits, dtype=np.float64)
        p = np.clip(np.asarray(j1_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    def fit(
        self,
        X_train,
        j1_correct_train,
        j2_correct_train,
        j1_prob_cal=None,
        j1_logits_cal=None,
        y_true_cal=None,
        **kwargs,
    ) -> "CalibratedConfidenceRouter":
        if y_true_cal is not None and (j1_logits_cal is not None or j1_prob_cal is not None):
            logits = self._to_logits(j1_prob_cal, j1_logits_cal)
            self.scaler.fit(logits, y_true_cal)
        return self

    def score(self, X, j1_prob=None, j1_logits=None, cost_vec=None, **kwargs) -> np.ndarray:
        logits = self._to_logits(j1_prob, j1_logits)
        p_cal = self.scaler.transform(logits)
        return 1.0 - np.maximum(p_cal, 1.0 - p_cal)


class ConformalCascadeRouter(BaseRouter):
    """Split-conformal prediction-set deferral (Dou et al., 2026 style)."""

    name = "conformal_cascade"

    def __init__(self, alpha: float = 0.1) -> None:
        self.conformal = SplitConformalDeferral(alpha=alpha)

    def fit(
        self,
        X_train,
        j1_correct_train,
        j2_correct_train,
        j1_prob_cal=None,
        y_true_cal=None,
        **kwargs,
    ) -> "ConformalCascadeRouter":
        if j1_prob_cal is None or y_true_cal is None:
            raise ValueError("ConformalCascadeRouter requires j1_prob_cal and y_true_cal.")
        self.conformal.fit(j1_prob_cal, y_true_cal)
        return self

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        return self.conformal.deferral_score(j1_prob)


# ---------------------------------------------------------------------------
# One-Sided Learned Baselines (Rescue-Only Target)
# ---------------------------------------------------------------------------

class OneSidedRFRouter(BaseRouter):
    """Legacy-style one-sided Random Forest predicting `P(rescue)`."""

    name = "legacy_rf_onesided"

    def __init__(self, n_estimators: int = 200, max_depth: int = 6, seed: int = 42) -> None:
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=1
        )

    def fit(self, X_train, j1_correct_train, j2_correct_train, **kwargs) -> "OneSidedRFRouter":
        y = ((np.asarray(j1_correct_train) == 0) & (np.asarray(j2_correct_train) == 1)).astype(int)
        self.model.fit(X_train, y)
        return self

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        proba = self.model.predict_proba(X)
        if proba.shape[1] == 1:
            return np.zeros(len(X), dtype=np.float64) if self.model.classes_[0] == 0 else np.ones(len(X))
        return proba[:, 1]


class OneSidedGBDTRouter(BaseRouter):
    """Strong one-sided LightGBM baseline predicting `P(rescue)` (no harm modeling)."""

    name = "onesided_gbdt"

    def __init__(self, cost_aware: bool = False, seed: int = 42) -> None:
        self.cost_aware = cost_aware
        self.seed = seed
        self.model = None
        self.const_prob: Optional[float] = None

    def fit(self, X_train, j1_correct_train, j2_correct_train, **kwargs) -> "OneSidedGBDTRouter":
        import lightgbm as lgb

        y = ((np.asarray(j1_correct_train) == 0) & (np.asarray(j2_correct_train) == 1)).astype(int)
        if len(np.unique(y)) < 2:
            self.const_prob = float(np.mean(y))
            self.model = None
            return self
        self.const_prob = None
        self.model = lgb.LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(X_train, y)
        return self

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        if self.model is None:
            p = np.full(len(X), self.const_prob or 0.0, dtype=np.float64)
        else:
            p = self.model.predict_proba(X)[:, 1]
        if self.cost_aware and cost_vec is not None:
            return p / np.maximum(np.asarray(cost_vec, dtype=np.float64), 1e-6)
        return p


# ---------------------------------------------------------------------------
# Faithful 2023-2025 Prior-Art Learned Deferral & Cascade Routing Baselines
# ---------------------------------------------------------------------------

class JitkrittumDiff01Router(BaseRouter):
    """Post-hoc Diff-01 cascade deferral (Jitkrittum et al., NeurIPS 2023, arXiv:2307.02764).

    Direct MSE regression onto scalar target:
        z(x) = 1[y == h^(2)(x)] - 1[y == h^(1)(x)] in {-1, 0, +1}.
    Note: Original paper uses unnormalized scalar score (cost_aware=False);
    we expose cost_aware=True as an optional apples-to-apples ablation.
    """

    name = "jitkrittum_diff01"

    def __init__(self, backbone: str = "lgbm", cost_aware: bool = False, seed: int = 42) -> None:
        if backbone not in ("lgbm", "ridge"):
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.backbone = backbone
        self.cost_aware = cost_aware
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = None
        self._const_val: Optional[float] = None

    def fit(self, X_train, j1_correct_train, j2_correct_train, **kwargs) -> "JitkrittumDiff01Router":
        z = np.asarray(j2_correct_train, dtype=np.float64) - np.asarray(j1_correct_train, dtype=np.float64)
        if np.allclose(z, z[0]):
            self._const_val = float(z[0])
            self.model = None
            return self
        self._const_val = None
        if self.backbone == "ridge":
            from sklearn.linear_model import Ridge

            Xs = self.scaler.fit_transform(X_train)
            self.model = Ridge(alpha=1.0, random_state=self.seed)
            self.model.fit(Xs, z)
        else:
            import lightgbm as lgb

            self.model = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=150,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.05,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=self.seed,
                n_jobs=1,
                verbose=-1,
            )
            self.model.fit(X_train, z)
        return self

    def predict_advantage(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.full(len(X), self._const_val or 0.0, dtype=np.float64)
        if self.backbone == "ridge":
            return np.asarray(self.model.predict(self.scaler.transform(X)), dtype=np.float64)
        return np.asarray(self.model.predict(X), dtype=np.float64)

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        z_hat = self.predict_advantage(X)
        if self.cost_aware and cost_vec is not None:
            return _cost_normalize_signed_score(z_hat, cost_vec)
        return z_hat


class JitkrittumDiffProbRouter(BaseRouter):
    """Post-hoc Diff-Prob cascade deferral (Jitkrittum et al., NeurIPS 2023, arXiv:2307.02764).

    Direct L1/MAE regression onto the continuous true-label probability gap:
        z(x) = p^(2)_y(x) - p^(1)_y(x) in [-1, 1].
    Falls back to (c2 - c1) only if `j2_prob_train` or `y_true_train` is unavailable.
    """

    name = "jitkrittum_diffprob"

    def __init__(self, cost_aware: bool = False, seed: int = 42) -> None:
        self.cost_aware = cost_aware
        self.seed = seed
        self.model = None
        self._const_val: Optional[float] = None

    @staticmethod
    def _true_class_prob(prob_pos: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        p = np.asarray(prob_pos, dtype=np.float64)
        y = np.asarray(y_true, dtype=int)
        return np.where(y == 1, p, 1.0 - p)

    def fit(
        self,
        X_train,
        j1_correct_train,
        j2_correct_train,
        j1_prob_train=None,
        j2_prob_train=None,
        y_true_train=None,
        **kwargs,
    ) -> "JitkrittumDiffProbRouter":
        import lightgbm as lgb

        if j1_prob_train is not None and j2_prob_train is not None and y_true_train is not None:
            p1_y = self._true_class_prob(j1_prob_train, y_true_train)
            p2_y = self._true_class_prob(j2_prob_train, y_true_train)
            z = p2_y - p1_y
        else:
            z = np.asarray(j2_correct_train, dtype=np.float64) - np.asarray(j1_correct_train, dtype=np.float64)

        if np.allclose(z, z[0]):
            self._const_val = float(z[0])
            self.model = None
            return self
        self._const_val = None
        self.model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=150,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(X_train, z)
        return self

    def predict_advantage(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.full(len(X), self._const_val or 0.0, dtype=np.float64)
        return np.asarray(self.model.predict(X), dtype=np.float64)

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        z_hat = self.predict_advantage(X)
        if self.cost_aware and cost_vec is not None:
            return _cost_normalize_signed_score(z_hat, cost_vec)
        return z_hat


class CascadeRoutingRouter(BaseRouter):
    """Unified Cascade Routing (Dekoninck, Baader, & Vechev, ICML 2025, arXiv:2410.10347).

    Trains two INDEPENDENT calibrated correctness quality estimators:
        q1_hat(x) = P(J1 correct | x),  q2_hat(x) = P(J2 correct | x)
    (each temperature-calibrated on `cal`), and escalates by marginal quality
    gain per unit cost:
        s_CR(x) = (q2_hat(x) - q1_hat(x)) / c(x)
    (with sign-safe handling when `q2_hat - q1_hat < 0`).
    """

    name = "cascade_routing"

    def __init__(self, cost_aware: bool = True, seed: int = 42) -> None:
        self.cost_aware = cost_aware
        self.seed = seed
        self.q1_model = None
        self.q2_model = None
        self.q1_const: Optional[float] = None
        self.q2_const: Optional[float] = None
        self.q1_temp = TemperatureScaler()
        self.q2_temp = TemperatureScaler()
        self._has_cal1 = False
        self._has_cal2 = False

    def _make_lgb(self, offset: int):
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.seed + offset,
            n_jobs=1,
            verbose=-1,
        )

    def fit(
        self,
        X_train,
        j1_correct_train,
        j2_correct_train,
        X_cal=None,
        j1_correct_cal=None,
        j2_correct_cal=None,
        **kwargs,
    ) -> "CascadeRoutingRouter":
        c1 = np.asarray(j1_correct_train, dtype=int)
        c2 = np.asarray(j2_correct_train, dtype=int)

        if len(np.unique(c1)) < 2:
            self.q1_model = None
            self.q1_const = float(np.mean(c1))
        else:
            self.q1_const = None
            self.q1_model = self._make_lgb(0).fit(X_train, c1)

        if len(np.unique(c2)) < 2:
            self.q2_model = None
            self.q2_const = float(np.mean(c2))
        else:
            self.q2_const = None
            self.q2_model = self._make_lgb(101).fit(X_train, c2)

        self._has_cal1 = False
        self._has_cal2 = False
        if X_cal is not None and len(X_cal) >= 10:
            if self.q1_model is not None and j1_correct_cal is not None:
                l1 = self.q1_model.predict(X_cal, raw_score=True)
                self.q1_temp.fit(np.asarray(l1, dtype=np.float64), np.asarray(j1_correct_cal, dtype=int))
                self._has_cal1 = True
            if self.q2_model is not None and j2_correct_cal is not None:
                l2 = self.q2_model.predict(X_cal, raw_score=True)
                self.q2_temp.fit(np.asarray(l2, dtype=np.float64), np.asarray(j2_correct_cal, dtype=int))
                self._has_cal2 = True
        return self

    def predict_quality_estimates(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.q1_model is None:
            q1 = np.full(len(X), self.q1_const or 0.5, dtype=np.float64)
        else:
            l1 = np.asarray(self.q1_model.predict(X, raw_score=True), dtype=np.float64)
            q1 = self.q1_temp.transform(l1) if self._has_cal1 else 1.0 / (1.0 + np.exp(-l1))

        if self.q2_model is None:
            q2 = np.full(len(X), self.q2_const or 0.5, dtype=np.float64)
        else:
            l2 = np.asarray(self.q2_model.predict(X, raw_score=True), dtype=np.float64)
            q2 = self.q2_temp.transform(l2) if self._has_cal2 else 1.0 / (1.0 + np.exp(-l2))
        return q1, q2

    def predict_route(
        self, X: np.ndarray, cost_vec: Optional[np.ndarray] = None, lam: float = 0.0
    ) -> np.ndarray:
        q1, q2 = self.predict_quality_estimates(X)
        gain = q2 - q1
        if self.cost_aware and cost_vec is not None:
            return gain > (float(lam) * _normalized_positive_cost(cost_vec))
        return gain > float(lam)

    def score(self, X, j1_prob=None, cost_vec=None, **kwargs) -> np.ndarray:
        q1, q2 = self.predict_quality_estimates(X)
        gain = q2 - q1
        if self.cost_aware and cost_vec is not None:
            return _cost_normalize_signed_score(gain, cost_vec)
        return gain


# ---------------------------------------------------------------------------
# Proposed Method: SADR (Signed-Advantage Deferral Routing)
# ---------------------------------------------------------------------------

class SADRLinearRouter(BaseRouter):
    """Interpretable L2 multinomial logistic SADR router + cal temperature scaling."""

    name = "sadr_linear"

    def __init__(
        self,
        c: float = 0.5,
        cost_aware: bool = True,
        harm_weight: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.c = c
        self.cost_aware = cost_aware
        self.harm_weight = float(harm_weight)
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            C=c, max_iter=1000, random_state=seed
        )
        self.temp_scaler = TemperatureScaler()
        self.classes_: np.ndarray = np.array([0, 1, 2])
        self._has_cal = False
        self._const_adv: Optional[float] = None

    def _raw_logits3(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        raw = self.model.decision_function(Xs)
        if raw.ndim == 1:
            # Binary degenerate case
            raw = np.stack([-raw, raw], axis=1)
        out = np.full((len(X), 3), -12.0, dtype=np.float64)
        for col_idx, cls in enumerate(self.classes_):
            out[:, int(cls)] = raw[:, col_idx]
        return out

    def fit(
        self,
        X_train,
        j1_correct_train,
        j2_correct_train,
        X_cal=None,
        j1_correct_cal=None,
        j2_correct_cal=None,
        **kwargs,
    ) -> "SADRLinearRouter":
        y_tr = compute_ternary_targets(j1_correct_train, j2_correct_train)
        unique_cls = np.unique(y_tr)
        self.classes_ = unique_cls.copy()
        self._has_cal = False
        if len(unique_cls) < 2:
            self.scaler.fit(X_train)
            self._const_adv = float(np.mean(y_tr == 2) - np.mean(y_tr == 0))
            return self
        self._const_adv = None
        Xs = self.scaler.fit_transform(X_train)
        self.model.fit(Xs, y_tr)
        self.classes_ = self.model.classes_.copy()
        if X_cal is not None and j1_correct_cal is not None and j2_correct_cal is not None:
            y_cal = compute_ternary_targets(j1_correct_cal, j2_correct_cal)
            if len(y_cal) >= 10:
                cal_logits = self._raw_logits3(X_cal)
                self.temp_scaler.fit(cal_logits, y_cal)
                self._has_cal = True
        return self

    def predict_ternary_probs(self, X: np.ndarray) -> np.ndarray:
        if self._const_adv is not None:
            out = np.zeros((len(X), 3), dtype=np.float64)
            out[:, int(self.classes_[0])] = 1.0
            return out
        logits = self._raw_logits3(X)
        if self._has_cal:
            return self.temp_scaler.transform(logits)
        return softmax(logits, axis=1)

    def predict_advantage(self, X: np.ndarray, harm_weight: Optional[float] = None) -> np.ndarray:
        beta = self.harm_weight if harm_weight is None else float(harm_weight)
        if self._const_adv is not None:
            p_res = 1.0 if int(self.classes_[0]) == 2 else 0.0
            p_hrm = 1.0 if int(self.classes_[0]) == 0 else 0.0
            return np.full(len(X), p_res - beta * p_hrm, dtype=np.float64)
        p = self.predict_ternary_probs(X)
        return p[:, 2] - beta * p[:, 0]

    def predict_route(
        self,
        X: np.ndarray,
        cost_vec: Optional[np.ndarray] = None,
        lam: float = 0.0,
        harm_weight: Optional[float] = None,
    ) -> np.ndarray:
        """Threshold decision rule: escalate iff `p_rescue - beta * p_harm > lam * norm_cost`."""
        adv = self.predict_advantage(X, harm_weight=harm_weight)
        if self.cost_aware and cost_vec is not None:
            return adv > (float(lam) * _normalized_positive_cost(cost_vec))
        return adv > float(lam)

    def score(
        self,
        X,
        j1_prob=None,
        cost_vec=None,
        harm_weight: Optional[float] = None,
        **kwargs,
    ) -> np.ndarray:
        adv = self.predict_advantage(X, harm_weight=harm_weight)
        if self.cost_aware and cost_vec is not None:
            return _cost_normalize_signed_score(adv, cost_vec)
        return adv


class SADRGBDTRouter(BaseRouter):
    """Regularized shallow LightGBM ternary SADR router + cal temperature scaling."""

    name = "sadr_gbdt"

    def __init__(
        self,
        cost_aware: bool = True,
        harm_weight: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.cost_aware = cost_aware
        self.harm_weight = float(harm_weight)
        self.seed = seed
        self.model = None
        self.temp_scaler = TemperatureScaler()
        self.classes_: np.ndarray = np.array([0, 1, 2])
        self._has_cal = False
        self._const_adv: float = 0.0

    def _raw_logits3(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict(X, raw_score=True)
        if raw.ndim == 1:
            raw = np.stack([-raw, raw], axis=1)
        out = np.full((len(X), 3), -12.0, dtype=np.float64)
        for col_idx, cls in enumerate(self.classes_):
            out[:, int(cls)] = raw[:, col_idx]
        return out

    def fit(
        self,
        X_train,
        j1_correct_train,
        j2_correct_train,
        X_cal=None,
        j1_correct_cal=None,
        j2_correct_cal=None,
        **kwargs,
    ) -> "SADRGBDTRouter":
        import lightgbm as lgb

        y_tr = compute_ternary_targets(j1_correct_train, j2_correct_train)
        unique_cls = np.unique(y_tr)
        self.classes_ = unique_cls
        if len(unique_cls) < 2:
            self.model = None
            self._const_adv = float(np.mean(y_tr == 2) - np.mean(y_tr == 0))
            return self

        self.model = lgb.LGBMClassifier(
            n_estimators=180,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(X_train, y_tr)
        self._has_cal = False
        if X_cal is not None and j1_correct_cal is not None and j2_correct_cal is not None:
            y_cal = compute_ternary_targets(j1_correct_cal, j2_correct_cal)
            if len(y_cal) >= 10:
                cal_logits = self._raw_logits3(X_cal)
                self.temp_scaler.fit(cal_logits, y_cal)
                self._has_cal = True
        return self

    def predict_ternary_probs(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            out = np.zeros((len(X), 3), dtype=np.float64)
            out[:, int(self.classes_[0])] = 1.0
            return out
        logits = self._raw_logits3(X)
        if self._has_cal:
            return self.temp_scaler.transform(logits)
        return softmax(logits, axis=1)

    def predict_advantage(self, X: np.ndarray, harm_weight: Optional[float] = None) -> np.ndarray:
        beta = self.harm_weight if harm_weight is None else float(harm_weight)
        if self.model is None:
            p_res = 1.0 if int(self.classes_[0]) == 2 else 0.0
            p_hrm = 1.0 if int(self.classes_[0]) == 0 else 0.0
            return np.full(len(X), p_res - beta * p_hrm, dtype=np.float64)
        p = self.predict_ternary_probs(X)
        return p[:, 2] - beta * p[:, 0]

    def predict_route(
        self,
        X: np.ndarray,
        cost_vec: Optional[np.ndarray] = None,
        lam: float = 0.0,
        harm_weight: Optional[float] = None,
    ) -> np.ndarray:
        """Threshold decision rule: escalate iff `p_rescue - beta * p_harm > lam * norm_cost`."""
        adv = self.predict_advantage(X, harm_weight=harm_weight)
        if self.cost_aware and cost_vec is not None:
            return adv > (float(lam) * _normalized_positive_cost(cost_vec))
        return adv > float(lam)

    def score(
        self,
        X,
        j1_prob=None,
        cost_vec=None,
        harm_weight: Optional[float] = None,
        **kwargs,
    ) -> np.ndarray:
        adv = self.predict_advantage(X, harm_weight=harm_weight)
        if self.cost_aware and cost_vec is not None:
            return _cost_normalize_signed_score(adv, cost_vec)
        return adv


class _ResidualMLP(nn.Module):
    """Lightweight tabular Residual MLP outputting 3 ternary deferral logits."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden_dim, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.act(h + self.block1(h))
        return self.head(h)


class SADRNeuralEnsembleRouter(BaseRouter):
    """Lightweight 5-member PyTorch Residual MLP Deep Ensemble for SADR.

    Jointly optimizes ternary cross-entropy + signed-advantage MSE (Brier-aligned
    directly to the Bayes deferral objective `Delta = p_rescue - p_harm`).
    At inference outputs:
      - ensemble mean signed advantage `Delta_mean(x)`
      - epistemic uncertainty `Delta_std(x)` across ensemble members
      - priority score `(Delta_mean(x) + gamma * Delta_std(x)) / c(x)`
    """

    name = "sadr_neural_ens"

    def __init__(
        self,
        n_members: int = 5,
        hidden_dim: int = 64,
        dropout: float = 0.25,
        epochs: int = 80,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        brier_weight: float = 0.5,
        epistemic_gamma: float = 0.0,
        harm_weight: float = 1.0,
        cost_aware: bool = True,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.n_members = n_members
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.brier_weight = brier_weight
        self.epistemic_gamma = epistemic_gamma
        self.harm_weight = float(harm_weight)
        self.cost_aware = cost_aware
        self.batch_size = batch_size
        self.seed = seed

        self.scaler = StandardScaler()
        self.members: List[_ResidualMLP] = []
        self.temp_scaler = TemperatureScaler()
        self._has_cal = False

    def _fit_one_member(
        self,
        X_tr_t: torch.Tensor,
        y_tr_t: torch.Tensor,
        adv_tr_t: torch.Tensor,
        X_val_t: Optional[torch.Tensor],
        y_val_t: Optional[torch.Tensor],
        adv_val_t: Optional[torch.Tensor],
        member_seed: int,
    ) -> _ResidualMLP:
        torch.set_num_threads(1)
        torch.manual_seed(member_seed)
        np_rng = np.random.default_rng(member_seed)

        model = _ResidualMLP(X_tr_t.shape[1], self.hidden_dim, self.dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        ce_loss_fn = nn.CrossEntropyLoss()

        n = X_tr_t.shape[0]
        best_val = float("inf")
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience = 12
        bad = 0

        for _ in range(self.epochs):
            model.train()
            perm = np_rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = X_tr_t[idx]
                yb = y_tr_t[idx]
                ab = adv_tr_t[idx]

                opt.zero_grad()
                logits = model(xb)
                loss_ce = ce_loss_fn(logits, yb)
                probs = torch.softmax(logits, dim=-1)
                adv_pred = probs[:, 2] - probs[:, 0]
                loss_adv = torch.mean((adv_pred - ab) ** 2)
                loss = loss_ce + self.brier_weight * loss_adv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            if X_val_t is not None and y_val_t is not None and adv_val_t is not None:
                model.eval()
                with torch.no_grad():
                    v_logits = model(X_val_t)
                    v_ce = ce_loss_fn(v_logits, y_val_t)
                    v_probs = torch.softmax(v_logits, dim=-1)
                    v_adv = v_probs[:, 2] - v_probs[:, 0]
                    v_loss = float((v_ce + self.brier_weight * torch.mean((v_adv - adv_val_t) ** 2)).item())
                if v_loss < best_val - 1e-5:
                    best_val = v_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            else:
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        return model

    def fit(
        self,
        X_train,
        j1_correct_train,
        j2_correct_train,
        X_cal=None,
        j1_correct_cal=None,
        j2_correct_cal=None,
        **kwargs,
    ) -> "SADRNeuralEnsembleRouter":
        y_tr = compute_ternary_targets(j1_correct_train, j2_correct_train)
        adv_tr = (np.asarray(j2_correct_train, dtype=np.float32) - np.asarray(j1_correct_train, dtype=np.float32))
        Xs = np.clip(self.scaler.fit_transform(X_train), -8.0, 8.0)

        # Carve an internal 15% early-stopping split from train if no cal split given
        X_tr_t = torch.tensor(Xs, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long)
        adv_tr_t = torch.tensor(adv_tr, dtype=torch.float32)

        X_es_t = y_es_t = adv_es_t = None
        if X_cal is not None and j1_correct_cal is not None and j2_correct_cal is not None and len(X_cal) >= 16:
            # Use cal split only for temperature scaling AFTER training; do internal ES on train
            rng = np.random.default_rng(self.seed)
            n = len(Xs)
            val_n = max(16, int(0.15 * n))
            if n - val_n >= 32:
                perm = rng.permutation(n)
                es_idx, tr_idx = perm[:val_n], perm[val_n:]
                X_es_t = X_tr_t[es_idx]
                y_es_t = y_tr_t[es_idx]
                adv_es_t = adv_tr_t[es_idx]
                X_tr_t = X_tr_t[tr_idx]
                y_tr_t = y_tr_t[tr_idx]
                adv_tr_t = adv_tr_t[tr_idx]

        self.members = [
            self._fit_one_member(X_tr_t, y_tr_t, adv_tr_t, X_es_t, y_es_t, adv_es_t, self.seed + m * 17)
            for m in range(self.n_members)
        ]

        self._has_cal = False
        if X_cal is not None and j1_correct_cal is not None and j2_correct_cal is not None and len(X_cal) >= 10:
            y_cal = compute_ternary_targets(j1_correct_cal, j2_correct_cal)
            cal_logits = self._member_logits(X_cal).mean(axis=0)
            self.temp_scaler.fit(cal_logits, y_cal)
            self._has_cal = True
        return self

    def _member_logits(self, X: np.ndarray) -> np.ndarray:
        Xs = np.clip(self.scaler.transform(X), -8.0, 8.0)
        xt = torch.tensor(Xs, dtype=torch.float32)
        all_l = []
        with torch.no_grad():
            for m in self.members:
                all_l.append(m(xt).cpu().numpy())
        return np.stack(all_l, axis=0)  # (M, N, 3)

    def predict_ternary_probs_and_std(
        self, X: np.ndarray, harm_weight: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean_probs (N,3), mean_adv (N,), epistemic_adv_std (N,)).

        Temperature `T` is fit on the ensemble mean logits, so `mean_probs` and
        `mean_adv = p_rescue - beta * p_harm` are computed directly from
        `softmax(mean_logits / T)` for exact calibration consistency, while epistemic
        `adv_std` measures dispersion across temperature-scaled ensemble members.
        """
        beta = self.harm_weight if harm_weight is None else float(harm_weight)
        m_logits = self._member_logits(X)
        t = self.temp_scaler.temperature if self._has_cal else 1.0
        mean_logits = m_logits.mean(axis=0)
        mean_probs = softmax(mean_logits / t, axis=-1)
        mean_adv = mean_probs[:, 2] - beta * mean_probs[:, 0]
        m_probs = softmax(m_logits / t, axis=-1)  # (M, N, 3)
        m_adv = m_probs[:, :, 2] - beta * m_probs[:, :, 0]  # (M, N)
        return mean_probs, mean_adv, m_adv.std(axis=0)

    def predict_ternary_probs(self, X: np.ndarray) -> np.ndarray:
        return self.predict_ternary_probs_and_std(X)[0]

    def predict_route(
        self,
        X: np.ndarray,
        cost_vec: Optional[np.ndarray] = None,
        lam: float = 0.0,
        harm_weight: Optional[float] = None,
    ) -> np.ndarray:
        """Threshold decision rule: escalate iff `adv_beta + gamma * std > lam * norm_cost`."""
        _, adv_mean, adv_std = self.predict_ternary_probs_and_std(X, harm_weight=harm_weight)
        s = adv_mean + self.epistemic_gamma * adv_std
        if self.cost_aware and cost_vec is not None:
            return s > (float(lam) * _normalized_positive_cost(cost_vec))
        return s > float(lam)

    def score(
        self,
        X,
        j1_prob=None,
        cost_vec=None,
        harm_weight: Optional[float] = None,
        **kwargs,
    ) -> np.ndarray:
        _, adv_mean, adv_std = self.predict_ternary_probs_and_std(X, harm_weight=harm_weight)
        s = adv_mean + self.epistemic_gamma * adv_std
        if self.cost_aware and cost_vec is not None:
            return _cost_normalize_signed_score(s, cost_vec)
        return s
