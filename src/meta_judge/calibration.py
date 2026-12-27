"""Post-hoc calibration, conformal deferral, and finite-sample risk control."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from scipy.stats import beta as beta_dist

from meta_judge.metrics import balanced_accuracy


class TemperatureScaler:
    """Post-hoc temperature scaling via NLL minimization on a held-out calibration set.

    Supports both binary log-odds (shape `(n,)`) and multiclass logits (shape `(n, K)`).
    """

    def __init__(self, min_temp: float = 0.05, max_temp: float = 20.0) -> None:
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.temperature: float = 1.0
        self.is_binary: bool = False

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        logits = np.asarray(logits, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=int)

        if logits.ndim == 1:
            self.is_binary = True

            def nll(log_t: np.ndarray) -> float:
                t = float(np.exp(log_t[0]))
                scaled = logits / t
                # Numerically stable binary cross-entropy with logits
                loss = np.maximum(scaled, 0.0) - scaled * y_true + np.log1p(np.exp(-np.abs(scaled)))
                return float(np.mean(loss))
        else:
            self.is_binary = False

            def nll(log_t: np.ndarray) -> float:
                t = float(np.exp(log_t[0]))
                log_p = log_softmax(logits / t, axis=1)
                return float(-np.mean(log_p[np.arange(len(y_true)), y_true]))

        res = minimize(
            nll,
            x0=np.array([0.0]),
            method="L-BFGS-B",
            bounds=[(np.log(self.min_temp), np.log(self.max_temp))],
        )
        self.temperature = float(np.exp(res.x[0]))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        scaled = logits / self.temperature
        if self.is_binary or scaled.ndim == 1:
            return expit(scaled)
        return softmax(scaled, axis=1)

    def fit_transform(self, logits: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        return self.fit(logits, y_true).transform(logits)


class OptimalThresholdCalibrator:
    """Tune binary decision threshold on a held-out calibration split."""

    def __init__(self, objective: str = "balanced_accuracy") -> None:
        if objective not in ("balanced_accuracy", "accuracy"):
            raise ValueError(f"Unsupported objective: {objective}")
        self.objective = objective
        self.threshold: float = 0.5

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "OptimalThresholdCalibrator":
        probs = np.asarray(probs, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=int)
        grid = np.linspace(0.05, 0.95, 181)
        best_thr = 0.5
        best_val = -1.0
        for thr in grid:
            pred = (probs >= thr).astype(int)
            if self.objective == "balanced_accuracy":
                val = balanced_accuracy(y_true, pred)
            else:
                val = float(np.mean(pred == y_true))
            # Prefer threshold closest to 0.5 on ties
            if val > best_val + 1e-12 or (
                abs(val - best_val) <= 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5)
            ):
                best_val = val
                best_thr = float(thr)
        self.threshold = best_thr
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return (np.asarray(probs, dtype=np.float64) >= self.threshold).astype(int)


class SplitConformalDeferral:
    """Split-conformal prediction-set deferral for binary or multiclass judges.

    Uses standard nonconformity score s(x, y) = 1 - p_y(x). A sample is accepted
    when its conformal prediction set has size 1, and deferred/escalated when
    |C_alpha(x)| != 1 (either ambiguous {0, 1} or empty {}).

    Also exposes a continuous deferral score (second-largest conformal p-value
    or inverse margin relative to conformal quantile) for budget sweeps.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = float(alpha)
        self.q_hat: float = 1.0
        self.cal_scores: Optional[np.ndarray] = None

    @staticmethod
    def _ensure_2d_probs(probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype=np.float64)
        if probs.ndim == 1:
            p1 = np.clip(probs, 0.0, 1.0)
            return np.stack([1.0 - p1, p1], axis=1)
        return probs

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "SplitConformalDeferral":
        p = self._ensure_2d_probs(probs)
        y = np.asarray(y_true, dtype=int)
        n = len(y)
        scores = 1.0 - p[np.arange(n), y]
        self.cal_scores = np.sort(scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(self.cal_scores, q_level, method="higher"))
        return self

    def conformal_pvalues(self, probs: np.ndarray) -> np.ndarray:
        """Compute smoothed conformal p-value for every class label."""
        if self.cal_scores is None:
            raise RuntimeError("SplitConformalDeferral must be fit before calling conformal_pvalues.")
        p = self._ensure_2d_probs(probs)
        n = len(self.cal_scores)
        nonconf = 1.0 - p  # (m, K)
        # Count calibration scores >= test nonconformity score
        idx = np.searchsorted(self.cal_scores, nonconf, side="left")
        ge_count = n - idx
        return (ge_count + 1.0) / (n + 1.0)

    def prediction_sets(self, probs: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        """Return boolean mask of shape `(m, K)` indicating class membership in C_alpha(x).

        Guarantees exact finite-sample marginal coverage P(y in C_alpha(x)) >= 1 - alpha
        under exchangeability using the split-conformal quantile q_hat (or p-values when
        `alpha` differs from `self.alpha`).
        """
        p = self._ensure_2d_probs(probs)
        if alpha is None or abs(float(alpha) - self.alpha) <= 1e-15:
            return (1.0 - p) <= self.q_hat + 1e-15
        pvals = self.conformal_pvalues(p)
        return pvals > float(alpha)

    def should_defer(self, probs: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        """Defer whenever |C_alpha(x)| != 1 (ambiguous or empty set)."""
        sets = self.prediction_sets(probs, alpha=alpha)
        return np.sum(sets, axis=1) != 1

    def deferral_score(self, probs: np.ndarray) -> np.ndarray:
        """Continuous uncertainty score: second-largest conformal p-value.

        Higher score means the runner-up class is more plausible under conformal
        calibration, so samples are deferred first under tight budgets. Ties in
        discrete conformal p-values (e.g., in sparse tails) are broken smoothly
        by the runner-up probability.
        """
        p = self._ensure_2d_probs(probs)
        pvals = self.conformal_pvalues(p)
        sorted_pvals = np.sort(pvals, axis=1)
        sorted_probs = np.sort(p, axis=1)
        return sorted_pvals[:, -2] + 1e-3 * sorted_probs[:, -2]


class RiskControlledBudgetCalibrator:
    """Clopper-Pearson finite-sample upper confidence bound on error/harm rate."""

    def __init__(self, delta: float = 0.05) -> None:
        self.delta = float(delta)

    def clopper_pearson_ucb(self, k_errors: int, n_total: int) -> float:
        """One-sided exact upper bound on Binomial error rate at confidence 1 - delta."""
        if n_total <= 0:
            return 1.0
        if k_errors >= n_total:
            return 1.0
        return float(beta_dist.ppf(1.0 - self.delta, k_errors + 1, n_total - k_errors))

    def select_threshold_for_risk(
        self,
        scores: np.ndarray,
        losses: np.ndarray,
        max_risk: float,
    ) -> Tuple[float, Dict[str, float]]:
        """Learn-then-Test style threshold selection (descending score => accept/defer)."""
        scores = np.asarray(scores, dtype=np.float64)
        losses = np.asarray(losses, dtype=int)
        order = np.argsort(-scores)
        s_sorted = scores[order]
        l_sorted = losses[order]

        best_thr = float("inf")
        best_stats = {"coverage": 0.0, "emp_risk": 0.0, "ucb_risk": 1.0, "n_selected": 0}
        # Bonferroni over unique candidate prefix lengths (coarse grid for power)
        n = len(scores)
        step = max(1, n // 50)
        candidates = list(range(step, n + 1, step))
        if candidates[-1] != n:
            candidates.append(n)
        adj_delta = self.delta / len(candidates)

        for k in candidates:
            errs = int(np.sum(l_sorted[:k]))
            ucb = 1.0 if errs >= k else float(beta_dist.ppf(1.0 - adj_delta, errs + 1, k - errs))
            if ucb <= max_risk:
                best_thr = float(s_sorted[k - 1])
                best_stats = {
                    "coverage": float(k / n),
                    "emp_risk": float(errs / k),
                    "ucb_risk": ucb,
                    "n_selected": int(k),
                }
        return best_thr, best_stats


class TrustOrEscalateCalibrator:
    """Exact Fixed-Sequence Testing cascade calibrator (Jung, Brahman, & Choi, ICLR 2025).

    Reference: "Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement",
    arXiv:2407.18370 (Algorithm 1 & Algorithm 2).

    Given a target risk tolerance `alpha` (maximum allowable error rate, so guaranteed
    agreement >= 1 - alpha) and statistical error tolerance `delta`, scans confidence
    thresholds strictly in descending order using exact one-sided Clopper-Pearson UCBs:

        R^+(lam) = Beta^{-1}(1 - delta / |M|; k(lam) + 1, n(lam) - k(lam))

    Stops at the FIRST threshold where R^+(lam) > alpha, returning
    lam_hat = inf{lam : R^+(lam') <= alpha for all lam' >= lam}.
    """

    def __init__(self, alpha: float = 0.2, delta: float = 0.05) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.thresholds: list[float] = []

    @staticmethod
    def _clopper_pearson_upper(k_errors: int, n_total: int, delta_stage: float) -> float:
        if n_total <= 0 or k_errors >= n_total:
            return 1.0
        return float(beta_dist.ppf(1.0 - delta_stage, k_errors + 1, n_total - k_errors))

    def calibrate_single(
        self,
        confidences: np.ndarray,
        errors: np.ndarray,
        n_stages: int = 1,
        grid: Optional[np.ndarray] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Calibrate a single stage threshold via Fixed-Sequence Clopper-Pearson testing."""
        c = np.asarray(confidences, dtype=np.float64)
        e = np.asarray(errors, dtype=int)
        if len(c) == 0:
            return float("inf"), {"coverage": 0.0, "emp_risk": 0.0, "ucb_risk": 1.0, "n_selected": 0}

        delta_stage = self.delta / max(1, int(n_stages))
        if grid is None:
            # Start Fixed-Sequence Testing at the largest threshold with mathematically
            # sufficient sample size to certify risk <= alpha at 0 errors:
            # 1 - delta_stage**(1/n) <= alpha  <=>  n >= ceil(log(delta_stage) / log(1 - alpha))
            n_min = int(np.ceil(np.log(delta_stage) / np.log(1.0 - self.alpha)))
            sorted_c = np.sort(c)[::-1]
            if len(sorted_c) < n_min:
                return float("inf"), {"coverage": 0.0, "emp_risk": 0.0, "ucb_risk": 1.0, "n_selected": 0}
            top_valid_lam = float(sorted_c[n_min - 1])
            uniq = np.unique(c)
            candidates = np.sort(uniq[uniq <= top_valid_lam])[::-1]
        else:
            candidates = np.sort(np.asarray(grid, dtype=np.float64))[::-1]

        best_thr = float("inf")
        best_stats = {"coverage": 0.0, "emp_risk": 0.0, "ucb_risk": 1.0, "n_selected": 0}
        for lam in candidates:
            mask = c >= lam
            n_sel = int(np.sum(mask))
            if n_sel == 0:
                continue
            k_err = int(np.sum(e[mask]))
            ucb = self._clopper_pearson_upper(k_err, n_sel, delta_stage)
            if ucb <= self.alpha:
                best_thr = float(lam)
                best_stats = {
                    "coverage": float(n_sel / len(c)),
                    "emp_risk": float(k_err / n_sel),
                    "ucb_risk": ucb,
                    "n_selected": n_sel,
                }
            else:
                # Fixed-Sequence Testing: stop immediately at the first rejection
                break
        return best_thr, best_stats

    def calibrate_cascade(
        self,
        stage_confidences: Sequence[np.ndarray],
        stage_errors: Sequence[np.ndarray],
    ) -> Tuple[list[float], list[Dict[str, float]]]:
        """Algorithm 2: sequential multi-stage calibration with delta / |M| union bound."""
        n_stages = len(stage_confidences)
        if n_stages != len(stage_errors) or n_stages == 0:
            raise ValueError("stage_confidences and stage_errors must be non-empty and equal length.")

        n = len(stage_confidences[0])
        remaining = np.ones(n, dtype=bool)
        thresholds: list[float] = []
        stats_list: list[Dict[str, float]] = []

        for i in range(n_stages):
            c_rem = np.asarray(stage_confidences[i], dtype=np.float64)[remaining]
            e_rem = np.asarray(stage_errors[i], dtype=int)[remaining]
            lam_i, st_i = self.calibrate_single(c_rem, e_rem, n_stages=n_stages)
            thresholds.append(lam_i)
            st_i["stage"] = float(i)
            st_i["remaining_in"] = float(np.sum(remaining))
            stats_list.append(st_i)
            # Filter out instances accepted confidently by stage i
            accepted = remaining & (np.asarray(stage_confidences[i], dtype=np.float64) >= lam_i)
            remaining = remaining & (~accepted)

        self.thresholds = thresholds
        return thresholds, stats_list

    def decide_cascade(self, stage_confidences: Sequence[np.ndarray]) -> np.ndarray:
        """Algorithm 1: return chosen stage index per sample (-1 if all stages abstain)."""
        if not self.thresholds:
            raise RuntimeError("Call calibrate_cascade before decide_cascade.")
        n = len(stage_confidences[0])
        chosen = np.full(n, -1, dtype=int)
        for i, lam_i in enumerate(self.thresholds):
            c_i = np.asarray(stage_confidences[i], dtype=np.float64)
            take = (chosen == -1) & (c_i >= lam_i)
            chosen[take] = i
        return chosen
