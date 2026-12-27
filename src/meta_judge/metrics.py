"""Standardized QA, classification, calibration, and routing/cascade metrics."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score


# ---------------------------------------------------------------------------
# Standard SQuAD / HotpotQA text normalization and QA metrics
# ---------------------------------------------------------------------------

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Standard SQuAD/HotpotQA normalization: lower, strip punct/articles/ws."""
    if text is None:
        return ""
    s = str(text).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = _ARTICLE_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 using standard SQuAD/HotpotQA normalization."""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return float(2.0 * precision * recall / (precision + recall))


def exact_match(prediction: str, ground_truth: str) -> int:
    """Exact match using standard SQuAD/HotpotQA normalization."""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


# ---------------------------------------------------------------------------
# Binary classification & probability calibration metrics
# ---------------------------------------------------------------------------

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, zero_division=0))


def auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((y_prob - y_true) ** 2))


def binary_nll(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob)))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> float:
    """Compute binary Expected Calibration Error (ECE) on positive-class probs."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_true)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = np.sum(mask)
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def multiclass_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Top-label Expected Calibration Error for multiclass predictions."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    return expected_calibration_error(correct, confs, n_bins=n_bins)


def summarize_judge_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Full summary of a single judge's performance and calibration."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "f1": f1_binary(y_true, y_pred),
        "auroc": auroc(y_true, y_prob),
        "auprc": auprc(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
        "brier": brier_score(y_true, y_prob),
        "nll": binary_nll(y_true, y_prob),
        "pos_rate_true": float(np.mean(y_true)),
        "pos_rate_pred": float(np.mean(y_pred)),
        "threshold": float(threshold),
    }


# ---------------------------------------------------------------------------
# Routing / cascade evaluation metrics
# ---------------------------------------------------------------------------

def select_top_budget(
    scores: np.ndarray, cost_vec: np.ndarray, budget: float
) -> np.ndarray:
    """Select samples in descending score order up to normalized cost `budget`.

    Args:
        scores: priority score per sample (higher => escalate to Tier-2 first).
        cost_vec: strictly positive cost per sample (e.g., tokens or ms).
        budget: fraction of total Tier-2 cost allowed in [0, 1].

    Returns:
        Boolean array `used_tier2` of shape (n,).
    """
    n = len(scores)
    used = np.zeros(n, dtype=bool)
    if n == 0 or budget <= 0.0:
        return used
    if budget >= 1.0:
        return np.ones(n, dtype=bool)

    cost_vec = np.asarray(cost_vec, dtype=np.float64)
    if np.any(cost_vec <= 0.0):
        raise ValueError("cost_vec must be strictly positive for budgeted routing.")
    total_cost = float(np.sum(cost_vec))
    cap = budget * total_cost

    # Deterministic tie-breaking using stable sort
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    cum = 0.0
    for idx in order:
        c = float(cost_vec[idx])
        if cum + c <= cap + 1e-12:
            used[idx] = True
            cum += c
        elif c <= 0.0:
            used[idx] = True
    return used


def evaluate_routing_decision(
    used_tier2: np.ndarray,
    j1_correct: np.ndarray,
    j2_correct: np.ndarray,
    cost_vec: Optional[np.ndarray] = None,
    y_true: Optional[np.ndarray] = None,
    j1_pred: Optional[np.ndarray] = None,
    j2_pred: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluate a binary routing decision mask against Tier-1 and Tier-2 outcomes."""
    used = np.asarray(used_tier2, dtype=bool)
    c1 = np.asarray(j1_correct, dtype=int)
    c2 = np.asarray(j2_correct, dtype=int)
    n = len(used)
    if cost_vec is None:
        cost_vec = np.ones(n, dtype=np.float64)
    else:
        cost_vec = np.asarray(cost_vec, dtype=np.float64)

    final_correct = np.where(used, c2, c1)
    acc = float(np.mean(final_correct))
    acc_j1 = float(np.mean(c1))
    acc_j2 = float(np.mean(c2))
    oracle_correct = np.maximum(c1, c2)
    oracle_acc = float(np.mean(oracle_correct))

    rescue_mask = (c1 == 0) & (c2 == 1)
    harm_mask = (c1 == 1) & (c2 == 0)
    n_used = int(np.sum(used))
    n_rescue = int(np.sum(rescue_mask))
    n_harm = int(np.sum(harm_mask))

    routed_rescue = int(np.sum(used & rescue_mask))
    routed_harm = int(np.sum(used & harm_mask))

    if np.any(cost_vec <= 0.0):
        raise ValueError("cost_vec must be strictly positive for budgeted routing.")
    total_cost = float(np.sum(cost_vec)) + 1e-12
    norm_cost = float(np.sum(cost_vec[used])) / total_cost
    frac_routed = float(np.mean(used))

    res = {
        "accuracy": acc,
        "acc_j1": acc_j1,
        "acc_j2": acc_j2,
        "oracle_acc": oracle_acc,
        "oracle_gap": oracle_acc - acc,
        "frac_routed": frac_routed,
        "norm_cost": norm_cost,
        "rescue_count": float(routed_rescue),
        "harm_count": float(routed_harm),
        "net_rescue": float(routed_rescue - routed_harm),
        "recall_rescue": float(routed_rescue / n_rescue) if n_rescue > 0 else 0.0,
        "precision_rescue": float(routed_rescue / n_used) if n_used > 0 else 0.0,
        "harm_rate_routed": float(routed_harm / n_used) if n_used > 0 else 0.0,
        "harm_rate_total": float(routed_harm / n) if n > 0 else 0.0,
        "harm_recall": float(routed_harm / n_harm) if n_harm > 0 else 0.0,
    }
    if y_true is not None and j1_pred is not None and j2_pred is not None:
        final_pred = np.where(used, j2_pred, j1_pred)
        res["balanced_accuracy"] = balanced_accuracy(y_true, final_pred)
        res["f1"] = f1_binary(y_true, final_pred)
    return res


def evaluate_routing_curve(
    scores: np.ndarray,
    j1_correct: np.ndarray,
    j2_correct: np.ndarray,
    budgets: Sequence[float],
    cost_vec: Optional[np.ndarray] = None,
    y_true: Optional[np.ndarray] = None,
    j1_pred: Optional[np.ndarray] = None,
    j2_pred: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """Evaluate routing performance across a grid of normalized cost budgets."""
    n = len(scores)
    if cost_vec is None:
        cost_vec = np.ones(n, dtype=np.float64)
    rows: List[Dict[str, float]] = []
    for b in budgets:
        used = select_top_budget(scores, cost_vec, float(b))
        row = evaluate_routing_decision(
            used, j1_correct, j2_correct, cost_vec=cost_vec,
            y_true=y_true, j1_pred=j1_pred, j2_pred=j2_pred,
        )
        row["budget"] = float(b)
        rows.append(row)
    return rows


def compute_auac(costs: Sequence[float], accs: Sequence[float]) -> float:
    """Area Under Accuracy-Cost Curve via trapezoidal rule on [0, 1]."""
    xs = np.asarray(costs, dtype=np.float64)
    ys = np.asarray(accs, dtype=np.float64)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    # Ensure endpoints cover [0, 1] without distorting monotone ends
    if xs[0] > 0.0:
        xs = np.concatenate([[0.0], xs])
        ys = np.concatenate([[ys[0]], ys])
    if xs[-1] < 1.0:
        xs = np.concatenate([xs, [1.0]])
        ys = np.concatenate([ys, [ys[-1]]])
    _trapz = getattr(np, "trapezoid", np.trapz)
    return float(_trapz(ys, xs))


def compute_aurc(costs: Sequence[float], accs: Sequence[float]) -> float:
    """Area Under Risk-Cost Curve (= 1 - AUAC)."""
    return 1.0 - compute_auac(costs, accs)


def compute_normalized_auac(
    costs: Sequence[float],
    accs: Sequence[float],
    acc_j1: float,
    acc_oracle: float,
) -> float:
    """Normalize AUAC relative to Tier-1 floor (0) and Joint Oracle ceiling (1)."""
    denom = acc_oracle - acc_j1
    if denom <= 1e-12:
        return 0.0
    return float((compute_auac(costs, accs) - acc_j1) / denom)


def cost_at_target_accuracy(
    costs: Sequence[float], accs: Sequence[float], target: float
) -> float:
    """Return smallest normalized cost achieving >= `target` accuracy (nan if unreachable)."""
    xs = np.asarray(costs, dtype=np.float64)
    ys = np.asarray(accs, dtype=np.float64)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    hits = np.where(ys >= target - 1e-12)[0]
    if len(hits) == 0:
        return float("nan")
    return float(xs[hits[0]])


def peak_hybrid_gain(
    accs: Sequence[float], acc_j1: float, acc_j2: float
) -> float:
    """Accuracy gain of best hybrid point over max(Tier-1, Tier-2)."""
    return float(np.max(np.asarray(accs, dtype=np.float64)) - max(acc_j1, acc_j2))


def compute_oracle_curve(
    j1_correct: np.ndarray,
    j2_correct: np.ndarray,
    budgets: Sequence[float],
    cost_vec: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """Compute exact upper-bound oracle routing curve using ground-truth advantage/cost."""
    c1 = np.asarray(j1_correct, dtype=np.float64)
    c2 = np.asarray(j2_correct, dtype=np.float64)
    n = len(c1)
    if cost_vec is None:
        cost_vec = np.ones(n, dtype=np.float64)
    else:
        cost_vec = np.asarray(cost_vec, dtype=np.float64)
    # Signed advantage per unit cost: +1/c for rescue, 0 for tie, -1/c for harm
    adv = (c2 - c1) / np.maximum(cost_vec, 1e-9)
    return evaluate_routing_curve(adv, c1, c2, budgets, cost_vec=cost_vec)


def compute_harm_avoidance_auac(
    scores: np.ndarray,
    j1_correct: np.ndarray,
    j2_correct: np.ndarray,
    budgets: Sequence[float],
    cost_vec: Optional[np.ndarray] = None,
) -> float:
    """AUAC on the subset of disagreement samples (rescue vs harm).

    Directly measures how well a router separates rescues (J1=0, J2=1) from
    harms (J1=1, J2=0) when forced to prioritize escalations.
    """
    c1 = np.asarray(j1_correct, dtype=int)
    c2 = np.asarray(j2_correct, dtype=int)
    mask = c1 != c2
    if np.sum(mask) < 2:
        return float("nan")
    s_sub = np.asarray(scores)[mask]
    c_sub = np.asarray(cost_vec)[mask] if cost_vec is not None else np.ones(int(np.sum(mask)))
    rows = evaluate_routing_curve(s_sub, c1[mask], c2[mask], budgets, cost_vec=c_sub)
    return compute_auac([r["norm_cost"] for r in rows], [r["accuracy"] for r in rows])


def compute_signed_advantage_auroc(
    scores: np.ndarray, j1_correct: np.ndarray, j2_correct: np.ndarray
) -> float:
    """AUROC of router score distinguishing rescues (1) from harms (0) on disagreements."""
    c1 = np.asarray(j1_correct, dtype=int)
    c2 = np.asarray(j2_correct, dtype=int)
    mask = c1 != c2
    if np.sum(mask) < 2:
        return float("nan")
    y_dis = ((c1[mask] == 0) & (c2[mask] == 1)).astype(int)
    if len(np.unique(y_dis)) < 2:
        return float("nan")
    return float(roc_auc_score(y_dis, np.asarray(scores)[mask]))
