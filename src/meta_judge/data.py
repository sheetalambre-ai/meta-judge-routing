"""Shared record types and leakage-free cross-validation splits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


@dataclass
class VerificationSample:
    """One answer to check. `group_id` identifies the source document."""

    sample_id: str
    dataset: str
    task_type: str
    question: str
    document: str
    claim: str
    label: Optional[int]  # 1 = supported, 0 = not supported, None = not loaded
    group_id: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeOutput:
    """One judge's result for one answer, taken from the pair of texts that decided it."""

    prob_positive: float
    logits: List[float]
    input_tokens: int
    extra: Dict[str, float] = field(default_factory=dict)


def short_hash(text: str) -> str:
    return hashlib.sha256(str(text).strip().encode("utf-8")).hexdigest()[:16]


def build_eval_claim(s: VerificationSample) -> str:
    """The text the judges check. Short QA answers need their question to make sense."""
    question, claim = (s.question or "").strip(), (s.claim or "").strip()
    if s.task_type == "qa" and question and "question:" not in claim.lower():
        return f"Question: {question} Answer: {claim}"
    return claim


def make_group_kfold_splits(samples: Sequence[VerificationSample], n_splits: int = 5, cal_frac: float = 0.25,
                            seed: int = 42) -> List[Dict[str, np.ndarray]]:
    """Folds of (train, cal, test) indices. No group appears in two parts of a fold."""
    y = np.array([s.label for s in samples], dtype=int)
    groups = np.array([s.group_id for s in samples])
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"{n_splits} folds need at least {n_splits} unique groups")
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for dev, test in outer.split(np.zeros(len(y)), y, groups):
        inner = StratifiedGroupKFold(n_splits=max(2, round(1 / cal_frac)), shuffle=True, random_state=seed + 100)
        train, cal = next(inner.split(np.zeros(len(dev)), y[dev], groups[dev]))
        folds.append({"train": dev[train], "cal": dev[cal], "test": test})
    return folds
