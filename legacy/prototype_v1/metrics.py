"""Standardized SQuAD/HotpotQA answer normalization and correctness metrics.

Audit fix:
- `normalize()` now strips punctuation and English articles (`a`, `an`, `the`)
  per the official SQuAD/HotpotQA evaluation specification.
- Defines one canonical `GT_F1_THRESHOLD = 0.5` and `is_answer_correct()` so
  all scripts use a single consistent ground-truth label definition.
"""

from __future__ import annotations

import re
import string
from collections import Counter

GT_F1_THRESHOLD: float = 0.5

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize(text: str) -> str:
    """Official SQuAD/HotpotQA normalization: lower, strip punct/articles/ws."""
    if text is None:
        return ""
    s = str(text).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = _ARTICLE_RE.sub(" ", s)
    return " ".join(s.split())


def f1_score(pred: str, gt: str) -> float:
    """Token-level F1 score using normalized tokens."""
    pred_tokens = normalize(pred).split()
    gt_tokens = normalize(gt).split()

    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    p = num_same / len(pred_tokens)
    r = num_same / len(gt_tokens)
    return float(2.0 * p * r / (p + r))


def exact_match(pred: str, gt: str) -> int:
    """Normalized exact match indicator (0 or 1)."""
    return int(normalize(pred) == normalize(gt))


def is_answer_correct(pred: str, gt: str, threshold: float = GT_F1_THRESHOLD) -> int:
    """Canonical binary correctness label using standardized token F1."""
    return int(f1_score(pred, gt) >= threshold)
