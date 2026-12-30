"""What each judgment category means, and how judge scores are turned into one.

A sentence is only ever SUPPORTED if a judge accepts it and Tier 1 does not read the evidence as a
contradiction. Everything else gets a category that says why it was not accepted.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable, Optional

import numpy as np


class Judgment(str, Enum):
    SUPPORTED = "supported"          # the source states or implies the claim
    CONTRADICTED = "contradicted"    # the source conflicts with the claim
    INSUFFICIENT = "insufficient"    # the source neither supports nor conflicts; includes unrelated sources
    INDETERMINATE = "indeterminate"  # the judges disagree, or Tier 1 has no confident reading
    NOT_SUPPORTED = "not_supported"  # rejected by a judge that cannot tell the two reasons apart


class Reading(str, Enum):
    """Tier 1's most likely label for a (window, claim) pair, in `scoring.LOGIT_ORDER` order."""

    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


def nli_reading(logits) -> Reading:
    """The top label of [entailment, neutral, contradiction] logits. A tie never resolves to entailment."""
    entailment, neutral, contradiction = _finite(logits, 3)
    if entailment > max(neutral, contradiction):
        return Reading.ENTAILMENT
    return Reading.CONTRADICTION if contradiction >= neutral else Reading.NEUTRAL


def _finite(logits, size) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"expected {size} finite logits, got {logits!r}")
    return values


def judge_sentence(reading: Optional[Reading], tier1_accepts: Optional[bool],
                   tier2_accepts: Optional[bool]) -> Judgment:
    """Combine what the judges said about one sentence. `None` means that judge did not run."""
    if reading is None and tier2_accepts is None:
        raise ValueError("no judge ran")
    if reading is None:
        return Judgment.SUPPORTED if tier2_accepts else Judgment.NOT_SUPPORTED
    accepted = tier1_accepts if tier2_accepts is None else tier2_accepts
    if accepted:
        # Tier 1 may only accept what it reads as entailed. Tier 2 may overrule "neutral", not "contradiction".
        trusted = reading is Reading.ENTAILMENT or (tier2_accepts and reading is Reading.NEUTRAL)
        return Judgment.SUPPORTED if trusted else Judgment.INDETERMINATE
    if reading is Reading.ENTAILMENT:
        return Judgment.INDETERMINATE
    return Judgment.CONTRADICTED if reading is Reading.CONTRADICTION else Judgment.INSUFFICIENT


# The most serious judgment of any sentence decides the answer.
SEVERITY = (Judgment.CONTRADICTED, Judgment.INSUFFICIENT, Judgment.NOT_SUPPORTED, Judgment.INDETERMINATE,
            Judgment.SUPPORTED)


def judge_answer(sentences: Iterable[Judgment]) -> Judgment:
    found = set(sentences)
    if not found:
        raise ValueError("an answer needs at least one judged sentence")
    return next(j for j in SEVERITY if j in found)
