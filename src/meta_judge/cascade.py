"""A two-tier cascade that checks an answer against a source document.

The small judge scores every sentence of the answer. If its verdict is close to the decision threshold,
the larger judge rescores the answer and decides instead. An answer counts as supported only if its
weakest sentence is supported.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from importlib import resources
from typing import List, Optional

import numpy as np

from meta_judge.validity import split_claim_sentences, token_window_chunks

MODES = ("cascade", "tier1", "tier2")


@dataclass(frozen=True)
class CascadeSettings:
    """Decision rule in support log-odds. Written by scripts/calibrate_cascade.py."""

    tier1_threshold: float
    tier2_threshold: float
    escalation_margin: float  # escalate when |tier-1 log-odds - threshold| is below this

    @classmethod
    def load(cls, path: Optional[str] = None) -> "CascadeSettings":
        if path is None:
            text = resources.files("meta_judge").joinpath("cascade_settings.json").read_text(encoding="utf-8")
        else:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        saved = json.loads(text)
        return cls(**{k: float(saved[k]) for k in ("tier1_threshold", "tier2_threshold", "escalation_margin")})


@dataclass(frozen=True)
class SentenceVerdict:
    text: str
    supported: bool
    log_odds: float  # support log-odds from the judge that decided


@dataclass(frozen=True)
class Verdict:
    supported: bool
    decided_by: str  # "tier1" or "tier2"
    escalated: bool
    tier1_log_odds: Optional[float]
    tier2_log_odds: Optional[float]
    sentences: List[SentenceVerdict]
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def support_log_odds(logits: np.ndarray, judge: str) -> np.ndarray:
    """log(P(supported) / P(not supported)) from logits ordered as in `scoring.LOGIT_ORDER`."""
    logits = np.asarray(logits, dtype=np.float64)
    if judge == "nli":  # entailment against neutral and contradiction together
        return logits[:, 0] - np.logaddexp(logits[:, 1], logits[:, 2])
    return logits[:, 1] - logits[:, 0]


class Cascade:
    """Loads each judge on first use, so Tier 2 costs nothing until something is escalated."""

    def __init__(self, settings: Optional[CascadeSettings] = None, download: bool = True, batch_size: int = 8):
        self.settings = settings or CascadeSettings.load()
        self.download, self.batch_size = download, batch_size
        self._judges = {}

    def _judge(self, name):
        if name not in self._judges:
            from meta_judge.scoring import load_judge

            self._judges[name] = load_judge(name, self.download)
        return self._judges[name]

    def _tokenizer(self):
        return self._judge("nli")[0].tokenizer  # decides the text windows for both judges

    def _score(self, name, pairs, n_sentences) -> np.ndarray:
        """Support log-odds per sentence: the best window counts."""
        from meta_judge.scoring import score_pairs

        logits, _, _ = score_pairs(*self._judge(name), pairs, self.batch_size)
        odds, sentence = support_log_odds(logits, name), np.array([p[2] for p in pairs])
        return np.array([odds[sentence == k].max() for k in range(n_sentences)])

    def check(self, document: str, answer: str, mode: str = "cascade") -> Verdict:
        """Is every sentence of `answer` supported by `document`?"""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not document.strip() or not answer.strip():
            raise ValueError("document and answer must not be empty")
        s = self.settings
        tokenizer = self._tokenizer()
        start = time.perf_counter()
        sentences = split_claim_sentences(answer)
        pairs = [(0, "sentence", k, window, sentence) for k, sentence in enumerate(sentences)
                 for window in token_window_chunks(document, sentence, tokenizer)]

        odds, threshold, decided_by, first, second = None, None, None, None, None
        if mode != "tier2":
            odds, threshold, decided_by = self._score("nli", pairs, len(sentences)), s.tier1_threshold, "tier1"
            first = float(odds.min())
        escalate = mode == "cascade" and abs(first - s.tier1_threshold) < s.escalation_margin
        if mode == "tier2" or escalate:
            odds, threshold, decided_by = self._score("minicheck", pairs, len(sentences)), s.tier2_threshold, "tier2"
            second = float(odds.min())
        return Verdict(
            supported=bool(odds.min() >= threshold), decided_by=decided_by, escalated=escalate,
            tier1_log_odds=first, tier2_log_odds=second,
            sentences=[SentenceVerdict(t, bool(o >= threshold), float(o)) for t, o in zip(sentences, odds)],
            latency_ms=(time.perf_counter() - start) * 1000,
        )
