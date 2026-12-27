"""A two-tier cascade that checks an answer against a source document.

The small judge scores every sentence of the answer. The larger judge decides instead when the small one is
close to its threshold, or would accept a sentence it does not read as entailed. See judgment.py for what
each judgment means.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from importlib import resources
from typing import List, Optional, Sequence

import numpy as np

from meta_judge.judgment import Judgment, Reading, judge_answer, judge_sentence, nli_reading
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
    judgment: Judgment
    log_odds: float  # support log-odds from the judge that decided
    conflicting_evidence: bool  # supported by one part of the source, but Tier 1 reads another as a contradiction


@dataclass(frozen=True)
class Verdict:
    judgment: Judgment
    supported: bool  # True only if every sentence is SUPPORTED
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


def needs_tier2(odds: Sequence[float], readings: Sequence[Reading], settings: CascadeSettings) -> bool:
    """Escalate close calls, and answers Tier 1 would accept without reading every sentence as entailed."""
    weakest = min(odds)
    close = abs(weakest - settings.tier1_threshold) < settings.escalation_margin
    unearned = weakest >= settings.tier1_threshold and any(r is not Reading.ENTAILMENT for r in readings)
    return bool(close or unearned)


def judge_sentences(settings: CascadeSettings, odds1: Optional[Sequence[float]] = None,
                    readings: Optional[Sequence[Reading]] = None,
                    odds2: Optional[Sequence[float]] = None) -> List[Judgment]:
    """One judgment per sentence from the scores of the judges that ran."""
    n = len(odds1 if odds1 is not None else odds2)
    return [judge_sentence(
        readings[k] if odds1 is not None else None,
        odds1[k] >= settings.tier1_threshold if odds1 is not None else None,
        odds2[k] >= settings.tier2_threshold if odds2 is not None else None) for k in range(n)]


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
        return self._judge("nli").tokenizer  # decides the text windows for both judges

    def _score(self, name, pairs, n_sentences):
        """Per sentence: the best support log-odds of any window, that window's logits, and all its windows' logits."""
        from meta_judge.scoring import score_pairs

        logits, _, _ = score_pairs(self._judge(name), pairs, self.batch_size)
        odds, sentence = support_log_odds(logits, name), np.array([p[2] for p in pairs])
        rows = [np.flatnonzero(sentence == k) for k in range(n_sentences)]
        best = [r[np.argmax(odds[r])] for r in rows]
        return odds[best], logits[best], [logits[r] for r in rows]

    def check(self, document: str, answer: str, mode: str = "cascade") -> Verdict:
        """Judge every sentence of `answer` against `document`."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not document.strip() or not answer.strip():
            raise ValueError("document and answer must not be empty")
        s = self.settings
        tokenizer = self._tokenizer()
        start = time.perf_counter()
        sentences = split_claim_sentences(answer)
        n = len(sentences)
        pairs = [(0, "sentence", k, window, sentence) for k, sentence in enumerate(sentences)
                 for window in token_window_chunks(document, sentence, tokenizer)]

        odds1 = odds2 = readings = None
        conflicts = [False] * n
        if mode != "tier2":
            odds1, best, windows = self._score("nli", pairs, n)
            readings = [nli_reading(row) for row in best]
            conflicts = [any(nli_reading(row) is Reading.CONTRADICTION for row in rows) for rows in windows]
        escalated = mode == "cascade" and needs_tier2(odds1, readings, s)
        if mode == "tier2" or escalated:
            odds2, _, _ = self._score("minicheck", pairs, n)
        judgments = judge_sentences(s, odds1, readings, odds2)
        overall, deciding = judge_answer(judgments), odds1 if odds2 is None else odds2
        return Verdict(
            judgment=overall, supported=overall is Judgment.SUPPORTED,
            decided_by="tier1" if odds2 is None else "tier2", escalated=escalated,
            tier1_log_odds=None if odds1 is None else float(min(odds1)),
            tier2_log_odds=None if odds2 is None else float(min(odds2)),
            sentences=[SentenceVerdict(text, j, float(o), conflict and j is Judgment.SUPPORTED)
                       for text, j, o, conflict in zip(sentences, judgments, deciding, conflicts)],
            latency_ms=(time.perf_counter() - start) * 1000,
        )
