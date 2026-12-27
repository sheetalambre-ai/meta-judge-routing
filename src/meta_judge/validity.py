"""Validity checks for judge cascades: honest baselines, matched coverage, clustering.

Added 2026-12-26 after the audit in docs/AUDIT_REPORT.md. These functions address four
problems in the v2 evaluation:

1. Static judges were scored only at a balanced-accuracy threshold, below their raw accuracy.
2. Harm was compared between policies that escalate different numbers of items. Because
   `p_rescue - beta * p_harm` is non-increasing in beta, harm must fall as beta grows.
3. Retrieved passages were shared across folds although `group_id` values were disjoint.
4. Bootstrap intervals resampled items instead of source groups.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- inputs
def split_claim_sentences(text: str) -> List[str]:
    """Split a response into sentence-level claims (rule-based, dependency-free)."""
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])|\n+", str(text))
    out = [p.strip(" \t-*\u2022") for p in parts if p]
    # Drop fragments without a word of 2+ letters (bullets, bare numbering such as "1.")
    out = [p for p in out if re.search(r"[A-Za-z]{2,}", p)]
    return out or [str(text).strip()]


def token_window_chunks(document: str, claim: str, tokenizer, max_tokens: int = 512,
                        overlap: int = 64, min_doc_tokens: int = 128) -> List[str]:
    """Cover the whole document with overlapping windows that fit beside `claim`."""
    enc = tokenizer(str(document), add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    offs = enc["offset_mapping"]
    if not offs:
        return [str(document)]
    n_claim = len(tokenizer(str(claim), add_special_tokens=False, truncation=False)["input_ids"])
    # 3 special tokens + small margin, because re-tokenising a slice may add a token or two
    window = max(min_doc_tokens, max_tokens - n_claim - 8)
    step = max(1, window - overlap)
    chunks, start = [], 0
    while True:
        end = min(len(offs), start + window)
        chunks.append(str(document)[offs[start][0]:offs[end - 1][1]])
        if end >= len(offs):
            return chunks
        start += step


def aggregate_support(p: np.ndarray, sentence_ids: Sequence[int]) -> Tuple[float, int]:
    """Max over chunks per sentence, then min over sentences. Returns (prob, index used)."""
    p = np.asarray(p, dtype=np.float64)
    sid = np.asarray(sentence_ids)
    if len(p) == 0 or len(p) != len(sid):
        raise ValueError("p and sentence_ids must be non-empty and aligned")
    best = [int(np.flatnonzero(sid == s)[np.argmax(p[sid == s])]) for s in np.unique(sid)]
    k = min(best, key=lambda i: p[i])
    return float(p[k]), k


# --------------------------------------------------------------------------- leakage
def passage_components(documents: Sequence[str], shingle_words: int = 20) -> np.ndarray:
    """Connected components of documents that share any `shingle_words`-word passage."""
    parent = list(range(len(documents)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: Dict[str, int] = {}
    for i, doc in enumerate(documents):
        w = re.findall(r"\w+", str(doc).lower())
        grams = [" ".join(w[j:j + shingle_words]) for j in range(max(1, len(w) - shingle_words + 1))]
        for g in set(grams):
            if g in owner:
                parent[find(i)] = find(owner[g])
            else:
                owner[g] = i
    return np.array([find(i) for i in range(len(documents))])


def leakage_report(documents: Sequence[str], group_ids: Sequence[str]) -> Dict[str, float]:
    """How far the declared groups are from passage-disjoint groups."""
    comp = passage_components(documents)
    sizes = Counter(comp.tolist())
    groups_per_comp: Dict[int, set] = {}
    for c, g in zip(comp.tolist(), group_ids):
        groups_per_comp.setdefault(c, set()).add(g)
    leaky = sum(sizes[c] for c, g in groups_per_comp.items() if len(g) > 1)
    return {
        "n_items": len(documents),
        "n_declared_groups": len(set(group_ids)),
        "n_passage_components": len(sizes),
        "largest_component_frac": max(sizes.values()) / len(documents),
        "items_sharing_passage_across_groups_frac": leaky / len(documents),
    }


# --------------------------------------------------------------------------- policies
def top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest scores (stable ties)."""
    s = np.asarray(scores, dtype=np.float64)
    k = int(np.clip(k, 0, len(s)))
    mask = np.zeros(len(s), dtype=bool)
    mask[np.argsort(-s, kind="stable")[:k]] = True
    return mask


def threshold_centred_uncertainty(logits: np.ndarray, threshold_logit: float) -> np.ndarray:
    """Uncertainty measured from the judge's *actual* decision threshold, not from 0.5."""
    return -np.abs(np.asarray(logits, dtype=np.float64) - float(threshold_logit))


def plugin_signed_advantage(q1: np.ndarray, q2: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """`P(rescue) - beta * P(harm)` from two marginal correctness models (independence plug-in)."""
    q1, q2 = np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64)
    return (1.0 - q1) * q2 - float(beta) * q1 * (1.0 - q2)


def routing_outcomes(mask: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> Dict[str, float]:
    """Counts of escalations, rescues and harms, plus the hybrid accuracy."""
    m = np.asarray(mask, dtype=bool)
    c1, c2 = np.asarray(c1, dtype=int), np.asarray(c2, dtype=int)
    return {
        "n_escalated": int(m.sum()),
        "rescue": int((m & (c1 == 0) & (c2 == 1)).sum()),
        "harm": int((m & (c1 == 1) & (c2 == 0)).sum()),
        "accuracy": float(np.where(m, c2, c1).mean()),
    }


# --------------------------------------------------------------------------- statistics
def cluster_bootstrap_ci(diff: np.ndarray, groups: Sequence, n_boot: int = 5000,
                         ci: float = 0.95, seed: int = 0) -> Dict[str, float]:
    """Percentile CI for mean(diff), resampling whole groups with replacement."""
    d = np.asarray(diff, dtype=np.float64)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    if len(inv) != len(d):
        raise ValueError("diff and groups must be aligned")
    sums, counts = np.bincount(inv, weights=d), np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    a = (1.0 - ci) / 2.0
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.quantile(boot, a)),
        "ci_high": float(np.quantile(boot, 1.0 - a)),
        "n_groups": int(len(sums)),
    }
