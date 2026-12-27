"""Structured, explicitly grouped feature extraction for ablation-ready routing.

Feature groups:
1. `nli_core`: Tier-1 NLI probabilities, margins, entropy, energy, chunk variance.
2. `cross_family`: Disagreement features between NLI, Cross-Encoder (MiniLM), and Bi-Encoder (BGE).
3. `lexical_structural`: Token overlap, bigram overlap, numeric mismatch, entity mismatch, negation.
4. `cost_proxy`: Estimated Tier-2 token cost and normalized cost ratio.
"""

from __future__ import annotations

import gc
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.special import expit

from meta_judge.judges import JudgeOutput, resolve_model_path


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "that", "this", "these", "those", "it", "its", "and", "or", "but",
    "if", "then", "than", "so", "do", "does", "did", "has", "have", "had",
}

_NEGATION_WORDS = {
    "not", "no", "never", "none", "nothing", "neither", "nor", "nobody",
    "nowhere", "without", "cannot", "cant", "dont", "doesnt", "didnt",
    "isnt", "arent", "wasnt", "werent", "wont", "wouldnt", "shouldnt",
    "couldnt", "hasnt", "havent", "hadnt", "failed", "unable", "false",
}

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")


def _tokenize_lower(text: str) -> List[str]:
    return [w.lower().strip("'") for w in _WORD_RE.findall(str(text)) if w.strip("'")]


def _content_tokens(text: str) -> List[str]:
    return [t for t in _tokenize_lower(text) if t not in _STOPWORDS and len(t) > 1]


def _normalize_number(num: str) -> str:
    return num.replace(",", "").rstrip(".")


def extract_lexical_features(document: str, claim: str) -> Dict[str, float]:
    """Fast CPU-only lexical, numeric, entity, and negation consistency signals."""
    doc_toks = _tokenize_lower(document)
    clm_toks = _tokenize_lower(claim)
    doc_content = _content_tokens(document)
    clm_content = _content_tokens(claim)

    doc_len = max(1, len(doc_toks))
    clm_len = max(1, len(clm_toks))

    # Content-token overlap
    doc_counter = Counter(doc_content)
    clm_counter = Counter(clm_content)
    common = sum((doc_counter & clm_counter).values())
    tok_prec = common / max(1, len(clm_content))
    tok_rec = common / max(1, len(doc_content))
    tok_f1 = (2.0 * tok_prec * tok_rec / (tok_prec + tok_rec)) if (tok_prec + tok_rec) > 0 else 0.0

    # Bigram overlap (precision of claim bigrams appearing in document)
    doc_bg = set(zip(doc_toks, doc_toks[1:]))
    clm_bg = list(zip(clm_toks, clm_toks[1:]))
    bg_overlap = (
        sum(1 for bg in clm_bg if bg in doc_bg) / len(clm_bg) if clm_bg else tok_prec
    )

    # Numeric mismatch rate (numbers in claim missing from document)
    doc_nums = {_normalize_number(n) for n in _NUMBER_RE.findall(str(document))}
    clm_nums = [_normalize_number(n) for n in _NUMBER_RE.findall(str(claim))]
    if clm_nums:
        num_mismatch = sum(1 for n in clm_nums if n not in doc_nums) / len(clm_nums)
    else:
        num_mismatch = 0.0

    # Capitalized entity mismatch (ignoring sentence-initial token when alone)
    doc_ents = {e.lower() for e in _ENTITY_RE.findall(str(document))}
    raw_clm_ents = _ENTITY_RE.findall(str(claim))
    # Filter very common sentence starters like "The", "This", "In"
    clm_ents = [e.lower() for e in raw_clm_ents if e.lower() not in _STOPWORDS]
    if clm_ents:
        ent_mismatch = sum(1 for e in clm_ents if e not in doc_ents) / len(clm_ents)
    else:
        ent_mismatch = 0.0

    # Negation cue
    doc_neg = int(any(t in _NEGATION_WORDS for t in doc_toks))
    clm_neg = int(any(t in _NEGATION_WORDS for t in clm_toks))
    neg_mismatch = int(doc_neg != clm_neg)

    # Unique lexical ratio in claim
    novel_content_rate = (
        sum(1 for t in clm_content if t not in doc_counter) / max(1, len(clm_content))
    )

    return {
        "doc_len_tokens": float(np.log1p(doc_len)),
        "claim_len_tokens": float(np.log1p(clm_len)),
        "len_ratio": float(min(5.0, clm_len / doc_len)),
        "token_precision": float(tok_prec),
        "token_recall": float(tok_rec),
        "token_f1": float(tok_f1),
        "bigram_overlap": float(bg_overlap),
        "number_mismatch_rate": float(num_mismatch),
        "has_claim_number": float(1 if clm_nums else 0),
        "entity_mismatch_rate": float(ent_mismatch),
        "novel_content_rate": float(novel_content_rate),
        "negation_in_claim": float(clm_neg),
        "negation_mismatch": float(neg_mismatch),
    }


def compute_cross_encoder_logits(
    documents: Sequence[str],
    claims: Sequence[str],
    model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    batch_size: int = 32,
    max_length: int = 512,
    local_files_only: bool = True,
) -> np.ndarray:
    """Compute MS-MARCO cross-encoder relevance logits (query=claim, doc=document)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    local_path = resolve_model_path(model_id, local_files_only=local_files_only)
    tok = AutoTokenizer.from_pretrained(local_path, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        local_path, local_files_only=local_files_only
    )
    model.eval()
    scores: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(documents), batch_size):
            b_d = [str(x) for x in documents[i : i + batch_size]]
            b_c = [str(x) for x in claims[i : i + batch_size]]
            inp = tok(
                b_c, b_d, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            )
            logits = model(**inp).logits[:, 0].float().cpu().numpy()
            scores.append(logits)
    del model, tok
    gc.collect()
    return np.concatenate(scores, axis=0) if scores else np.zeros(0, dtype=np.float32)


def compute_bi_encoder_cosines(
    documents: Sequence[str],
    claims: Sequence[str],
    model_id: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 64,
    local_files_only: bool = True,
) -> np.ndarray:
    """Compute cosine similarity between normalized document and claim embeddings."""
    from sentence_transformers import SentenceTransformer

    local_path = resolve_model_path(model_id, local_files_only=local_files_only)
    st = SentenceTransformer(local_path, device="cpu")
    d_emb = st.encode(
        [str(x) for x in documents],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    c_emb = st.encode(
        [str(x) for x in claims],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sims = np.sum(d_emb * c_emb, axis=1).astype(np.float32)
    del st
    gc.collect()
    return sims


FEATURE_GROUPS: Dict[str, List[str]] = {
    "legacy_4": [
        "p_entail",
        "msp_unc",
        "abs_entail_half",
        "claim_len_tokens",
    ],
    "nli_core": [
        "p_entail",
        "p_neutral",
        "p_contra",
        "abs_entail_half",
        "margin_top2",
        "entropy",
        "msp_unc",
        "energy",
        "logit_ent_minus_con",
        "chunk_entail_std",
        "chunk_entail_mean",
        "chunk_max_minus_mean",
        "num_chunks",
        "was_truncated",
    ],
    "cross_family": [
        "ce_logit",
        "ce_prob",
        "bi_cosine",
        "ce_nli_abs_diff",
        "ce_nli_diff",
        "bi_nli_abs_diff",
        "ce_nli_agreement",
    ],
    "lexical_structural": [
        "doc_len_tokens",
        "claim_len_tokens",
        "len_ratio",
        "token_precision",
        "token_recall",
        "token_f1",
        "bigram_overlap",
        "number_mismatch_rate",
        "has_claim_number",
        "entity_mismatch_rate",
        "novel_content_rate",
        "negation_in_claim",
        "negation_mismatch",
    ],
    "cost_proxy": [
        "log_est_tier2_tokens",
        "norm_cost_ratio",
    ],
}

ALL_FEATURE_GROUPS: Tuple[str, ...] = (
    "nli_core",
    "cross_family",
    "lexical_structural",
    "cost_proxy",
)


def build_feature_table(
    documents: Sequence[str],
    claims: Sequence[str],
    nli_outputs: Sequence[JudgeOutput],
    ce_logits: Optional[np.ndarray] = None,
    bi_cosines: Optional[np.ndarray] = None,
    tier2_costs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Assemble full aligned feature matrix and column names."""
    n = len(documents)
    if ce_logits is None:
        ce_logits = np.zeros(n, dtype=np.float64)
    if bi_cosines is None:
        bi_cosines = np.zeros(n, dtype=np.float64)
    if tier2_costs is None:
        tier2_costs = np.array(
            [max(1.0, (len(str(d).split()) + len(str(c).split())) * 1.3) for d, c in zip(documents, claims)],
            dtype=np.float64,
        )
    else:
        tier2_costs = np.asarray(tier2_costs, dtype=np.float64)
    mean_cost = float(np.mean(tier2_costs)) + 1e-9

    cols: List[str] = []
    for g in ALL_FEATURE_GROUPS:
        for c in FEATURE_GROUPS[g]:
            if c not in cols:
                cols.append(c)

    rows = np.zeros((n, len(cols)), dtype=np.float64)
    for i in range(n):
        out = nli_outputs[i]
        ex = out.extra
        p_ent = float(ex.get("p_entail", out.prob_positive))
        ce_l = float(ce_logits[i])
        ce_p = float(expit(ce_l))
        bi_c = float(bi_cosines[i])

        lex = extract_lexical_features(documents[i], claims[i])
        rec: Dict[str, float] = {
            "p_entail": p_ent,
            "p_neutral": float(ex.get("p_neutral", 0.0)),
            "p_contra": float(ex.get("p_contra", 1.0 - p_ent)),
            "abs_entail_half": abs(p_ent - 0.5),
            "margin_top2": float(ex.get("margin_top2", abs(2.0 * p_ent - 1.0))),
            "entropy": float(ex.get("entropy", 0.0)),
            "msp_unc": float(ex.get("msp_unc", 1.0 - max(p_ent, 1.0 - p_ent))),
            "energy": float(ex.get("energy", 0.0)),
            "logit_ent_minus_con": float(ex.get("logit_ent_minus_con", 0.0)),
            "chunk_entail_std": float(ex.get("chunk_entail_std", 0.0)),
            "chunk_entail_mean": float(ex.get("chunk_entail_mean", p_ent)),
            "chunk_max_minus_mean": float(ex.get("chunk_max_minus_mean", 0.0)),
            "num_chunks": float(ex.get("num_chunks", 1.0)),
            "was_truncated": float(ex.get("was_truncated", 0.0)),
            "ce_logit": ce_l,
            "ce_prob": ce_p,
            "bi_cosine": bi_c,
            "ce_nli_abs_diff": abs(ce_p - p_ent),
            "ce_nli_diff": ce_p - p_ent,
            "bi_nli_abs_diff": abs(bi_c - p_ent),
            "ce_nli_agreement": (ce_p - 0.5) * (p_ent - 0.5),
            **lex,
            "log_est_tier2_tokens": float(np.log1p(max(0.0, tier2_costs[i]))),
            "norm_cost_ratio": float(tier2_costs[i] / mean_cost),
        }
        for j, c in enumerate(cols):
            rows[i, j] = rec[c]
    return rows, cols


def select_feature_columns(
    X: np.ndarray,
    all_cols: Sequence[str],
    groups: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Slice matrix `X` to columns belonging to requested feature `groups`."""
    wanted: List[str] = []
    for g in groups:
        if g not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group '{g}'. Valid: {sorted(FEATURE_GROUPS)}")
        for c in FEATURE_GROUPS[g]:
            if c not in wanted:
                wanted.append(c)
    col_to_idx = {c: i for i, c in enumerate(all_cols)}
    idxs = [col_to_idx[c] for c in wanted if c in col_to_idx]
    kept = [c for c in wanted if c in col_to_idx]
    return X[:, idxs], kept
