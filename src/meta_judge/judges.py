"""Modular verification judges with dynamic label mapping and offline-safe loading.

Fixes critical bugs from the original prototype:
- Dynamically resolves NLI label indices from `config.label2id` (original code read
  `probs[:, 2]`, which is CONTRADICTION in DeBERTa-v3-base-mnli-fever-anli!).
- Supports overlapping document chunking so long documents are never silently truncated.
- Never swallows exceptions in `OllamaJudge` (raises explicit `RuntimeError` instead
  of silently returning 0 and poisoning the cache).
- Measures true wall-clock inference latency (ms) and exact input token count.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
from scipy.special import logsumexp


def resolve_model_path(model_id: str, local_files_only: bool = True) -> str:
    """Resolve a Hugging Face repo ID to a local snapshot path when cached.

    Avoids the `transformers==4.41` bug where `has_file(..., 'model.safetensors')`
    triggers a network HEAD request even when `local_files_only=True`.
    """
    if os.path.isdir(model_id):
        return model_id
    if local_files_only:
        from huggingface_hub import snapshot_download

        return snapshot_download(model_id, local_files_only=True)
    return model_id


def _use_safetensors_flag(local_path: str) -> bool:
    if os.path.isdir(local_path):
        return os.path.exists(os.path.join(local_path, "model.safetensors")) or os.path.exists(
            os.path.join(local_path, "model.safetensors.index.json")
        )
    return True


def chunk_document(text: str, max_words: int = 280, stride: int = 200) -> List[str]:
    """Split a document into overlapping word chunks."""
    words = str(text).split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else [""]
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += stride
    return chunks


def make_versioned_key(*parts: str, version: str = "v2") -> str:
    """SHA-256 deterministic cache key including schema/model version."""
    payload = "||".join([version, *[str(p) for p in parts]])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_nli_label_indices(label2id: Dict[str, int]) -> Dict[str, int]:
    """Dynamically resolve entailment/neutral/contradiction indices from config.label2id."""
    lowered = {str(k).strip().lower(): int(v) for k, v in label2id.items()}
    mapping: Dict[str, int] = {}
    for canonical in ("entailment", "neutral", "contradiction"):
        found = None
        for k, v in lowered.items():
            if canonical in k or (canonical == "entailment" and k == "entail"):
                found = v
                break
        if found is None:
            raise ValueError(
                f"Could not resolve NLI label '{canonical}' from label2id={label2id}"
            )
        mapping[canonical] = found
    if len(set(mapping.values())) != 3:
        raise ValueError(f"Non-unique NLI label mapping: {mapping} from {label2id}")
    return mapping


@dataclass
class JudgeOutput:
    """Structured output returned by every judge."""

    prob_positive: float
    logits: List[float]
    pred: int
    latency_ms: float
    input_tokens: int
    extra: Dict[str, float] = field(default_factory=dict)


class NLIJudge:
    """DeBERTa NLI Tier-1 Judge with dynamic label resolution and chunk aggregation."""

    def __init__(
        self,
        model_id: str = "MoritzLaurer/deberta-v3-base-mnli-fever-anli",
        device: Optional[str] = None,
        max_length: int = 512,
        chunk_words: int = 280,
        chunk_stride: int = 200,
        local_files_only: bool = True,
    ) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.chunk_words = chunk_words
        self.chunk_stride = chunk_stride

        local_path = resolve_model_path(model_id, local_files_only=local_files_only)
        use_st = _use_safetensors_flag(local_path)
        self.tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            local_path, local_files_only=local_files_only, use_safetensors=use_st
        )
        self.model.to(self.device)
        self.model.eval()
        self.label_indices = resolve_nli_label_indices(self.model.config.label2id)

    def _compute_metrics_from_chunk_logits(
        self,
        chunk_logits: np.ndarray,
        input_tokens: int,
        latency_ms: float,
        was_truncated: bool,
    ) -> JudgeOutput:
        ent_i = self.label_indices["entailment"]
        neu_i = self.label_indices["neutral"]
        con_i = self.label_indices["contradiction"]

        # Softmax per chunk (numerically stable)
        shifted = chunk_logits - np.max(chunk_logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs_all = exps / np.sum(exps, axis=1, keepdims=True)

        ent_chunks = probs_all[:, ent_i]
        # Best supporting chunk (max entailment) matching MiniCheck / DocNLI practice
        best_idx = int(np.argmax(ent_chunks))
        best_probs = probs_all[best_idx]
        best_logits = chunk_logits[best_idx]

        p_ent = float(best_probs[ent_i])
        p_neu = float(best_probs[neu_i])
        p_con = float(best_probs[con_i])

        eps = 1e-12
        entropy = float(-np.sum(best_probs * np.log(np.clip(best_probs, eps, 1.0))))
        sorted_p = np.sort(best_probs)
        margin_top2 = float(sorted_p[-1] - sorted_p[-2])
        msp_unc = float(1.0 - sorted_p[-1])
        energy = float(-logsumexp(best_logits))
        logit_diff = float(best_logits[ent_i] - best_logits[con_i])

        # Also keep raw canonical-ordered logits [entail, neutral, contra]
        canon_logits = [float(best_logits[ent_i]), float(best_logits[neu_i]), float(best_logits[con_i])]

        return JudgeOutput(
            prob_positive=p_ent,
            logits=canon_logits,
            pred=int(p_ent >= 0.5),
            latency_ms=float(latency_ms),
            input_tokens=int(input_tokens),
            extra={
                "p_entail": p_ent,
                "p_neutral": p_neu,
                "p_contra": p_con,
                "entropy": entropy,
                "margin_top2": margin_top2,
                "msp_unc": msp_unc,
                "energy": energy,
                "logit_ent_minus_con": logit_diff,
                "chunk_entail_std": float(np.std(ent_chunks)) if len(ent_chunks) > 1 else 0.0,
                "chunk_entail_mean": float(np.mean(ent_chunks)),
                "chunk_max_minus_mean": float(np.max(ent_chunks) - np.mean(ent_chunks)),
                "num_chunks": float(len(ent_chunks)),
                "was_truncated": float(was_truncated),
            },
        )

    def score_batch(
        self,
        documents: Sequence[str],
        claims: Sequence[str],
        batch_size: int = 16,
    ) -> List[JudgeOutput]:
        """Score a batch of (document, claim) pairs with chunked aggregation."""
        all_chunks: List[str] = []
        all_claims: List[str] = []
        spans: List[Tuple[int, int, int, bool]] = []  # (start, end, total_toks, truncated)

        for doc, claim in zip(documents, claims):
            chunks = chunk_document(doc, max_words=self.chunk_words, stride=self.chunk_stride)
            start = len(all_chunks)
            all_chunks.extend(chunks)
            all_claims.extend([str(claim)] * len(chunks))
            # Track raw approx token count for cost accounting
            raw_toks = len(self.tokenizer.encode(str(doc), add_special_tokens=False)) + len(
                self.tokenizer.encode(str(claim), add_special_tokens=False)
            )
            was_trunc = len(chunks) > 1 or raw_toks > self.max_length - 8
            spans.append((start, len(all_chunks), raw_toks, was_trunc))

        logits_list: List[np.ndarray] = []
        chunk_times: List[float] = []
        with torch.no_grad():
            for i in range(0, len(all_chunks), batch_size):
                b_docs = all_chunks[i : i + batch_size]
                b_claims = all_claims[i : i + batch_size]
                t0 = time.perf_counter()
                inp = self.tokenizer(
                    b_docs,
                    b_claims,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )
                inp = {k: v.to(self.device) for k, v in inp.items()}
                logits = self.model(**inp).logits.float().cpu().numpy()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                per_chunk_ms = dt_ms / len(b_docs)
                logits_list.append(logits)
                chunk_times.extend([per_chunk_ms] * len(b_docs))

        all_logits = np.concatenate(logits_list, axis=0) if logits_list else np.zeros((0, 3))
        outputs: List[JudgeOutput] = []
        for s, e, raw_toks, was_trunc in spans:
            lat = float(sum(chunk_times[s:e]))
            outputs.append(
                self._compute_metrics_from_chunk_logits(all_logits[s:e], raw_toks, lat, was_trunc)
            )
        return outputs


class MiniCheckJudge:
    """Grounded fact-checking judge (`lytang/MiniCheck-DeBERTa-v3-Large`, MIT)."""

    def __init__(
        self,
        model_id: str = "lytang/MiniCheck-DeBERTa-v3-Large",
        pos_idx: int = 1,
        device: Optional[str] = None,
        max_length: int = 512,
        chunk_words: int = 350,
        chunk_stride: int = 250,
        local_files_only: bool = True,
    ) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_id = model_id
        self.pos_idx = int(pos_idx)
        self.neg_idx = 1 - self.pos_idx
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.chunk_words = chunk_words
        self.chunk_stride = chunk_stride

        local_path = resolve_model_path(model_id, local_files_only=local_files_only)
        use_st = _use_safetensors_flag(local_path)
        self.tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            local_path, local_files_only=local_files_only, use_safetensors=use_st
        )
        self.model.to(self.device)
        self.model.eval()

    def score_batch(
        self,
        documents: Sequence[str],
        claims: Sequence[str],
        batch_size: int = 8,
    ) -> List[JudgeOutput]:
        all_chunks: List[str] = []
        all_claims: List[str] = []
        spans: List[Tuple[int, int, int]] = []

        for doc, claim in zip(documents, claims):
            chunks = chunk_document(doc, max_words=self.chunk_words, stride=self.chunk_stride)
            start = len(all_chunks)
            all_chunks.extend(chunks)
            all_claims.extend([str(claim)] * len(chunks))
            raw_toks = len(self.tokenizer.encode(str(doc), add_special_tokens=False)) + len(
                self.tokenizer.encode(str(claim), add_special_tokens=False)
            )
            spans.append((start, len(all_chunks), raw_toks))

        logits_list: List[np.ndarray] = []
        chunk_times: List[float] = []
        with torch.no_grad():
            for i in range(0, len(all_chunks), batch_size):
                b_docs = all_chunks[i : i + batch_size]
                b_claims = all_claims[i : i + batch_size]
                t0 = time.perf_counter()
                inp = self.tokenizer(
                    b_docs,
                    b_claims,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )
                inp = {k: v.to(self.device) for k, v in inp.items()}
                logits = self.model(**inp).logits.float().cpu().numpy()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                per_chunk_ms = dt_ms / len(b_docs)
                logits_list.append(logits)
                chunk_times.extend([per_chunk_ms] * len(b_docs))

        all_logits = np.concatenate(logits_list, axis=0) if logits_list else np.zeros((0, 2))
        outputs: List[JudgeOutput] = []
        for s, e, raw_toks in spans:
            cl = all_logits[s:e]
            shifted = cl - np.max(cl, axis=1, keepdims=True)
            probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
            p_pos_chunks = probs[:, self.pos_idx]
            # Max-pool across chunks (matches MiniCheck EMNLP 2024)
            best_i = int(np.argmax(p_pos_chunks))
            best_p = float(p_pos_chunks[best_i])
            best_l = cl[best_i]
            canon_logits = [float(best_l[self.neg_idx]), float(best_l[self.pos_idx])]
            outputs.append(
                JudgeOutput(
                    prob_positive=best_p,
                    logits=canon_logits,
                    pred=int(best_p >= 0.5),
                    latency_ms=float(sum(chunk_times[s:e])),
                    input_tokens=int(raw_toks),
                    extra={
                        "log_odds": float(best_l[self.pos_idx] - best_l[self.neg_idx]),
                        "num_chunks": float(e - s),
                        "chunk_std": float(np.std(p_pos_chunks)) if (e - s) > 1 else 0.0,
                    },
                )
            )
        return outputs


class GenerativeSLMJudge:
    """Single-forward-pass Yes/No log-odds judge for instruction-tuned SLMs.

    Compatible with `Qwen/Qwen2.5-1.5B-Instruct` and `HuggingFaceTB/SmolLM2-1.7B-Instruct`.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        dtype: str = "float32",
        max_length: int = 1024,
        local_files_only: bool = True,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.max_length = max_length
        torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
        local_path = resolve_model_path(model_id, local_files_only=local_files_only)

        self.tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=local_files_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            local_path,
            local_files_only=local_files_only,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

        self.yes_ids = sorted(
            {
                tid
                for t in ("Yes", "yes", "YES")
                for enc in (self.tokenizer.encode(t, add_special_tokens=False),)
                if len(enc) == 1
                for tid in enc
            }
        )
        self.no_ids = sorted(
            {
                tid
                for t in ("No", "no", "NO")
                for enc in (self.tokenizer.encode(t, add_special_tokens=False),)
                if len(enc) == 1
                for tid in enc
            }
        )
        if not self.yes_ids or not self.no_ids:
            raise ValueError(f"Failed to resolve single-token Yes/No IDs for {model_id}")

    def _build_prompt(self, document: str, claim: str) -> str:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict fact-checking judge. Determine whether every factual detail "
                    "in the claim is supported by the document. Respond with only Yes or No."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Document:\n{document}\n\n"
                    f"Claim:\n{claim}\n\n"
                    "Is the claim completely supported by the document? Answer Yes or No."
                ),
            },
        ]
        return self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    def score_batch(
        self,
        documents: Sequence[str],
        claims: Sequence[str],
    ) -> List[JudgeOutput]:
        """Score samples one at a time (avoids left-padding/mask pitfalls on CPU)."""
        outputs: List[JudgeOutput] = []
        with torch.no_grad():
            for doc, claim in zip(documents, claims):
                prompt = self._build_prompt(str(doc), str(claim))
                t0 = time.perf_counter()
                inp = self.tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=self.max_length
                )
                n_toks = int(inp["input_ids"].shape[1])
                last_logits = self.model(**inp).logits[0, -1, :].float()
                lse_all = torch.logsumexp(last_logits, dim=-1)
                lse_yes = torch.logsumexp(last_logits[self.yes_ids], dim=-1)
                lse_no = torch.logsumexp(last_logits[self.no_ids], dim=-1)
                log_odds = float((lse_yes - lse_no).item())
                p_yes = float(torch.sigmoid(lse_yes - lse_no).item())
                format_mass = float(
                    (torch.exp(lse_yes - lse_all) + torch.exp(lse_no - lse_all)).item()
                )
                # Next-token entropy over full vocab (high if model wants to hedge)
                log_probs = last_logits - lse_all
                full_entropy = float(-(torch.exp(log_probs) * log_probs).sum().item())
                dt_ms = (time.perf_counter() - t0) * 1000.0
                outputs.append(
                    JudgeOutput(
                        prob_positive=p_yes,
                        logits=[float(lse_no.item()), float(lse_yes.item())],
                        pred=int(p_yes >= 0.5),
                        latency_ms=dt_ms,
                        input_tokens=n_toks,
                        extra={
                            "log_odds": log_odds,
                            "format_mass": format_mass,
                            "next_token_entropy": full_entropy,
                        },
                    )
                )
        return outputs


class OllamaJudge:
    """Debugged local Ollama judge — NEVER silently swallows errors or returns dummy 0."""

    def __init__(
        self,
        model: str = "mistral",
        url: str = "http://localhost:11434/api/generate",
        cache_path: Optional[str] = None,
        timeout: int = 30,
    ) -> None:
        self.model = model
        self.url = url
        self.cache_path = cache_path
        self.timeout = timeout
        self.cache: Dict[str, Dict[str, Any]] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                self.cache = json.load(f)

    def save(self) -> None:
        if self.cache_path:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, indent=2)

    def judge(self, document: str, claim: str, question: str = "") -> JudgeOutput:
        key = make_versioned_key(self.model, question, document, claim, version="ollama_v2")
        if key in self.cache:
            c = self.cache[key]
            return JudgeOutput(**c)

        q_line = f"Question: {question}\n" if question else ""
        prompt = (
            "You are a strict fact-checking evaluator.\n"
            f"{q_line}Context: {document}\nAnswer/Claim: {claim}\n\n"
            "Is the answer/claim completely supported by the context? Reply ONLY with YES or NO."
        )
        t0 = time.perf_counter()
        try:
            res = requests.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            res.raise_for_status()
            payload = res.json()
        except Exception as exc:
            raise RuntimeError(f"OllamaJudge request failed for model={self.model}: {exc}") from exc

        dt_ms = (time.perf_counter() - t0) * 1000.0
        raw = str(payload.get("response", "")).strip().lower()
        if raw.startswith("yes"):
            pred = 1
        elif raw.startswith("no"):
            pred = 0
        else:
            raise RuntimeError(f"OllamaJudge received unparseable response: {raw!r}")

        n_toks = int(len(prompt.split()) * 1.3)
        out = JudgeOutput(
            prob_positive=float(pred),
            logits=[0.0, 1.0] if pred == 1 else [1.0, 0.0],
            pred=pred,
            latency_ms=dt_ms,
            input_tokens=n_toks,
            extra={"raw_response_yes": float(pred)},
        )
        self.cache[key] = {
            "prob_positive": out.prob_positive,
            "logits": out.logits,
            "pred": out.pred,
            "latency_ms": out.latency_ms,
            "input_tokens": out.input_tokens,
            "extra": out.extra,
        }
        return out
