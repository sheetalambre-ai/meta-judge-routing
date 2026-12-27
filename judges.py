"""Corrected legacy judge and router module (preserving API compatibility).

Audit fixes applied (see AUDIT_REPORT.md for full forensic proof):
1. `NLIJudge` dynamically resolves `entailment`/`neutral`/`contradiction` from
   `config.label2id` instead of hardcoding `probs[:, 2]` (which was CONTRADICTION
   in `MoritzLaurer/deberta-v3-base-mnli-fever-anli`).
2. `LLMJudge` NEVER swallows exceptions or unparseable responses into `pred = 0`;
   it raises `RuntimeError` and never poisons the cache on failed calls.
3. Canonical `SLM_ENTAIL_THRESHOLD`, `SLM_UNC_THRESHOLD`, and `predict_from_scores`
   eliminate the train/eval threshold mismatch across scripts.
4. `Router.fit` flushes the final partial batch (`len(data) % 16 != 0`).
5. `Router` defaults to SADR signed-advantage routing (`0=harm, 1=tie, 2=rescue`,
   `score = p_rescue - p_harm`, `cost_penalty = 0.0`) instead of the one-sided
   `P(rescue)` target and arbitrary hardcoded `cost_penalty = 0.25`.
6. `use_uncertainty=False` genuinely drops the uncertainty column rather than
   zero-filling a dummy column.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
from sklearn.ensemble import RandomForestClassifier

from cache_utils import load_cache, save_cache
from metrics import is_answer_correct

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"

SLM_MODEL_NAME = "MoritzLaurer/deberta-v3-base-mnli-fever-anli"
SLM_ENTAIL_THRESHOLD: float = 0.5
SLM_UNC_THRESHOLD: float = 0.4


# -------------------------
# KEY UTILITY
# -------------------------
def make_key(*args: str, version: str = "v2") -> str:
    """Deterministic SHA-256 cache key including schema/model version."""
    text = "||".join([version, *[str(a) for a in args]])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


def predict_from_scores(
    entail: float,
    unc: float,
    entail_thr: float = SLM_ENTAIL_THRESHOLD,
    unc_thr: float = SLM_UNC_THRESHOLD,
) -> int:
    """Canonical SLM binary prediction shared between router training and evaluation."""
    return int((entail >= entail_thr) and (unc <= unc_thr))


# -------------------------
# LLM JUDGE
# -------------------------
class LLMJudge:
    def __init__(
        self,
        cache_path: str = "llm_cache.json",
        model: str = MODEL,
        url: str = OLLAMA_URL,
        timeout: int = 30,
    ) -> None:
        self.cache_path = cache_path
        self.model = model
        self.url = url
        self.timeout = timeout
        self.cache: Dict[str, int] = load_cache(cache_path)

    def save(self) -> None:
        save_cache(self.cache, self.cache_path)

    def _make_cache_key(self, q: str, ctx_str: str, ans: str) -> str:
        return make_key(self.model, q, ans, ctx_str, version="ollama_v2")

    def judge_cached(self, q: str, ctx: Sequence[str], ans: str) -> int:
        ctx_str = " ".join(ctx[:3])[:500]
        key = self._make_cache_key(q, ctx_str, ans)

        if key in self.cache:
            return int(self.cache[key])

        prompt = f"""You are a strict fact-checking evaluator.

Question: {q}
Context: {ctx_str}
Answer: {ans}

Is the answer correct and supported by the context? Reply ONLY with YES or NO."""

        try:
            res = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0},
                },
                timeout=self.timeout,
            )
            res.raise_for_status()
            payload = res.json()
        except Exception as exc:
            raise RuntimeError(
                f"LLMJudge request failed for model={self.model} at {self.url}: {exc}"
            ) from exc

        if "response" not in payload or not isinstance(payload["response"], str):
            raise RuntimeError(f"LLMJudge received malformed JSON payload: {payload!r}")

        out = payload["response"].strip().lower()
        if out.startswith("yes"):
            pred = 1
        elif out.startswith("no"):
            pred = 0
        else:
            raise RuntimeError(
                f"LLMJudge received unparseable response (expected YES/NO): {payload['response']!r}"
            )

        self.cache[key] = pred
        return pred


# -------------------------
# NLI JUDGE (SLM)
# -------------------------
class NLIJudge:
    def __init__(self, model_name: str = SLM_MODEL_NAME) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.label_indices = resolve_nli_label_indices(self.model.config.label2id)
        self.entail_idx = self.label_indices["entailment"]
        self.neutral_idx = self.label_indices["neutral"]
        self.contra_idx = self.label_indices["contradiction"]

        self.model.to(DEVICE)
        self.model.eval()

        if DEVICE == "cuda":
            self.model = self.model.half()

    @staticmethod
    def predict_from_scores(
        entail: float,
        unc: float,
        entail_thr: float = SLM_ENTAIL_THRESHOLD,
        unc_thr: float = SLM_UNC_THRESHOLD,
    ) -> int:
        return predict_from_scores(entail, unc, entail_thr=entail_thr, unc_thr=unc_thr)

    def _build_inputs(
        self, questions: Sequence[str], ctxs: Sequence[Sequence[str]], answers: Sequence[str]
    ) -> Dict[str, torch.Tensor]:
        premises = [" ".join(c[:3])[:500] for c in ctxs]
        hypos = [f"The answer to '{q}' is '{a}'" for q, a in zip(questions, answers)]

        inp = self.tok(
            premises,
            hypos,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        return {k: v.to(DEVICE) for k, v in inp.items()}

    def score_batch(
        self, questions: Sequence[str], ctxs: Sequence[Sequence[str]], answers: Sequence[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        inp = self._build_inputs(questions, ctxs, answers)
        with torch.no_grad():
            logits = self.model(**inp).logits
        probs = torch.softmax(logits.float(), dim=-1)

        # Dynamically resolved entailment index (0 for MoritzLaurer/deberta-v3-base-mnli-fever-anli)
        entail = probs[:, self.entail_idx].cpu().numpy()
        unc = 1.0 - probs.max(dim=1).values.cpu().numpy()
        return entail, unc


# -------------------------
# ROUTER (SADR default, legacy one-sided optional)
# -------------------------
class Router:
    def __init__(
        self,
        mode: str = "sadr",
        use_uncertainty: bool = True,
        cost_penalty: float = 0.0,
        random_state: int = 42,
    ) -> None:
        if mode not in ("sadr", "onesided_legacy"):
            raise ValueError(f"Unsupported router mode: {mode!r}. Use 'sadr' or 'onesided_legacy'.")
        self.mode = mode
        self.use_uncertainty = use_uncertainty
        self.cost_penalty = float(cost_penalty)
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=random_state,
        )

    def feat(self, sims: Sequence[float], ans_len: float, entail: float, uncertainty: float) -> np.ndarray:
        """Build routing feature vector. Drops uncertainty genuinely when disabled."""
        if self.use_uncertainty:
            return np.array([entail, uncertainty, abs(entail - 0.5), ans_len], dtype=np.float64)
        return np.array([entail, abs(entail - 0.5), ans_len], dtype=np.float64)

    def _compute_target(self, slm_correct: int, llm_correct: int) -> int:
        if self.mode == "sadr":
            # Ternary outcome: 0=harm (SLM right, LLM wrong), 1=tie, 2=rescue (SLM wrong, LLM right)
            if slm_correct == 1 and llm_correct == 0:
                return 0
            if slm_correct == 0 and llm_correct == 1:
                return 2
            return 1
        # Optional legacy one-sided target: 1=rescue, 0=everything else
        return int((llm_correct == 1) and (slm_correct == 0))

    def _process_batch(
        self,
        batch_q: List[str],
        batch_ctx: List[List[str]],
        batch_ans: List[str],
        batch_meta: List[Tuple[str, str, Dict]],
        slm: NLIJudge,
        llm: LLMJudge,
        slm_cache: Dict,
        X: List[np.ndarray],
        y: List[int],
    ) -> None:
        entail_batch, unc_batch = slm.score_batch(batch_q, batch_ctx, batch_ans)
        for (q, gt, out), entail, unc in zip(batch_meta, entail_batch, unc_batch):
            slm_key = make_key(q, out["ans"], version="slm_v2")
            slm_cache[slm_key] = {"entail": float(entail), "unc": float(unc)}

            slm_pred = predict_from_scores(float(entail), float(unc))
            llm_pred = llm.judge_cached(q, out["ctx"], out["ans"])
            gt_label = is_answer_correct(out["ans"], gt)

            slm_correct = int(slm_pred == gt_label)
            llm_correct = int(llm_pred == gt_label)

            X.append(self.feat(out["sims"], out["ans_len"], float(entail), float(unc)))
            y.append(self._compute_target(slm_correct, llm_correct))

    def fit(self, data: Sequence[Dict], rag, slm: NLIJudge, llm: LLMJudge, rag_cache: Dict, slm_cache: Dict) -> "Router":
        X: List[np.ndarray] = []
        y: List[int] = []

        batch_q: List[str] = []
        batch_ctx: List[List[str]] = []
        batch_ans: List[str] = []
        batch_meta: List[Tuple[str, str, Dict]] = []
        BATCH_SIZE = 16

        for item in data:
            q, gt = item["question"], item["answer"]
            q_key = make_key(q, version="rag_v2")

            if q_key not in rag_cache:
                out_raw = rag.forward(q)
                sims_val = out_raw["sims"]
                rag_cache[q_key] = {
                    "ctx": out_raw["ctx"],
                    "sims": sims_val.tolist() if hasattr(sims_val, "tolist") else list(sims_val),
                    "ans": out_raw["ans"],
                    "ans_len": out_raw["ans_len"],
                    "ctx_str": " ".join(out_raw["ctx"][:3])[:500],
                }

            out = rag_cache[q_key]
            batch_q.append(q)
            batch_ctx.append(out["ctx"])
            batch_ans.append(out["ans"])
            batch_meta.append((q, gt, out))

            if len(batch_q) >= BATCH_SIZE:
                self._process_batch(batch_q, batch_ctx, batch_ans, batch_meta, slm, llm, slm_cache, X, y)
                batch_q, batch_ctx, batch_ans, batch_meta = [], [], [], []

        # Audit fix: always flush final partial batch so no samples are silently dropped.
        if batch_q:
            self._process_batch(batch_q, batch_ctx, batch_ans, batch_meta, slm, llm, slm_cache, X, y)

        if not X:
            raise ValueError("Router.fit received zero training samples.")

        self.model.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int))
        return self

    def routing_score(self, feat: np.ndarray) -> float:
        """Return signed advantage `P(rescue) - P(harm)` (SADR) or `P(rescue)` (legacy)."""
        proba = self.model.predict_proba([feat])[0]
        class_probs = {int(c): float(p) for c, p in zip(self.model.classes_, proba)}
        if self.mode == "sadr":
            return class_probs.get(2, 0.0) - class_probs.get(0, 0.0)
        return class_probs.get(1, 0.0)

    def route(self, feat: np.ndarray, lam: float = 0.0) -> bool:
        """Escalate iff routing score exceeds `lam + cost_penalty` (default penalty=0.0)."""
        return bool(self.routing_score(feat) > (float(lam) + self.cost_penalty))
