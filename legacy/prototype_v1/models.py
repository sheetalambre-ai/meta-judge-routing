"""Optional alternative model wrappers (OpenRouter LLM + DeBERTa NLI).

Audit fixes applied:
- `LLMJudge` uses deterministic SHA-256 cache keys (including model and context)
  instead of salted `str(hash(q + ans))`, checks `OPENROUTER_API_KEY`, and raises
  explicit `RuntimeError` on unparseable responses.
- `NLIJudge` dynamically resolves `entailment`/`neutral`/`contradiction` from
  `self.model.config.label2id` instead of assuming fixed index order `[0, 1, 2]`.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from judges import resolve_nli_label_indices


# -------------------------
# GENERATOR (UPGRADE OPTIONAL)
# -------------------------
class Generator:
    def __init__(self, model_name: str = "google/flan-t5-large") -> None:
        self.pipe = pipeline(
            "text2text-generation",
            model=model_name,
            device=0 if self._has_gpu() else -1,
        )

    def _has_gpu(self) -> bool:
        try:
            return torch.cuda.is_available()
        except Exception:
            return False

    def generate(self, q: str, ctx: Sequence[str]) -> str:
        context_str = " ".join(ctx[:5])[:1000]
        prompt = f"""Answer briefly.

Q: {q}
Context: {context_str}

Answer:"""
        return self.pipe(prompt, max_new_tokens=32)[0]["generated_text"].strip()


# -------------------------
# LLM JUDGE (OpenRouter)
# -------------------------
class LLMJudge:
    def __init__(self, model: str = "nvidia/nemotron-3-super") -> None:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set; refusing to initialize remote LLMJudge."
            )
        from openai import OpenAI  # optional: only this remote judge needs it

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        self.model = model
        self.cache: Dict[str, int] = {}

    def _make_key(self, q: str, ctx_str: str, ans: str) -> str:
        payload = "||".join(["openrouter_v2", self.model, q, ctx_str, ans])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def judge(self, q: str, ctx: Sequence[str], ans: str) -> int:
        ctx_str = " ".join(ctx[:3])[:1000]
        prompt = f"""Answer ONLY YES or NO.

Question: {q}
Context: {ctx_str}
Answer: {ans}

Is the answer correct and supported by the context?"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError(f"Empty response from OpenRouter model {self.model}")
        out = content.strip().lower()
        if out.startswith("yes"):
            return 1
        if out.startswith("no"):
            return 0
        raise RuntimeError(
            f"Unparseable response from OpenRouter model {self.model}: {content!r}"
        )

    def judge_cached(self, q: str, ctx: Sequence[str], ans: str) -> int:
        ctx_str = " ".join(ctx[:3])[:1000]
        key = self._make_key(q, ctx_str, ans)
        if key not in self.cache:
            self.cache[key] = self.judge(q, ctx, ans)
        return self.cache[key]


# -------------------------
# SLM JUDGE (NLI-BASED)
# -------------------------
class NLIJudge:
    def __init__(self, model_name: str = "MoritzLaurer/deberta-v3-base-mnli-fever-anli") -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.label_indices = resolve_nli_label_indices(self.model.config.label2id)
        self.model.eval()

    def score(self, q: str, ctx: Sequence[str], ans: str) -> Tuple[float, float]:
        premise = " ".join(ctx[:3])[:500]
        hypothesis = f"The answer to the question '{q}' is '{ans}'"

        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = F.softmax(logits.float(), dim=-1)[0]
        contradiction = probs[self.label_indices["contradiction"]].item()
        neutral = probs[self.label_indices["neutral"]].item()
        entailment = probs[self.label_indices["entailment"]].item()

        uncertainty = 1.0 - max(entailment, neutral, contradiction)
        return float(entailment), float(uncertainty)
