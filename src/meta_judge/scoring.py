"""Pinned judge models and sentence-level scoring, shared by the experiments and the live cascade.

Both judges read identical text: the NLI tokenizer cuts every document into overlapping windows that
fit beside the claim, and both judges score the same (window, sentence) pairs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch

# judge -> (model, pinned revision). "nli" is Tier 1 and "minicheck" is Tier 2.
MODELS = {
    "nli": ("MoritzLaurer/deberta-v3-base-mnli-fever-anli", "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"),
    "minicheck": ("lytang/MiniCheck-DeBERTa-v3-Large", "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb"),
}
LOGIT_ORDER = {"nli": ["entail", "neutral", "contra"], "minicheck": ["unsupported", "supported"]}
MODEL_FILES = ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin"]
MAX_TOKENS = 512


@dataclass
class Judge:
    model: Any
    tokenizer: Any
    device: str
    columns: List[int]  # the model's output columns, in `LOGIT_ORDER`


def model_path(name: str, download: bool = False) -> str:
    """Local folder of the pinned model. Downloads it only when `download` is true."""
    from huggingface_hub import snapshot_download

    model_id, revision = MODELS[name]
    return snapshot_download(model_id, revision=revision, local_files_only=not download,
                             allow_patterns=MODEL_FILES)


def nli_columns(label2id: Dict[str, int]) -> List[int]:
    """Columns for entailment, neutral and contradiction, looked up by name.

    The prototype assumed an order, read "contradiction" as "supported" and scored below chance.
    """
    lowered = {str(k).strip().lower(): int(v) for k, v in label2id.items()}
    try:
        return [lowered[name] for name in ("entailment", "neutral", "contradiction")]
    except KeyError as missing:
        raise ValueError(f"the model has no {missing} label: {label2id}") from None


def load_judge(name: str, download: bool = False) -> Judge:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = model_path(name, download)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=os.path.exists(os.path.join(path, "model.safetensors")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    columns = nli_columns(model.config.label2id) if name == "nli" else [0, 1]
    return Judge(model.to(device).eval(), AutoTokenizer.from_pretrained(path, local_files_only=True), device, columns)


def score_pairs(judge: Judge, pairs, batch_size: int):
    """Return logits, token counts and the number of truncated pairs, in the order of `pairs`."""
    by_length = sorted(range(len(pairs)), key=lambda j: len(pairs[j][3]) + len(pairs[j][4]))
    logits = np.zeros((len(pairs), len(judge.columns)))
    tokens = np.zeros(len(pairs), dtype=int)
    n_truncated = 0
    for start in range(0, len(by_length), batch_size):
        idx = by_length[start:start + batch_size]
        chunks, claims = [pairs[j][3] for j in idx], [pairs[j][4] for j in idx]
        full = judge.tokenizer(chunks, claims, truncation=False)["input_ids"]
        n_truncated += sum(len(ids) > MAX_TOKENS for ids in full)
        enc = judge.tokenizer(chunks, claims, return_tensors="pt", padding=True, truncation=True,
                              max_length=MAX_TOKENS).to(judge.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=judge.device == "cuda"):
            batch = judge.model(**enc).logits.float().cpu().numpy()
        if not np.isfinite(batch).all():
            raise RuntimeError(f"Non-finite logits in the batch starting at {start}")
        logits[idx] = batch[:, judge.columns]
        tokens[idx] = enc["attention_mask"].sum(1).cpu().numpy()
    return logits, tokens, n_truncated
