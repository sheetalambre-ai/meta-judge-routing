"""Sentence-level judge scoring, shared by the offline experiments and the live cascade.

Both judges read identical text: the NLI tokenizer cuts every document into overlapping windows that
fit beside the claim, and both judges score the same (window, sentence) pairs.
"""

from __future__ import annotations

import numpy as np
import torch

from meta_judge.judges import MiniCheckJudge, NLIJudge

# judge -> (model, pinned revision). "nli" is Tier 1 and "minicheck" is Tier 2.
MODELS = {
    "nli": ("MoritzLaurer/deberta-v3-base-mnli-fever-anli", "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"),
    "minicheck": ("lytang/MiniCheck-DeBERTa-v3-Large", "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb"),
}
LOGIT_ORDER = {"nli": ["entail", "neutral", "contra"], "minicheck": ["unsupported", "supported"]}
MODEL_FILES = ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin"]


def model_path(name, download=False):
    """Local folder of the pinned model. Downloads it only when `download` is true."""
    from huggingface_hub import snapshot_download

    model_id, revision = MODELS[name]
    return snapshot_download(model_id, revision=revision, local_files_only=not download,
                             allow_patterns=MODEL_FILES)


def load_judge(name, download=False):
    """Return the judge and the model's column order for `LOGIT_ORDER[name]`."""
    if name == "nli":
        judge = NLIJudge(model_id=model_path(name, download))
        idx = judge.label_indices
        return judge, [idx["entailment"], idx["neutral"], idx["contradiction"]]
    judge = MiniCheckJudge(model_id=model_path(name, download))
    return judge, [judge.neg_idx, judge.pos_idx]


def score_pairs(judge, columns, pairs, batch_size):
    """Return logits, token counts and the number of truncated pairs, in the order of `pairs`."""
    use_amp = str(judge.device).startswith("cuda")
    by_length = sorted(range(len(pairs)), key=lambda j: len(pairs[j][3]) + len(pairs[j][4]))
    logits = np.zeros((len(pairs), len(columns)))
    tokens = np.zeros(len(pairs), dtype=int)
    n_truncated = 0
    for start in range(0, len(by_length), batch_size):
        idx = by_length[start:start + batch_size]
        chunks, claims = [pairs[j][3] for j in idx], [pairs[j][4] for j in idx]
        full = judge.tokenizer(chunks, claims, truncation=False)["input_ids"]
        n_truncated += sum(len(ids) > judge.max_length for ids in full)
        enc = judge.tokenizer(chunks, claims, return_tensors="pt", padding=True, truncation=True,
                              max_length=judge.max_length).to(judge.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            batch = judge.model(**enc).logits.float().cpu().numpy()
        if not np.isfinite(batch).all():
            raise RuntimeError(f"Non-finite logits in the batch starting at {start}")
        logits[idx] = batch[:, columns]
        tokens[idx] = enc["attention_mask"].sum(1).cpu().numpy()
    return logits, tokens, n_truncated
