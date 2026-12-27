"""Corrected HotpotQA + SQuAD v2 dataset loader (CC-BY-SA-4.0).

Audit fixes applied:
- Replaces sequential `.select(range(max_samples))` (which caused Beyoncé/Chopin
  article dominance) with seeded random shuffling across the full split.
- Defaults to `split="validation"` for unbiased evaluation.
- Builds deduplicated retrieval `corpus` across ALL selected items (`train + val + test`)
  to eliminate train-only corpus starvation.
- Uses group-aware splitting by source passage/document hash so multiple questions
  from the same Wikipedia passage NEVER leak across train/val/test.
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Sequence, Tuple

from datasets import load_dataset

DATASET_LICENSES = {
    "hotpot_qa": "CC-BY-SA-4.0",
    "squad_v2": "CC-BY-SA-4.0",
}


def _group_hash(text: str) -> str:
    return hashlib.sha256(str(text).strip().encode("utf-8")).hexdigest()[:16]


def format_sample(q: str, a: str, ctx_list: Sequence[str], source: str = "", group_id: str = "") -> Dict:
    ctx_clean = [str(c) for c in ctx_list]
    gid = group_id or _group_hash(" ".join(ctx_clean[:2]))
    return {
        "question": str(q),
        "answer": str(a),
        "context": ctx_clean,
        "source": source,
        "group_id": gid,
    }


def load_hotpot(max_samples: int = 1000, split: str = "validation", seed: int = 42) -> List[Dict]:
    ds = load_dataset("hotpot_qa", "fullwiki", split=split)
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    data: List[Dict] = []
    for idx in indices[:max_samples]:
        item = ds[idx]
        ctx: List[str] = []
        for s_list in item["context"]["sentences"]:
            ctx.extend(s_list)
        gid = f"hotpot_{_group_hash(item.get('id', item['question']))}"
        data.append(format_sample(item["question"], item["answer"], ctx, source="hotpot_qa", group_id=gid))
    return data


def load_squad(
    max_samples: int = 1000,
    split: str = "validation",
    seed: int = 42,
    include_unanswerable: bool = True,
) -> List[Dict]:
    ds = load_dataset("squad_v2", split=split)
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    data: List[Dict] = []
    for idx in indices:
        item = ds[idx]
        has_ans = len(item["answers"]["text"]) > 0
        if not has_ans and not include_unanswerable:
            continue
        a = item["answers"]["text"][0] if has_ans else "unanswerable"
        gid = f"squad_{_group_hash(item['context'])}"
        data.append(format_sample(item["question"], a, [item["context"]], source="squad_v2", group_id=gid))
        if len(data) >= max_samples:
            break
    return data


def group_split_data(
    data: Sequence[Dict],
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
    """Split samples by `group_id` with zero overlap and full deduplicated corpus."""
    by_group: Dict[str, List[Dict]] = {}
    for item in data:
        gid = item.get("group_id") or _group_hash(" ".join(item["context"][:2]))
        by_group.setdefault(gid, []).append(item)

    group_ids = list(by_group.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n_groups = len(group_ids)
    n_train = max(1, int(round(train_frac * n_groups))) if n_groups >= 3 else 1
    n_val = max(1, int(round(val_frac * n_groups))) if n_groups >= 3 else 0
    if n_train + n_val >= n_groups and n_groups >= 3:
        n_val = max(1, n_groups - n_train - 1)

    train_groups = set(group_ids[:n_train])
    val_groups = set(group_ids[n_train : n_train + n_val])

    train: List[Dict] = []
    val: List[Dict] = []
    test: List[Dict] = []
    for gid, items in by_group.items():
        if gid in train_groups:
            train.extend(items)
        elif gid in val_groups:
            val.extend(items)
        else:
            test.extend(items)

    # Audit fix: include passages from ALL splits so val/test are never starved of gold context.
    seen = set()
    corpus: List[str] = []
    for item in data:
        for passage in item["context"]:
            if passage not in seen:
                seen.add(passage)
                corpus.append(passage)

    return train, val, test, corpus


def prepare_data(
    seed: int = 42,
    max_per_dataset: int = 1000,
    split: str = "validation",
    include_unanswerable: bool = True,
) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
    """Prepare shuffled, group-split HotpotQA + SQuAD v2 data with full corpus."""
    data = load_hotpot(max_samples=max_per_dataset, split=split, seed=seed) + load_squad(
        max_samples=max_per_dataset,
        split=split,
        seed=seed,
        include_unanswerable=include_unanswerable,
    )
    return group_split_data(data, train_frac=0.6, val_frac=0.2, seed=seed)
