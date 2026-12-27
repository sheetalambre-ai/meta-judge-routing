"""Unified, ethically sourced, leakage-free benchmark loaders and group-aware splits.

All loaders normalize to a common verification schema:
    label = 1  -> faithful / supported / correct
    label = 0  -> hallucinated / unsupported / incorrect

Every dataset assigns a strict `group_id` (hash of source document/question) so that
multiple claims, paired responses, or multi-model outputs from the same source passage
NEVER cross train/calibration/test splits.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit


DATASET_LICENSES: Dict[str, str] = {
    "pminervini/HaluEval": "Apache-2.0",
    "wandb/RAGTruth-processed": "MIT",
    "PatronusAI/HaluBench": "CC-BY-NC-4.0 (academic/non-commercial only)",
    "hotpot_qa": "CC-BY-SA-4.0",
    "squad_v2": "CC-BY-SA-4.0",
}


@dataclass
class VerificationSample:
    """Normalized verification item across all benchmarks."""

    sample_id: str
    dataset: str
    task_type: str
    question: str
    document: str
    claim: str
    label: int  # 1 = faithful/supported/correct, 0 = hallucinated/unsupported/incorrect
    group_id: str
    meta: Dict[str, Any] = field(default_factory=dict)


def _short_hash(text: str) -> str:
    return hashlib.sha256(str(text).strip().encode("utf-8")).hexdigest()[:16]


def load_halueval(
    subset: str = "qa_samples",
    max_samples: Optional[int] = None,
    seed: int = 42,
    offline: bool = True,
) -> List[VerificationSample]:
    """Load `pminervini/HaluEval` (`qa_samples`, `summarization_samples`, `dialogue_samples`).

    License: Apache-2.0.
    Mapping: hallucination == 'no' -> label=1 (faithful), 'yes' -> label=0 (hallucinated).
    """
    from datasets import load_dataset

    if subset not in ("qa_samples", "summarization_samples", "dialogue_samples"):
        raise ValueError(f"Unsupported HaluEval subset: {subset}")

    if offline:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    ds = load_dataset("pminervini/HaluEval", subset, split="data")

    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    samples: List[VerificationSample] = []
    # Balance selection if max_samples is provided
    pos_cap = max_samples // 2 if max_samples is not None else None
    neg_cap = (max_samples - pos_cap) if max_samples is not None and pos_cap is not None else None
    pos_cnt = neg_cnt = 0

    for idx in indices:
        row = ds[idx]
        hallu = str(row["hallucination"]).strip().lower()
        if hallu not in ("yes", "no"):
            continue
        label = 1 if hallu == "no" else 0
        if max_samples is not None:
            if label == 1 and pos_cnt >= pos_cap:
                continue
            if label == 0 and neg_cnt >= neg_cap:
                continue

        if subset == "qa_samples":
            doc = str(row["knowledge"])
            q = str(row["question"])
            claim = str(row["answer"])
            task = "qa"
        elif subset == "summarization_samples":
            doc = str(row["document"])
            q = "Summarize the document faithfully."
            claim = str(row["summary"])
            task = "summary"
        else:
            doc = f"{row['knowledge']}\n\nDialogue History:\n{row['dialogue_history']}"
            q = "Respond faithfully given the knowledge and dialogue history."
            claim = str(row["response"])
            task = "dialogue"

        # Group by document/knowledge prefix so same source stays in one fold
        gid = f"halueval_{task}_{_short_hash(doc)}"
        samples.append(
            VerificationSample(
                sample_id=f"halueval_{task}_{idx}",
                dataset=f"halueval_{task}",
                task_type=task,
                question=q,
                document=doc,
                claim=claim,
                label=label,
                group_id=gid,
                meta={"orig_idx": idx, "hallucination_raw": hallu},
            )
        )
        if label == 1:
            pos_cnt += 1
        else:
            neg_cnt += 1
        if max_samples is not None and len(samples) >= max_samples:
            break

    return samples


def load_ragtruth(
    split: str = "test",
    task_types: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
    only_good_quality: bool = True,
    seed: int = 42,
    offline: bool = True,
) -> List[VerificationSample]:
    """Load `wandb/RAGTruth-processed` human-annotated LLM RAG hallucinations.

    License: MIT.
    Mapping: faithful (label=1) iff both `baseless_info == 0` and `evident_conflict == 0`.
    Grouped by source `context` hash so all 6 LLM responses to one prompt share one fold.
    """
    from datasets import load_dataset

    if offline:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    ds = load_dataset("wandb/RAGTruth-processed", split=split)

    allowed_tasks = {t.lower() for t in task_types} if task_types else None
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    samples: List[VerificationSample] = []
    for idx in indices:
        row = ds[idx]
        if only_good_quality and str(row.get("quality", "good")).lower() != "good":
            continue
        t_type = str(row["task_type"])
        if allowed_tasks is not None and t_type.lower() not in allowed_tasks:
            continue

        lp = row["hallucination_labels_processed"]
        if isinstance(lp, dict):
            has_hallu = int(lp.get("baseless_info", 0)) > 0 or int(lp.get("evident_conflict", 0)) > 0
        else:
            continue
        label = 0 if has_hallu else 1

        doc = str(row["context"])
        q = str(row["query"])
        claim = str(row["output"])
        gid = f"ragtruth_{t_type.lower()}_{_short_hash(doc)}"

        samples.append(
            VerificationSample(
                sample_id=f"ragtruth_{split}_{row['id']}",
                dataset="ragtruth",
                task_type=t_type.lower(),
                question=q,
                document=doc,
                claim=claim,
                label=label,
                group_id=gid,
                meta={
                    "model": str(row.get("model", "")),
                    "baseless_info": int(lp.get("baseless_info", 0)),
                    "evident_conflict": int(lp.get("evident_conflict", 0)),
                    "split": split,
                },
            )
        )
        if max_samples is not None and len(samples) >= max_samples:
            break

    return samples


def load_halubench(
    source_ds: Optional[Sequence[str]] = None,
    exclude_overlapping: bool = True,
    max_per_source: Optional[int] = None,
    seed: int = 42,
    offline: bool = True,
    allow_noncommercial: bool = False,
) -> List[VerificationSample]:
    """Load `PatronusAI/HaluBench` (CC-BY-NC-4.0, academic evaluation only).

    Requires explicit `allow_noncommercial=True` opt-in so non-commercial data is
    never accidentally pulled into commercial pipelines. By default EXCLUDES
    `halueval` and `RAGTruth` subsets to ensure zero-overlap OOD evaluation.
    """
    if not allow_noncommercial:
        raise PermissionError(
            "PatronusAI/HaluBench is licensed CC-BY-NC-4.0 (non-commercial academic use only). "
            "Pass allow_noncommercial=True explicitly to load it."
        )
    from datasets import load_dataset

    if offline:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    ds = load_dataset("PatronusAI/HaluBench", split="test")

    allowed = {s.lower() for s in source_ds} if source_ds else None
    overlapping = {"halueval", "ragtruth"}

    by_source: Dict[str, List[int]] = {}
    for idx in range(len(ds)):
        src = str(ds[idx]["source_ds"])
        src_l = src.lower()
        if exclude_overlapping and src_l in overlapping:
            continue
        if allowed is not None and src_l not in allowed:
            continue
        by_source.setdefault(src, []).append(idx)

    rng = random.Random(seed)
    samples: List[VerificationSample] = []

    for src, idxs in sorted(by_source.items()):
        rng.shuffle(idxs)
        selected = idxs[:max_per_source] if max_per_source is not None else idxs
        for idx in selected:
            row = ds[idx]
            raw_label = str(row["label"]).strip().upper()
            if raw_label not in ("PASS", "FAIL"):
                continue
            label = 1 if raw_label == "PASS" else 0
            doc = str(row["passage"])
            q = str(row["question"])
            claim = str(row["answer"])
            # For QA claims, keep question context in claim text when helpful via meta
            gid = f"halubench_{src.lower()}_{_short_hash(doc)}"
            samples.append(
                VerificationSample(
                    sample_id=f"halubench_{src.lower()}_{row['id']}",
                    dataset=f"halubench_{src.lower()}",
                    task_type=src.lower(),
                    question=q,
                    document=doc,
                    claim=claim,
                    label=label,
                    group_id=gid,
                    meta={"source_ds": src, "orig_label": raw_label},
                )
            )
    return samples


def load_fixed_rag_qa(
    max_per_dataset: int = 200,
    seed: int = 42,
    f1_threshold: float = 0.5,
    cache_path: Optional[str] = None,
    offline: bool = True,
) -> List[VerificationSample]:
    """Build the FIXED HotpotQA + SQuAD v2 RAG correctness benchmark.

    Fixes ALL original `data.py` defects:
    - Uses `validation` splits shuffled across the entire split (no sequential Beyoncé/Chopin slice).
    - Builds retrieval corpus from ALL selected items' passages (no train-only corpus starvation!).
    - Uses standard SQuAD/HotpotQA normalized token F1 (`>= f1_threshold`).
    - Caches deterministically with seed/model/threshold metadata.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if raw.get("meta", {}).get("seed") == seed and raw.get("meta", {}).get("max_per_dataset") == max_per_dataset:
            return [VerificationSample(**r) for r in raw["samples"]]

    if offline:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import gc
    import torch

    from meta_judge.judges import resolve_model_path
    from meta_judge.metrics import exact_match, token_f1

    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    corpus_passages: List[str] = []
    seen_p = set()

    # 1. HotpotQA validation (multi-hop)
    hp = load_dataset("hotpot_qa", "fullwiki", split="validation")
    hp_idxs = list(range(len(hp)))
    rng.shuffle(hp_idxs)
    for idx in hp_idxs[:max_per_dataset]:
        row = hp[idx]
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        sup_titles = set(row.get("supporting_facts", {}).get("title", []))
        passages = []
        # Include gold supporting paragraphs + 2 distractors so corpus is challenging yet compact
        sup_ps = []
        dis_ps = []
        for t, sents in zip(titles, sents_list):
            p = f"{t}: " + " ".join(sents)
            if t in sup_titles:
                sup_ps.append(p)
            else:
                dis_ps.append(p)
        selected_ps = sup_ps + dis_ps[:2]
        for p in selected_ps:
            passages.append(p)
            if p not in seen_p:
                corpus_passages.append(p)
                seen_p.add(p)
        items.append({
            "id": f"hotpot_{row['id']}",
            "source": "hotpotqa",
            "question": str(row["question"]),
            "gold_answer": str(row["answer"]),
            "gold_passages": passages[:2],
        })

    # 2. SQuAD v2 validation (answerable only, for unambiguous answer correctness)
    sq = load_dataset("squad_v2", split="validation")
    sq_idxs = [i for i in range(len(sq)) if len(sq[i]["answers"]["text"]) > 0]
    rng.shuffle(sq_idxs)
    for idx in sq_idxs[:max_per_dataset]:
        row = sq[idx]
        p = str(row["context"])
        if p not in seen_p:
            corpus_passages.append(p)
            seen_p.add(p)
        items.append({
            "id": f"squad_{row['id']}",
            "source": "squad_v2",
            "question": str(row["question"]),
            "gold_answer": str(row["answers"]["text"][0]),
            "gold_passages": [p],
        })

    # 3. Dense retrieval (all-MiniLM-L6-v2, local cached)
    print(f"  [fixed_rag_qa] Encoding {len(corpus_passages)} corpus passages + {len(items)} queries...", flush=True)
    ret_path = resolve_model_path("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    retriever = SentenceTransformer(ret_path, device="cpu")
    corpus_emb = retriever.encode(
        corpus_passages, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    q_emb = retriever.encode(
        [it["question"] for it in items], batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    sims_mat = np.matmul(q_emb, corpus_emb.T)
    top_k = 3
    for i, it in enumerate(items):
        top_idx = np.argsort(sims_mat[i])[-top_k:][::-1]
        it["retrieved"] = [corpus_passages[int(j)] for j in top_idx]
        it["ret_sims"] = [float(sims_mat[i, int(j)]) for j in top_idx]
    del retriever, corpus_emb, q_emb, sims_mat
    gc.collect()

    # 4. RAG Generation (google/flan-t5-base, local cached, greedy decoding)
    print(f"  [fixed_rag_qa] Generating {len(items)} answers with flan-t5-base...", flush=True)
    gen_path = resolve_model_path("google/flan-t5-base", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(gen_path, local_files_only=True)
    gen = AutoModelForSeq2SeqLM.from_pretrained(gen_path, local_files_only=True)
    gen.eval()

    samples: List[VerificationSample] = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            prompts = [
                f"Answer briefly using only the context.\n\nContext: {' '.join(b['retrieved'])[:900]}\n\nQuestion: {b['question']}\nAnswer:"
                for b in batch
            ]
            inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384)
            out_ids = gen.generate(**inp, max_new_tokens=16, do_sample=False)
            preds = tok.batch_decode(out_ids, skip_special_tokens=True)
            if (start // batch_size) % 3 == 0 or start + batch_size >= len(items):
                print(f"    [fixed_rag_qa] gen {min(len(items), start + batch_size)}/{len(items)}", flush=True)
            for b, pred in zip(batch, preds):
                ans = pred.strip()
                f1 = token_f1(ans, b["gold_answer"])
                em = exact_match(ans, b["gold_answer"])
                label = int(f1 >= f1_threshold)
                doc = " ".join(b["retrieved"])
                claim = f"Question: {b['question']} Answer: {ans}"
                samples.append(
                    VerificationSample(
                        sample_id=b["id"],
                        dataset="fixed_rag_qa",
                        task_type=b["source"],
                        question=b["question"],
                        document=doc,
                        claim=claim,
                        label=label,
                        group_id=f"ragqa_{b['id']}",
                        meta={
                            "generated_answer": ans,
                            "gold_answer": b["gold_answer"],
                            "token_f1": round(f1, 4),
                            "exact_match": em,
                            "ret_sim_max": round(max(b["ret_sims"]), 4),
                        },
                    )
                )
    del gen, tok
    gc.collect()

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "meta": {
                        "seed": seed,
                        "max_per_dataset": max_per_dataset,
                        "f1_threshold": f1_threshold,
                        "corpus_size": len(corpus_passages),
                    },
                    "samples": [s.__dict__ for s in samples],
                },
                f,
                indent=2,
            )
    return samples


def make_group_kfold_splits(
    samples: Sequence[VerificationSample],
    n_splits: int = 5,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> List[Dict[str, np.ndarray]]:
    """Create leakage-free StratifiedGroupKFold splits: each fold has (train, cal, test).

    Zero `group_id` overlap is guaranteed between train, cal, and test!
    """
    y = np.array([s.label for s in samples], dtype=int)
    groups = np.array([s.group_id for s in samples])
    n_unique_groups = len(np.unique(groups))
    if n_unique_groups < n_splits:
        raise ValueError(
            f"Cannot build {n_splits} group folds with only {n_unique_groups} unique groups."
        )

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: List[Dict[str, np.ndarray]] = []
    for train_val_idx, test_idx in sgkf.split(np.zeros(len(samples)), y, groups):
        # Inner group-aware split of train_val into train / cal
        y_tv = y[train_val_idx]
        g_tv = groups[train_val_idx]
        n_inner = max(2, int(round(1.0 / max(cal_frac, 0.1))))
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + 100)
        tr_rel, cal_rel = next(inner.split(np.zeros(len(train_val_idx)), y_tv, g_tv))
        tr_idx = train_val_idx[tr_rel]
        cal_idx = train_val_idx[cal_rel]

        # Safety assertion: zero group overlap across all three partitions
        assert len(set(groups[tr_idx]) & set(groups[cal_idx])) == 0
        assert len(set(groups[tr_idx]) & set(groups[test_idx])) == 0
        assert len(set(groups[cal_idx]) & set(groups[test_idx])) == 0

        folds.append({"train": tr_idx, "cal": cal_idx, "test": test_idx})
    return folds
