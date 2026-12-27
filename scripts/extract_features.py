"""Incremental, resumable, length-sorted CPU feature & judge extraction.

Runs strictly offline using locally cached open-source models and datasets.
Loads ONE neural model at a time and checkpoints every batch group to disk so
long CPU runs are fully resumable.

Usage:
    python scripts/extract_features.py --datasets halueval_qa ragtruth halueval_summary halubench_ood fixed_rag_qa
    python scripts/extract_features.py --datasets halueval_qa fixed_rag_qa --only-qwen
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

# Allow running directly without editable install
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np

from meta_judge.data import (
    VerificationSample,
    load_fixed_rag_qa,
    load_halubench,
    load_halueval,
    load_ragtruth,
)
from meta_judge.features import (
    compute_bi_encoder_cosines,
    compute_cross_encoder_logits,
)
from meta_judge.judges import (
    GenerativeSLMJudge,
    JudgeOutput,
    MiniCheckJudge,
    NLIJudge,
)


DATASET_BUILDERS = {
    "halueval_qa": lambda seed: load_halueval("qa_samples", max_samples=400, seed=seed, offline=True),
    "ragtruth": lambda seed: _load_balanced_ragtruth(per_task=150, seed=seed),
    "halueval_summary": lambda seed: load_halueval("summarization_samples", max_samples=300, seed=seed, offline=True),
    "halubench_ood": lambda seed: load_halubench(
        source_ds=["DROP", "pubmedQA", "FinanceBench", "covidQA"],
        exclude_overlapping=True,
        max_per_source=100,
        seed=seed,
        offline=True,
        allow_noncommercial=True,  # Academic-only non-commercial evaluation (CC-BY-NC-4.0)
    ),
    "fixed_rag_qa": lambda seed: load_fixed_rag_qa(
        max_per_dataset=150,
        seed=seed,
        f1_threshold=0.5,
        cache_path=os.path.join(_ROOT, "cache", "extracted", "fixed_rag_qa_raw.json"),
        offline=True,
    ),
}


def _load_balanced_ragtruth(per_task: int = 150, seed: int = 42) -> List[VerificationSample]:
    """Load 150 QA + 150 Summary + 150 Data2txt grouped cleanly by context hash."""
    out: List[VerificationSample] = []
    for task in ("QA", "Summary", "Data2txt"):
        part = load_ragtruth(
            split="test", task_types=[task], max_samples=per_task, only_good_quality=True, seed=seed, offline=True
        )
        out.extend(part)
    return out


def build_eval_claim(s: VerificationSample) -> str:
    """Format short QA claims with their question so NLI/fact-checkers have full context."""
    q = (s.question or "").strip()
    c = (s.claim or "").strip()
    if s.task_type in ("summary", "data2txt", "dialogue"):
        return c
    if q and f"question:" not in c.lower():
        return f"Question: {q} Answer: {c}"
    return c


def _cache_path(out_dir: str, ds_name: str) -> str:
    return os.path.join(out_dir, f"{ds_name}.json")


def _load_or_init_cache(out_dir: str, ds_name: str, seed: int) -> Dict[str, Any]:
    path = _cache_path(out_dir, ds_name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"\n[{ds_name}] Loading samples (seed={seed})...", flush=True)
    samples = DATASET_BUILDERS[ds_name](seed)
    pos = sum(s.label for s in samples)
    print(f"[{ds_name}] Loaded {len(samples)} samples (pos={pos}, neg={len(samples)-pos})", flush=True)
    data = {
        "dataset": ds_name,
        "seed": seed,
        "samples": [s.__dict__ for s in samples],
        "eval_claims": [build_eval_claim(s) for s in samples],
        "stages": {},
    }
    _save_cache(out_dir, ds_name, data)
    return data


def _save_cache(out_dir: str, ds_name: str, data: Dict[str, Any]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = _cache_path(out_dir, ds_name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _out_to_dict(o: JudgeOutput) -> Dict[str, Any]:
    return {
        "prob_positive": float(o.prob_positive),
        "logits": [float(x) for x in o.logits],
        "pred": int(o.pred),
        "latency_ms": float(o.latency_ms),
        "input_tokens": int(o.input_tokens),
        "extra": {k: float(v) for k, v in o.extra.items()},
    }


def _length_sorted_order(docs: Sequence[str], claims: Sequence[str]) -> List[int]:
    return sorted(range(len(docs)), key=lambda i: len(str(docs[i])) + len(str(claims[i])))


def run_nli_stage(out_dir: str, ds_names: Sequence[str], seed: int, batch_size: int = 16) -> None:
    todo = []
    for ds in ds_names:
        data = _load_or_init_cache(out_dir, ds, seed)
        if "nli" not in data["stages"]:
            todo.append(ds)
    if not todo:
        print("[stage:nli] All datasets already cached.", flush=True)
        return

    print("\n=== STAGE: NLI (MoritzLaurer/deberta-v3-base-mnli-fever-anli) ===", flush=True)
    judge = NLIJudge(local_files_only=True, chunk_words=280, chunk_stride=200)
    print(f"  Resolved label2id indices: {judge.label_indices}", flush=True)
    for ds in todo:
        data = _load_or_init_cache(out_dir, ds, seed)
        docs = [s["document"] for s in data["samples"]]
        claims = data["eval_claims"]
        order = _length_sorted_order(docs, claims)
        t0 = time.perf_counter()
        outs_sorted = judge.score_batch(
            [docs[i] for i in order],
            [claims[i] for i in order],
            batch_size=batch_size,
        )
        outs = [None] * len(docs)
        for pos, orig_i in enumerate(order):
            outs[orig_i] = _out_to_dict(outs_sorted[pos])
        dt = time.perf_counter() - t0
        data["stages"]["nli"] = outs
        data["nli_wall_s"] = round(dt, 2)
        _save_cache(out_dir, ds, data)
        print(f"  [{ds}] NLI done: {len(docs)} samples in {dt:.1f}s ({dt*1000/len(docs):.1f} ms/sample)", flush=True)
    del judge
    gc.collect()


def run_aux_stage(out_dir: str, ds_names: Sequence[str], seed: int) -> None:
    todo_ce = []
    todo_bi = []
    for ds in ds_names:
        data = _load_or_init_cache(out_dir, ds, seed)
        if "ce_logits" not in data["stages"]:
            todo_ce.append(ds)
        if "bi_cosines" not in data["stages"]:
            todo_bi.append(ds)

    if todo_ce:
        print("\n=== STAGE: CROSS-ENCODER (ms-marco-MiniLM-L-6-v2) ===", flush=True)
        for ds in todo_ce:
            data = _load_or_init_cache(out_dir, ds, seed)
            docs = [s["document"] for s in data["samples"]]
            claims = data["eval_claims"]
            order = _length_sorted_order(docs, claims)
            t0 = time.perf_counter()
            ce_sorted = compute_cross_encoder_logits(
                [docs[i] for i in order], [claims[i] for i in order], batch_size=32, local_files_only=True
            )
            ce = np.zeros(len(docs), dtype=np.float64)
            for pos, orig_i in enumerate(order):
                ce[orig_i] = float(ce_sorted[pos])
            dt = time.perf_counter() - t0
            data["stages"]["ce_logits"] = ce.tolist()
            data["ce_wall_s"] = round(dt, 2)
            _save_cache(out_dir, ds, data)
            print(f"  [{ds}] CE done: {len(docs)} samples in {dt:.1f}s", flush=True)
    else:
        print("[stage:ce] All datasets already cached.", flush=True)

    if todo_bi:
        print("\n=== STAGE: BI-ENCODER (BAAI/bge-small-en-v1.5) ===", flush=True)
        for ds in todo_bi:
            data = _load_or_init_cache(out_dir, ds, seed)
            docs = [s["document"] for s in data["samples"]]
            claims = data["eval_claims"]
            t0 = time.perf_counter()
            sims = compute_bi_encoder_cosines(docs, claims, batch_size=64, local_files_only=True)
            dt = time.perf_counter() - t0
            data["stages"]["bi_cosines"] = [float(x) for x in sims]
            data["bi_wall_s"] = round(dt, 2)
            _save_cache(out_dir, ds, data)
            print(f"  [{ds}] BGE done: {len(docs)} samples in {dt:.1f}s", flush=True)
    else:
        print("[stage:bi] All datasets already cached.", flush=True)


def run_minicheck_stage(
    out_dir: str,
    ds_names: Sequence[str],
    seed: int,
    batch_size: int = 8,
    max_chunks_cap: int = 2,
    checkpoint_every: int = 100,
) -> None:
    """Extract MiniCheck-DeBERTa-v3-Large with incremental checkpointing."""
    todo = []
    for ds in ds_names:
        data = _load_or_init_cache(out_dir, ds, seed)
        existing = data["stages"].get("minicheck")
        if existing is None or any(x is None for x in existing):
            todo.append(ds)
    if not todo:
        print("[stage:minicheck] All datasets already cached.", flush=True)
        return

    print("\n=== STAGE: MINICHECK (lytang/MiniCheck-DeBERTa-v3-Large) ===", flush=True)
    # Cap doc words gently via chunk_words=350 + truncating very long docs to 2 chunks
    # so halueval_summary doesn't explode CPU time on outlier 3000-word news articles.
    judge = MiniCheckJudge(pos_idx=1, local_files_only=True, chunk_words=320, chunk_stride=240)
    max_words_allowed = 320 + (max_chunks_cap - 1) * 240

    for ds in todo:
        data = _load_or_init_cache(out_dir, ds, seed)
        n = len(data["samples"])
        docs = [s["document"] for s in data["samples"]]
        claims = data["eval_claims"]
        # Trim only extreme outlier documents (> max_words_allowed words) deterministically
        docs_trimmed = [" ".join(str(d).split()[:max_words_allowed]) for d in docs]

        arr: List[Optional[Dict[str, Any]]] = data["stages"].get("minicheck") or [None] * n
        missing = [i for i in range(n) if arr[i] is None]
        # Length-sort missing indices for fast CPU batching
        missing.sort(key=lambda i: len(docs_trimmed[i]) + len(claims[i]))
        print(f"  [{ds}] MiniCheck: {len(missing)}/{n} remaining (batch={batch_size})", flush=True)

        t0 = time.perf_counter()
        done_now = 0
        for start in range(0, len(missing), checkpoint_every):
            chunk_idx = missing[start : start + checkpoint_every]
            outs = judge.score_batch(
                [docs_trimmed[i] for i in chunk_idx],
                [claims[i] for i in chunk_idx],
                batch_size=batch_size,
            )
            for orig_i, o in zip(chunk_idx, outs):
                arr[orig_i] = _out_to_dict(o)
            done_now += len(chunk_idx)
            dt = time.perf_counter() - t0
            rate = dt / done_now
            eta = rate * (len(missing) - done_now)
            data["stages"]["minicheck"] = arr
            data["minicheck_wall_s"] = round(dt, 2)
            _save_cache(out_dir, ds, data)
            print(
                f"    [{ds}] {done_now}/{len(missing)} done | {dt:.1f}s elapsed | "
                f"{rate*1000:.0f} ms/s | ETA {eta:.0f}s",
                flush=True,
            )

    del judge
    gc.collect()


def run_qwen_stage(
    out_dir: str,
    ds_names: Sequence[str],
    seed: int,
    max_length: int = 512,
    max_samples_per_ds: Optional[int] = None,
    checkpoint_every: int = 40,
) -> None:
    """Extract Qwen2.5-1.5B-Instruct single-forward-pass Yes/No log-odds (separate process)."""
    todo = []
    for ds in ds_names:
        data = _load_or_init_cache(out_dir, ds, seed)
        n = len(data["samples"])
        target_n = min(n, max_samples_per_ds) if max_samples_per_ds else n
        existing = data["stages"].get("qwen")
        if existing is None or any(existing[i] is None for i in range(target_n)):
            todo.append(ds)
    if not todo:
        print("[stage:qwen] All requested datasets already cached.", flush=True)
        return

    print("\n=== STAGE: QWEN (Qwen/Qwen2.5-1.5B-Instruct, float32) ===", flush=True)
    judge = GenerativeSLMJudge(dtype="float32", max_length=max_length, local_files_only=True)

    for ds in todo:
        data = _load_or_init_cache(out_dir, ds, seed)
        n = len(data["samples"])
        target_n = min(n, max_samples_per_ds) if max_samples_per_ds else n
        docs = [s["document"] for s in data["samples"]]
        claims = data["eval_claims"]

        arr: List[Optional[Dict[str, Any]]] = data["stages"].get("qwen") or [None] * n
        missing = [i for i in range(target_n) if arr[i] is None]
        print(f"  [{ds}] Qwen2.5-1.5B: {len(missing)}/{target_n} remaining (max_len={max_length})", flush=True)

        t0 = time.perf_counter()
        done_now = 0
        for start in range(0, len(missing), checkpoint_every):
            chunk_idx = missing[start : start + checkpoint_every]
            outs = judge.score_batch([docs[i] for i in chunk_idx], [claims[i] for i in chunk_idx])
            for orig_i, o in zip(chunk_idx, outs):
                arr[orig_i] = _out_to_dict(o)
            done_now += len(chunk_idx)
            dt = time.perf_counter() - t0
            rate = dt / done_now
            eta = rate * (len(missing) - done_now)
            data["stages"]["qwen"] = arr
            data["qwen_wall_s"] = round(dt, 2)
            _save_cache(out_dir, ds, data)
            print(
                f"    [{ds}] {done_now}/{len(missing)} done | {dt:.1f}s elapsed | "
                f"{rate*1000:.0f} ms/s | ETA {eta:.0f}s",
                flush=True,
            )

    del judge
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["halueval_qa", "ragtruth", "halueval_summary", "halubench_ood", "fixed_rag_qa"],
    )
    parser.add_argument("--out-dir", default=os.path.join(_ROOT, "cache", "extracted"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-qwen", action="store_true")
    parser.add_argument("--skip-minicheck", action="store_true")
    parser.add_argument("--qwen-max-samples", type=int, default=None)
    parser.add_argument("--qwen-max-length", type=int, default=512)
    args = parser.parse_args()

    if args.only_qwen:
        run_qwen_stage(
            args.out_dir,
            args.datasets,
            args.seed,
            max_length=args.qwen_max_length,
            max_samples_per_ds=args.qwen_max_samples,
        )
        return

    run_nli_stage(args.out_dir, args.datasets, args.seed, batch_size=16)
    run_aux_stage(args.out_dir, args.datasets, args.seed)
    if not args.skip_minicheck:
        run_minicheck_stage(args.out_dir, args.datasets, args.seed, batch_size=8)
    print("\nFeature/judge extraction complete!", flush=True)


if __name__ == "__main__":
    main()
