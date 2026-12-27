"""Fast, resumable, offline pilot extraction reusing already-cached NLI & RAG outputs.

Creates 3 dedicated pilot caches in `cache/extracted/pilot_*.json`:
- `pilot_halueval_qa`: 400 samples (reuses cached NLI)
- `pilot_ragtruth`: ~240 whole-group samples balanced across QA/Summary/Data2txt (reuses cached NLI)
- `pilot_fixed_rag_qa`: 200 samples (100 HotpotQA + 100 SQuAD v2; reuses cached RAG answers)

Runs one neural model at a time, length-sorted for CPU efficiency, checkpointed every 50 samples.
"""

from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np

from meta_judge.features import compute_bi_encoder_cosines, compute_cross_encoder_logits
from meta_judge.judges import JudgeOutput, MiniCheckJudge, NLIJudge


CACHE_DIR = os.path.join(_ROOT, "cache", "extracted")


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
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


def _subset_cache(raw: Dict[str, Any], name: str, idxs: Sequence[int]) -> Dict[str, Any]:
    stages_sub: Dict[str, Any] = {}
    for k, v in raw.get("stages", {}).items():
        if isinstance(v, list) and len(v) == len(raw["samples"]):
            stages_sub[k] = [v[i] for i in idxs]
    return {
        "dataset": name,
        "seed": raw.get("seed", 42),
        "samples": [raw["samples"][i] for i in idxs],
        "eval_claims": [raw["eval_claims"][i] for i in idxs],
        "stages": stages_sub,
    }


def init_pilot_caches(seed: int = 42) -> List[str]:
    names = ["pilot_halueval_qa", "pilot_ragtruth", "pilot_fixed_rag_qa"]

    # 1. pilot_halueval_qa (all 400; NLI already cached!)
    p_he = os.path.join(CACHE_DIR, "pilot_halueval_qa.json")
    if not os.path.exists(p_he):
        raw = _load_json(os.path.join(CACHE_DIR, "halueval_qa.json"))
        sub = _subset_cache(raw, "pilot_halueval_qa", list(range(len(raw["samples"]))))
        _save_json(p_he, sub)
        print(f"[init] pilot_halueval_qa: n={len(sub['samples'])} stages={list(sub['stages'])}", flush=True)

    # 2. pilot_ragtruth (~240 whole-group balanced across qa/summary/data2txt; NLI already cached!)
    p_rt = os.path.join(CACHE_DIR, "pilot_ragtruth.json")
    if not os.path.exists(p_rt):
        raw = _load_json(os.path.join(CACHE_DIR, "ragtruth.json"))
        by_task_group: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        for i, s in enumerate(raw["samples"]):
            by_task_group[s["task_type"].lower()][s["group_id"]].append(i)
        rng = random.Random(seed)
        selected: List[int] = []
        for task in ("qa", "summary", "data2txt"):
            gids = sorted(by_task_group[task].keys())
            rng.shuffle(gids)
            task_idxs: List[int] = []
            for gid in gids:
                grp = by_task_group[task][gid]
                if len(task_idxs) + len(grp) <= 84 or len(task_idxs) < 60:
                    task_idxs.extend(grp)
                if len(task_idxs) >= 80:
                    break
            selected.extend(task_idxs)
        selected.sort()
        sub = _subset_cache(raw, "pilot_ragtruth", selected)
        pos = sum(s["label"] for s in sub["samples"])
        n_grp = len({s["group_id"] for s in sub["samples"]})
        _save_json(p_rt, sub)
        print(
            f"[init] pilot_ragtruth: n={len(sub['samples'])} (pos={pos}, groups={n_grp}) stages={list(sub['stages'])}",
            flush=True,
        )

    # 3. pilot_fixed_rag_qa (100 hotpotqa + 100 squad_v2; RAG answers already cached!)
    p_fq = os.path.join(CACHE_DIR, "pilot_fixed_rag_qa.json")
    if not os.path.exists(p_fq):
        raw = _load_json(os.path.join(CACHE_DIR, "fixed_rag_qa.json"))
        hp = [i for i, s in enumerate(raw["samples"]) if s["task_type"] == "hotpotqa"][:100]
        sq = [i for i, s in enumerate(raw["samples"]) if s["task_type"] == "squad_v2"][:100]
        sel = sorted(hp + sq)
        sub = _subset_cache(raw, "pilot_fixed_rag_qa", sel)
        pos = sum(s["label"] for s in sub["samples"])
        _save_json(p_fq, sub)
        print(f"[init] pilot_fixed_rag_qa: n={len(sub['samples'])} (pos={pos}) stages={list(sub['stages'])}", flush=True)

    return names


def run_nli_missing(names: Sequence[str]) -> None:
    todo = []
    for n in names:
        d = _load_json(os.path.join(CACHE_DIR, f"{n}.json"))
        if "nli" not in d["stages"] or any(x is None for x in d["stages"]["nli"]):
            todo.append(n)
    if not todo:
        print("[stage:nli] All pilot caches already have NLI.", flush=True)
        return
    print(f"\n=== STAGE: NLI on {todo} ===", flush=True)
    # Single chunk max_words=300 for fast, consistent CPU runtime
    judge = NLIJudge(local_files_only=True, chunk_words=300, chunk_stride=300)
    print(f"  label2id resolved: {judge.label_indices}", flush=True)
    for n in todo:
        path = os.path.join(CACHE_DIR, f"{n}.json")
        d = _load_json(path)
        docs = [" ".join(s["document"].split()[:300]) for s in d["samples"]]
        claims = d["eval_claims"]
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]) + len(claims[i]))
        t0 = time.perf_counter()
        outs_sorted = judge.score_batch(
            [docs[i] for i in order], [claims[i] for i in order], batch_size=16
        )
        outs = [None] * len(docs)
        for pos, orig_i in enumerate(order):
            outs[orig_i] = _out_to_dict(outs_sorted[pos])
        dt = time.perf_counter() - t0
        d["stages"]["nli"] = outs
        d["nli_wall_s"] = round(dt, 2)
        _save_json(path, d)
        print(f"  [{n}] NLI done: {len(docs)} in {dt:.1f}s ({dt*1000/len(docs):.0f} ms/s)", flush=True)
    del judge
    gc.collect()


def run_aux_missing(names: Sequence[str]) -> None:
    todo_ce = [n for n in names if "ce_logits" not in _load_json(os.path.join(CACHE_DIR, f"{n}.json"))["stages"]]
    if todo_ce:
        print(f"\n=== STAGE: Cross-Encoder (ms-marco-MiniLM-L-6-v2) on {todo_ce} ===", flush=True)
        for n in todo_ce:
            path = os.path.join(CACHE_DIR, f"{n}.json")
            d = _load_json(path)
            docs = [" ".join(s["document"].split()[:320]) for s in d["samples"]]
            claims = d["eval_claims"]
            order = sorted(range(len(docs)), key=lambda i: len(docs[i]) + len(claims[i]))
            t0 = time.perf_counter()
            ce_sorted = compute_cross_encoder_logits(
                [docs[i] for i in order], [claims[i] for i in order], batch_size=32, local_files_only=True
            )
            ce = [0.0] * len(docs)
            for pos, orig_i in enumerate(order):
                ce[orig_i] = float(ce_sorted[pos])
            dt = time.perf_counter() - t0
            d["stages"]["ce_logits"] = ce
            d["ce_wall_s"] = round(dt, 2)
            _save_json(path, d)
            print(f"  [{n}] CE done: {len(docs)} in {dt:.1f}s", flush=True)
    else:
        print("[stage:ce] Already cached.", flush=True)

    todo_bi = [n for n in names if "bi_cosines" not in _load_json(os.path.join(CACHE_DIR, f"{n}.json"))["stages"]]
    if todo_bi:
        print(f"\n=== STAGE: Bi-Encoder (BAAI/bge-small-en-v1.5) on {todo_bi} ===", flush=True)
        for n in todo_bi:
            path = os.path.join(CACHE_DIR, f"{n}.json")
            d = _load_json(path)
            docs = [" ".join(s["document"].split()[:320]) for s in d["samples"]]
            claims = d["eval_claims"]
            t0 = time.perf_counter()
            sims = compute_bi_encoder_cosines(docs, claims, batch_size=64, local_files_only=True)
            dt = time.perf_counter() - t0
            d["stages"]["bi_cosines"] = [float(x) for x in sims]
            d["bi_wall_s"] = round(dt, 2)
            _save_json(path, d)
            print(f"  [{n}] BGE done: {len(docs)} in {dt:.1f}s", flush=True)
    else:
        print("[stage:bi] Already cached.", flush=True)


def run_minicheck_missing(
    names: Sequence[str], batch_size: int = 8, max_words: int = 320, checkpoint_every: int = 50
) -> None:
    todo = []
    for n in names:
        d = _load_json(os.path.join(CACHE_DIR, f"{n}.json"))
        ex = d["stages"].get("minicheck")
        if ex is None or any(x is None for x in ex):
            todo.append(n)
    if not todo:
        print("[stage:minicheck] All pilot caches already have MiniCheck.", flush=True)
        return

    print(f"\n=== STAGE: MiniCheck-DeBERTa-v3-Large on {todo} ===", flush=True)
    judge = MiniCheckJudge(pos_idx=1, local_files_only=True, chunk_words=max_words, chunk_stride=max_words)
    for n in todo:
        path = os.path.join(CACHE_DIR, f"{n}.json")
        d = _load_json(path)
        n_s = len(d["samples"])
        docs = [" ".join(s["document"].split()[:max_words]) for s in d["samples"]]
        claims = d["eval_claims"]
        arr: List[Optional[Dict[str, Any]]] = d["stages"].get("minicheck") or [None] * n_s
        missing = [i for i in range(n_s) if arr[i] is None]
        missing.sort(key=lambda i: len(docs[i]) + len(claims[i]))
        print(f"  [{n}] MiniCheck: {len(missing)}/{n_s} remaining (max_words={max_words}, batch={batch_size})", flush=True)

        t0 = time.perf_counter()
        done_now = 0
        for start in range(0, len(missing), checkpoint_every):
            c_idx = missing[start : start + checkpoint_every]
            outs = judge.score_batch(
                [docs[i] for i in c_idx], [claims[i] for i in c_idx], batch_size=batch_size
            )
            for orig_i, o in zip(c_idx, outs):
                arr[orig_i] = _out_to_dict(o)
            done_now += len(c_idx)
            dt = time.perf_counter() - t0
            rate = dt / done_now
            eta = rate * (len(missing) - done_now)
            d["stages"]["minicheck"] = arr
            d["minicheck_wall_s"] = round(dt, 2)
            _save_json(path, d)
            print(
                f"    [{n}] {done_now}/{len(missing)} | {dt:.1f}s | {rate*1000:.0f} ms/s | ETA {eta:.0f}s",
                flush=True,
            )
    del judge
    gc.collect()


def main() -> None:
    t0 = time.perf_counter()
    names = init_pilot_caches(seed=42)
    run_nli_missing(names)
    run_aux_missing(names)
    run_minicheck_missing(names, batch_size=8, max_words=320, checkpoint_every=50)
    print(f"\nPilot extraction complete in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
