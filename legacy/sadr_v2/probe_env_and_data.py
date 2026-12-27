"""Probe open-source datasets and cached local Hugging Face models.

Checks:
1. Dataset availability, splits, columns, row counts, class balance, and sample rows.
2. Local model polarity (supported > unsupported), CPU latency (ms/sample), and peak RAM.
Loads and unloads one neural model at a time to stay within ~4.6 GB available RAM.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from collections import Counter

import numpy as np


def get_rss_mb() -> float:
    """Return current process RSS in MB on Windows without requiring psutil."""
    try:
        import psutil  # type: ignore

        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    except Exception:
        pass
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        return pmc.WorkingSetSize / (1024 ** 2)
    except Exception:
        return -1.0


def probe_datasets() -> dict:
    from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

    report = {}

    specs = [
        ("pminervini/HaluEval", "qa_samples", "data"),
        ("pminervini/HaluEval", "summarization_samples", "data"),
        ("pminervini/HaluEval", "dialogue_samples", "data"),
        ("wandb/RAGTruth-processed", None, None),
        ("PatronusAI/HaluBench", None, None),
        ("hotpot_qa", "fullwiki", "validation"),
        ("squad_v2", None, "validation"),
    ]

    seen_meta = set()
    for repo, config, preferred_split in specs:
        key = f"{repo}:{config or 'default'}"
        print(f"\n=== DATASET: {key} ===", flush=True)
        entry: dict = {"repo": repo, "config": config}
        try:
            if repo not in seen_meta:
                try:
                    cfgs = get_dataset_config_names(repo)
                    entry["configs"] = cfgs
                    print(f"  configs: {cfgs}", flush=True)
                except Exception as e:
                    print(f"  configs err: {e}", flush=True)
                seen_meta.add(repo)

            kwargs = {}
            if config is not None:
                kwargs["name"] = config
            try:
                splits = get_dataset_split_names(repo, config_name=config)
            except Exception:
                splits = [preferred_split] if preferred_split else ["train"]
            entry["splits"] = splits
            print(f"  splits: {splits}", flush=True)

            split_info = {}
            for sp in splits[:3]:
                if repo in ("hotpot_qa", "squad_v2") and sp != "validation":
                    continue
                ds = load_dataset(repo, split=sp, **kwargs)
                info = {
                    "num_rows": len(ds),
                    "columns": list(ds.column_names),
                }
                for col in ("label", "hallucination_label", "source_ds", "task_type", "dataset", "quality"):
                    if col in ds.column_names:
                        vals = ds[col]
                        if len(vals) > 0 and isinstance(vals[0], (str, int, float, bool)):
                            info[f"counts_{col}"] = dict(Counter(vals).most_common(12))
                sample = {k: (str(v)[:180] if v is not None else None) for k, v in ds[0].items()}
                info["sample_0"] = sample
                split_info[sp] = info
                print(f"  split={sp} rows={len(ds)} cols={list(ds.column_names)}", flush=True)
                for col in info:
                    if col.startswith("counts_"):
                        print(f"    {col}: {info[col]}", flush=True)
                print(f"    sample_0 keys preview: {json.dumps(sample, ensure_ascii=False)[:400]}", flush=True)
            entry["split_info"] = split_info
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            print(f"  ERROR: {entry['error']}", flush=True)
        report[key] = entry

    return report


SYNTHETIC_EXAMPLES = [
    # (doc, claim, label) -- label=1 supported, 0 unsupported/contradicted
    (
        "Marie Curie was born in Warsaw, Poland in 1867. She won the Nobel Prize in Physics in 1903 and in Chemistry in 1911.",
        "Marie Curie won two Nobel Prizes, including one in Chemistry in 1911.",
        1,
    ),
    (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. Construction was completed in 1889.",
        "The Eiffel Tower is located in Paris and was finished in 1889.",
        1,
    ),
    (
        "Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde & Informatica in the Netherlands as a successor to the ABC programming language.",
        "Guido van Rossum created Python in the Netherlands.",
        1,
    ),
    (
        "Marie Curie was born in Warsaw, Poland in 1867. She won the Nobel Prize in Physics in 1903 and in Chemistry in 1911.",
        "Marie Curie was born in Paris, France in 1895 and won the Nobel Prize in Literature.",
        0,
    ),
    (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. Construction was completed in 1889.",
        "The Eiffel Tower was built out of solid marble in Rome in 1955.",
        0,
    ),
    (
        "Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde & Informatica in the Netherlands as a successor to the ABC programming language.",
        "Python was developed in 2018 by Microsoft as a replacement for Excel.",
        0,
    ),
]


def _resolve_local_dir(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, local_files_only=True)


def probe_models() -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    report = {}
    docs = [x[0] for x in SYNTHETIC_EXAMPLES]
    claims = [x[1] for x in SYNTHETIC_EXAMPLES]
    labels = np.array([x[2] for x in SYNTHETIC_EXAMPLES])

    # 1. NLI DeBERTa-v3-base
    name = "MoritzLaurer/deberta-v3-base-mnli-fever-anli"
    local_dir = _resolve_local_dir(name)
    print(f"\n=== MODEL: {name} ===", flush=True)
    rss0 = get_rss_mb()
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(local_dir, local_files_only=True)
    model.eval()
    label2id = {k.lower(): int(v) for k, v in model.config.label2id.items()}
    ent_idx = label2id["entailment"]
    # warmup
    with torch.no_grad():
        inp = tok(docs[:1], claims[:1], return_tensors="pt", truncation=True, max_length=512)
        _ = model(**inp).logits
    t0 = time.perf_counter()
    scores = []
    with torch.no_grad():
        for d, c in zip(docs, claims):
            inp = tok(d, c, return_tensors="pt", truncation=True, max_length=512)
            probs = torch.softmax(model(**inp).logits, dim=-1)[0].numpy()
            scores.append(float(probs[ent_idx]))
    ms = (time.perf_counter() - t0) * 1000 / len(docs)
    rss1 = get_rss_mb()
    scores_arr = np.array(scores)
    polarity_ok = bool(scores_arr[labels == 1].mean() > scores_arr[labels == 0].mean() + 0.3)
    print(f"  label2id={label2id} ent_idx={ent_idx} ms/sample={ms:.1f} rss_mb={rss1:.0f} (delta {rss1-rss0:.0f})", flush=True)
    print(f"  scores={np.round(scores_arr, 3).tolist()} polarity_ok={polarity_ok}", flush=True)
    report[name] = {
        "label2id": label2id,
        "ms_per_sample": round(ms, 2),
        "rss_mb": round(rss1, 1),
        "scores": [round(s, 4) for s in scores],
        "polarity_ok": polarity_ok,
    }
    del model, tok
    gc.collect()

    # 2. MiniCheck-DeBERTa-v3-Large
    name = "lytang/MiniCheck-DeBERTa-v3-Large"
    local_dir = _resolve_local_dir(name)
    use_st = os.path.exists(os.path.join(local_dir, "model.safetensors"))
    print(f"\n=== MODEL: {name} ===", flush=True)
    rss0 = get_rss_mb()
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        local_dir, local_files_only=True, use_safetensors=use_st
    )
    model.eval()
    print(f"  id2label={model.config.id2label}", flush=True)
    with torch.no_grad():
        inp = tok(docs[:1], claims[:1], return_tensors="pt", truncation=True, max_length=512)
        _ = model(**inp).logits
    t0 = time.perf_counter()
    p0s, p1s = [], []
    with torch.no_grad():
        for d, c in zip(docs, claims):
            inp = tok(d, c, return_tensors="pt", truncation=True, max_length=512)
            probs = torch.softmax(model(**inp).logits, dim=-1)[0].numpy()
            p0s.append(float(probs[0]))
            p1s.append(float(probs[1]))
    ms = (time.perf_counter() - t0) * 1000 / len(docs)
    rss1 = get_rss_mb()
    p0_arr, p1_arr = np.array(p0s), np.array(p1s)
    pos_idx = 1 if p1_arr[labels == 1].mean() > p0_arr[labels == 1].mean() else 0
    pos_arr = p1_arr if pos_idx == 1 else p0_arr
    polarity_ok = bool(pos_arr[labels == 1].mean() > pos_arr[labels == 0].mean() + 0.3)
    print(f"  verified pos_idx={pos_idx} ms/sample={ms:.1f} rss_mb={rss1:.0f} (delta {rss1-rss0:.0f})", flush=True)
    print(f"  p(pos_idx)={np.round(pos_arr, 3).tolist()} polarity_ok={polarity_ok}", flush=True)
    report[name] = {
        "id2label": dict(model.config.id2label),
        "verified_pos_idx": pos_idx,
        "ms_per_sample": round(ms, 2),
        "rss_mb": round(rss1, 1),
        "p0": [round(s, 4) for s in p0s],
        "p1": [round(s, 4) for s in p1s],
        "polarity_ok": polarity_ok,
    }
    del model, tok
    gc.collect()

    # 3. Cross-Encoder ms-marco-MiniLM-L-6-v2
    name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    local_dir = _resolve_local_dir(name)
    print(f"\n=== MODEL: {name} ===", flush=True)
    rss0 = get_rss_mb()
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(local_dir, local_files_only=True)
    model.eval()
    t0 = time.perf_counter()
    ce_scores = []
    with torch.no_grad():
        for d, c in zip(docs, claims):
            inp = tok(c, d, return_tensors="pt", truncation=True, max_length=512)
            logit = float(model(**inp).logits[0, 0].item())
            ce_scores.append(logit)
    ms = (time.perf_counter() - t0) * 1000 / len(docs)
    rss1 = get_rss_mb()
    print(f"  ms/sample={ms:.1f} rss_mb={rss1:.0f} logits={np.round(ce_scores, 3).tolist()}", flush=True)
    report[name] = {
        "ms_per_sample": round(ms, 2),
        "rss_mb": round(rss1, 1),
        "logits": [round(s, 4) for s in ce_scores],
    }
    del model, tok
    gc.collect()

    # 4. BAAI/bge-small-en-v1.5
    name = "BAAI/bge-small-en-v1.5"
    local_dir = _resolve_local_dir(name)
    print(f"\n=== MODEL: {name} ===", flush=True)
    rss0 = get_rss_mb()
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(local_dir, device="cpu")
    t0 = time.perf_counter()
    d_emb = st.encode(docs, normalize_embeddings=True, show_progress_bar=False)
    c_emb = st.encode(claims, normalize_embeddings=True, show_progress_bar=False)
    sims = (d_emb * c_emb).sum(axis=1).tolist()
    ms = (time.perf_counter() - t0) * 1000 / len(docs)
    rss1 = get_rss_mb()
    print(f"  ms/sample={ms:.1f} rss_mb={rss1:.0f} sims={np.round(sims, 3).tolist()}", flush=True)
    report[name] = {
        "ms_per_sample": round(ms, 2),
        "rss_mb": round(rss1, 1),
        "sims": [round(s, 4) for s in sims],
    }
    del st
    gc.collect()

    # 5. Qwen/Qwen2.5-1.5B-Instruct (single-forward-pass Yes/No log-odds)
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    local_dir = _resolve_local_dir(name)
    print(f"\n=== MODEL: {name} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    yes_ids = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ["Yes", "yes", "YES", " Yes", " yes"]})
    no_ids = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ["No", "no", "NO", " No", " no"]})
    # Keep strictly single-token exact mappings
    yes_ids = [tid for t in ["Yes", "yes", "YES"] if len(tok.encode(t, add_special_tokens=False)) == 1 for tid in tok.encode(t, add_special_tokens=False)]
    no_ids = [tid for t in ["No", "no", "NO"] if len(tok.encode(t, add_special_tokens=False)) == 1 for tid in tok.encode(t, add_special_tokens=False)]
    yes_ids = sorted(set(yes_ids))
    no_ids = sorted(set(no_ids))
    print(f"  yes_ids={yes_ids} ({[tok.decode([i]) for i in yes_ids]})", flush=True)
    print(f"  no_ids={no_ids} ({[tok.decode([i]) for i in no_ids]})", flush=True)

    for dtype_label, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16)]:
        print(f"  --- testing dtype={dtype_label} ---", flush=True)
        rss0 = get_rss_mb()
        try:
            model = AutoModelForCausalLM.from_pretrained(
                local_dir, local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True
            )
            model.eval()

            def build_prompt(d: str, c: str) -> str:
                msgs = [
                    {
                        "role": "system",
                        "content": "You are a strict fact-checking judge. Answer only Yes or No.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Document:\n{d}\n\n"
                            f"Claim:\n{c}\n\n"
                            "Is the claim completely supported by the document? Answer Yes or No."
                        ),
                    },
                ]
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            # warmup
            with torch.no_grad():
                p = build_prompt(docs[0], claims[0])
                inp = tok(p, return_tensors="pt", truncation=True, max_length=1024)
                _ = model(**inp).logits[:, -1, :]

            t0 = time.perf_counter()
            probs_yes, log_odds_list, mass_list = [], [], []
            with torch.no_grad():
                for d, c in zip(docs, claims):
                    p = build_prompt(d, c)
                    inp = tok(p, return_tensors="pt", truncation=True, max_length=1024)
                    last = model(**inp).logits[0, -1, :].float()
                    lse_all = torch.logsumexp(last, dim=-1)
                    lse_yes = torch.logsumexp(last[yes_ids], dim=-1)
                    lse_no = torch.logsumexp(last[no_ids], dim=-1)
                    log_odds = float((lse_yes - lse_no).item())
                    p_yes = float(torch.sigmoid(lse_yes - lse_no).item())
                    mass = float((torch.exp(lse_yes - lse_all) + torch.exp(lse_no - lse_all)).item())
                    probs_yes.append(p_yes)
                    log_odds_list.append(log_odds)
                    mass_list.append(mass)
            ms = (time.perf_counter() - t0) * 1000 / len(docs)
            rss1 = get_rss_mb()
            arr = np.array(probs_yes)
            polarity_ok = bool(arr[labels == 1].mean() > arr[labels == 0].mean() + 0.3)
            print(
                f"    dtype={dtype_label} ms/sample={ms:.1f} rss_mb={rss1:.0f} "
                f"p_yes={np.round(arr, 3).tolist()} mass={np.round(mass_list, 3).tolist()} polarity_ok={polarity_ok}",
                flush=True,
            )
            report[f"{name}:{dtype_label}"] = {
                "ms_per_sample": round(ms, 2),
                "rss_mb": round(rss1, 1),
                "p_yes": [round(s, 4) for s in probs_yes],
                "log_odds": [round(s, 4) for s in log_odds_list],
                "format_mass": [round(s, 4) for s in mass_list],
                "polarity_ok": polarity_ok,
            }
            del model
            gc.collect()
            if dtype_label == "bfloat16" and ms < 4000:
                break
        except Exception as e:
            print(f"    dtype={dtype_label} ERROR: {type(e).__name__}: {e}", flush=True)
            report[f"{name}:{dtype_label}"] = {"error": f"{type(e).__name__}: {e}"}
            gc.collect()

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "data", "models"], default="all")
    parser.add_argument("--out", default="probe_report.json")
    args = parser.parse_args()

    out = {}
    if args.part in ("all", "data"):
        out["datasets"] = probe_datasets()
    if args.part in ("all", "models"):
        out["models"] = probe_models()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved probe report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
