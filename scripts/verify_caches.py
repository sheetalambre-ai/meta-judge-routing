"""Check the development caches against their sources. Development items only; the hold-out is never read.

    python scripts/verify_caches.py samples --out DIR    # rebuild samples from the datasets and compare
    python scripts/extract_symmetric.py --judge nli --samples-dir DIR --scores-dir DIR
    python scripts/verify_caches.py scores --fresh DIR   # compare fresh judge scores with the cached ones

Fixed-RAG-QA samples hold generated answers, so they are copied and marked as not verifiable.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from ragtruth_source import development_ids, load_labels, load_text

from build_holdout import PROTOCOL, read_json
from extract_features import build_eval_claim
from extract_symmetric import LOGIT_ORDER, SAMPLES_DIR, SCORES_DIR, SOURCES, write_json
from meta_judge.data import load_halueval

FIELDS = ("sample_id", "task_type", "question", "document", "claim", "label", "group_id")


def rebuild_ragtruth():
    revision = read_json(PROTOCOL)["sampling"]["dataset_revision"]
    ids = development_ids(revision)
    by_id = {s.sample_id: s for s in load_text("test", revision)}
    labels = load_labels(ids, revision)
    for i in ids:
        by_id[i].label = labels[i]
    return [by_id[i] for i in ids]


def check_samples(out_dir):
    ok = True
    rebuilt = {
        "ragtruth_dev": rebuild_ragtruth(),
        "halueval_qa": load_halueval("qa_samples", max_samples=400, seed=42),
    }
    for name, (file_name, _) in SOURCES.items():
        cached = read_json(os.path.join(SAMPLES_DIR, file_name))
        if name in rebuilt:
            fresh = [{f: getattr(s, f) for f in FIELDS} for s in rebuilt[name]]
            claims = [build_eval_claim(s) for s in rebuilt[name]]
            old = [{f: s[f] for f in FIELDS} for s in cached["samples"]]
            same = fresh == old and claims == cached["eval_claims"]
            ok &= same
            relation = "identical to" if same else "DIFFERENT FROM"
            print(f"{name}: {len(fresh)} samples rebuilt from source, {relation} the cache")
            fresh = [{**f, "dataset": s.dataset, "meta": s.meta} for f, s in zip(fresh, rebuilt[name])]
        else:
            fresh, claims = cached["samples"], cached["eval_claims"]
            print(f"{name}: NOT VERIFIABLE from source, copied from the cache")
        out = {"dataset": name, "samples": fresh, "eval_claims": claims, "stages": {}}
        write_json(os.path.join(out_dir, file_name), out)
    return ok


def check_scores(fresh_dir, tolerance):
    ok = True
    for name in SOURCES:
        for judge in LOGIT_ORDER:
            file_name = f"{name}.{judge}.json"
            old, new = (read_json(os.path.join(d, file_name)) for d in (SCORES_DIR, fresh_dir))
            if any(old[k] != new[k] for k in ("sample_ids", "pairs", "tokens", "logit_order")):
                ok = False
                print(f"{file_name}: DIFFERENT inputs")
                continue
            gap = float(np.abs(np.array(old["logits"]) - np.array(new["logits"])).max())
            ok &= gap <= tolerance
            print(f"{file_name}: {new['n_pairs']} pairs, largest logit difference {gap:.5f}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("samples").add_argument("--out", required=True)
    scores = sub.add_parser("scores")
    scores.add_argument("--fresh", required=True)
    scores.add_argument("--tolerance", type=float, default=0.02, help="allowed float16 drift in logits")
    args = ap.parse_args()
    ok = check_samples(args.out) if args.cmd == "samples" else check_scores(args.fresh, args.tolerance)
    if not ok:
        raise SystemExit("CACHE MISMATCH: do not use the cached files")


if __name__ == "__main__":
    main()
