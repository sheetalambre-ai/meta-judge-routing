"""Score and analyse the confirmatory hold-out, only once the protocol is committed AND approved.

    python scripts/run_holdout.py status              # gate check; scores nothing
    python scripts/run_holdout.py estimate            # judge pairs and expected time; text only
    python scripts/run_holdout.py extract nli         # refuses to rescore a judge whose scores are valid
    python scripts/run_holdout.py extract minicheck
    python scripts/run_holdout.py extract encoders    # router features, same rules as the judges
    python scripts/run_holdout.py check               # integrity checks; loads no labels, prints no scores
    python scripts/run_holdout.py analyse             # the one look

No cached file is trusted. The text is rebuilt from the pinned dataset for every command, and scores
must match the SHA-256 logged when they were written. See "integrity" in configs/holdout_protocol.json
for what counts as a look and when a retry is allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

import build_holdout
import extract_encoders
import extract_symmetric
from build_holdout import read_json
from meta_judge.holdout import (
    approval_problems, encoder_problems, freeze_problems, holm, logit_problems, look_state,
    paired_cluster_test, verdict,
)
from ragtruth_source import load_labels

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "ragtruth_holdout"
CONDITION = "sentence"
FROZEN_PATHS = ["src/meta_judge", "scripts", "configs"]
REQUIRED = [
    "configs/holdout_protocol.json", "configs/holdout_manifest.json", "configs/validity_protocol.json",
    "scripts/build_holdout.py", "scripts/extract_encoders.py", "scripts/extract_symmetric.py",
    "scripts/ragtruth_source.py",
    "scripts/run_holdout.py", "scripts/run_validity_benchmark.py",
    "src/meta_judge/holdout.py", "src/meta_judge/scoring.py", "src/meta_judge/validity.py",
]
APPROVAL = "configs/holdout_approval.json"  # {"approved_by", "approved_on", "frozen_commit"}
OUT_DIR = os.path.join(_ROOT, "results", "holdout_v1")
JUDGE_TIERS = {"nli": "tier1", "minicheck": "tier2"}
SCORERS = (*JUDGE_TIERS, "encoders")
LIBRARIES = ("numpy", "scikit-learn", "lightgbm", "torch", "transformers", "tokenizers",
             "sentence-transformers", "datasets")


# --------------------------------------------------------------------------- files and log
def result_path():
    return os.path.join(OUT_DIR, "confirmatory.json")


def log_path():
    return os.path.join(OUT_DIR, "run_log.jsonl")


def scores_path(scorer):
    return os.path.join(extract_symmetric.SCORES_DIR, f"{NAME}.{scorer}.json")


def free_name(path):
    """First unused `<name>.<k>.json`, so nothing is overwritten."""
    k = 2
    while os.path.exists(path.replace(".json", f".{k}.json")):
        k += 1
    return path.replace(".json", f".{k}.json")


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def events():
    if not os.path.exists(log_path()):
        return []
    with open(log_path(), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def log(event, commit, **detail):
    os.makedirs(OUT_DIR, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(log_path(), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"time": now, "event": event, "commit": commit, **detail}) + "\n")


def state():
    return look_state(events(), os.path.exists(result_path()))


# --------------------------------------------------------------------------- gates
def prepare_text():
    """Rebuild the judge input from the dataset, require it to match the manifest, and write it afresh."""
    manifest, text = build_holdout.build()
    if manifest != read_json(build_holdout.MANIFEST):
        raise SystemExit("LOCKED: the hold-out rebuilt from the dataset does not match the manifest.")
    extract_symmetric.write_json(build_holdout.TEXT_FILE, text)
    return text


def gate():
    """Return HEAD if the protocol is committed and scoring is approved. Otherwise exit."""
    deviations = read_json(build_holdout.PROTOCOL)["deviations"]
    problems = (freeze_problems(_ROOT, FROZEN_PATHS, REQUIRED)
                + approval_problems(_ROOT, FROZEN_PATHS, APPROVAL, len(deviations)))
    if problems:
        raise SystemExit("LOCKED: the hold-out must not be scored yet.\n  - " + "\n  - ".join(problems))
    head = subprocess.run(["git", "-C", _ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return head.stdout.strip()


def integrity_problems(scorer, sample_ids):
    """Label-free checks on saved scores. Safe to run at any time."""
    path = scores_path(scorer)
    if not os.path.exists(path):
        return ["not scored"]
    protocol, saved = read_json(build_holdout.PROTOCOL), read_json(path)
    if scorer == "encoders":
        problems = encoder_problems(saved, sample_ids, protocol["encoders"])
    else:
        problems = logit_problems(
            saved, sample_ids, protocol["judges"][JUDGE_TIERS[scorer] + "_revision"],
            extract_symmetric.LOGIT_ORDER[scorer], protocol["integrity"]["max_truncated_pair_share"])
    logged = [e["sha256"] for e in events() if e["event"] == "scoring_finished" and e["scorer"] == scorer]
    if not logged or logged[-1] != file_digest(path):
        problems.append("score file does not match the digest logged when it was written")
    return problems


# --------------------------------------------------------------------------- scoring
def run_scorer(scorer):
    """Run one scorer on the hold-out. `None` only estimates the judges' workload."""
    sources = {NAME: (os.path.basename(build_holdout.TEXT_FILE), (CONDITION,))}
    if scorer == "encoders":
        extract_encoders.main([], sources=sources)
    else:
        extract_symmetric.main(["--judge", scorer] if scorer else ["--estimate"], sources=sources)


def extract(scorer, commit, sample_ids):
    if state() != "none":
        raise SystemExit("LOCKED: labels have already been joined, so the hold-out cannot be rescored.")
    path = scores_path(scorer)
    if os.path.exists(path):
        problems = integrity_problems(scorer, sample_ids)
        if not problems:
            raise SystemExit(f"{scorer} is already scored and passes every check. Rescoring is not allowed.")
        kept = free_name(path.replace(".json", ".failed.json"))
        os.replace(path, kept)
        log("failed_scores_set_aside", commit, scorer=scorer, problems=problems, kept_as=os.path.basename(kept))
    log("scoring_started", commit, scorer=scorer)
    run_scorer(scorer)
    log("scoring_finished", commit, scorer=scorer, sha256=file_digest(path))
    print("integrity problems:", integrity_problems(scorer, sample_ids) or "none")


# --------------------------------------------------------------------------- analysis
def transfer_folds(split, groups, y):
    """One fold per seed: fit and calibrate on train-split items, test on test-split items."""
    from sklearn.model_selection import StratifiedGroupKFold

    dev, te = np.flatnonzero(split == "train"), np.flatnonzero(split == "test")
    dev = dev[~np.isin(groups[dev], groups[te])]  # a cluster can span both splits

    def folds(seed):
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        tr, ca = next(inner.split(dev, y[dev], groups[dev]))
        return [{"train": dev[tr], "cal": dev[ca], "test": te}]
    return folds


def compare(A, groups, spec):
    """Primary test, Holm-adjusted secondary family and verdict."""
    def test(pair):
        return paired_cluster_test(A[pair[0]] - A[pair[1]], groups, spec["n_boot"])

    primary = test(spec["primary"])
    secondary = {name: test(pair) for name, pair in spec["secondary_holm_family"].items()}
    for name, p in holm({name: t["p"] for name, t in secondary.items()}).items():
        secondary[name]["p_holm"] = p
    return {"primary": primary, "secondary": secondary,
            "verdict": verdict(primary["ci_low"], primary["ci_high"], spec["smallest_effect_of_interest"])}


def pooled_report(r, test_split, protocol):
    A, y, groups, spec = r["A"], r["y"], r["groups"], protocol["analysis"]
    router, comparator = spec["primary"]
    per_seed = np.array(r["per_seed"][router]) - np.array(r["per_seed"][comparator])
    return {
        "description": protocol["reporting_language"]["pooled_result"],
        "n": len(y), "n_clusters": len(set(groups)), "positive_rate": float(y.mean()),
        "auroc": _aurocs(r), **compare(A, groups, spec),
        "primary_per_seed": {"values": per_seed.tolist(), "min": float(per_seed.min()),
                             "max": float(per_seed.max()), "sd": float(per_seed.std(ddof=1))},
        "accuracy": {k: float(v.mean()) for k, v in A.items()},
        "exploratory_accuracy_on_test_split_items": {k: float(v[test_split].mean()) for k, v in A.items()},
        "counts": r["counts"], "harm_weight_counts": r["beta_counts"],
    }


def _aurocs(r):
    from sklearn.metrics import roc_auc_score

    return {"tier1": roc_auc_score(r["y"], r["p1"]), "tier2": roc_auc_score(r["y"], r["p2"])}


def transfer_report(r, test_split, protocol):
    A, groups, spec = r["A"], r["groups"][test_split], protocol["analysis"]
    router, comparator = spec["primary"]
    difference = paired_cluster_test((A[router] - A[comparator])[test_split], groups, spec["n_boot"])
    difference.pop("p")  # descriptive only
    return {
        "description": protocol["reporting_language"]["transfer_result"],
        "n": int(test_split.sum()), "n_clusters": len(set(groups)),
        "accuracy": {k: float(v[test_split].mean()) for k, v in A.items()},
        "primary_difference": difference,
    }


def analyse(commit, sample_ids, reason=None):
    import run_validity_benchmark as benchmark
    from meta_judge.data import VerificationSample

    look = state()
    if look != "none" and not reason:
        what = {"done": "The one look is complete.", "crashed": "A look started but wrote no result."}[look]
        raise SystemExit(what + ' Another run needs --reason "..." and follows the protocol\'s integrity rules.')
    problems = [f"{scorer}: {p}" for scorer in SCORERS for p in integrity_problems(scorer, sample_ids)]
    if problems:
        raise SystemExit("INTEGRITY CHECK FAILED (no label was loaded, so this is not a look):\n  - "
                         + "\n  - ".join(problems))
    protocol = read_json(build_holdout.PROTOCOL)
    cfg = read_json(os.path.join(_ROOT, "configs", "validity_protocol.json"))["evaluation"]
    # After a crash, a deviation that affects estimates ends the confirmatory status. Undeclared means it does.
    tainted = look == "crashed" and any(d.get("affects_estimates", True) for d in protocol["deviations"])
    confirmatory = look != "done" and not tainted
    raw, o1, o2 = benchmark.load_v3(NAME, CONDITION, os.path.basename(build_holdout.TEXT_FILE))
    stages = extract_encoders.load_encoders(NAME, sample_ids, extract_symmetric.SCORES_DIR)

    log("look_started", commit, reason=reason, confirmatory=confirmatory)  # written BEFORE labels are loaded
    labels = load_labels(sample_ids, protocol["sampling"]["dataset_revision"])
    samples = [VerificationSample(**{**s, "label": labels[s["sample_id"]]}) for s in raw["samples"]]
    split = np.array([s.meta["split"] for s in samples])
    pooled = benchmark.evaluate(samples, raw["eval_claims"], o1, o2, cfg, stages)
    folds = transfer_folds(split, pooled["groups"], pooled["y"])
    transfer = benchmark.evaluate(samples, raw["eval_claims"], o1, o2, cfg, stages, folds=folds)
    out = {
        "confirmatory": confirmatory, "reason": reason, "commit": commit, "deviations": protocol["deviations"],
        "versions": {"python": platform.python_version(), **{m: version(m) for m in LIBRARIES}},
        "pooled_cluster_cv": pooled_report(pooled, split == "test", protocol),
        "train_to_test_transfer": transfer_report(transfer, split == "test", protocol),
    }
    path = free_name(result_path()) if os.path.exists(result_path()) else result_path()
    extract_symmetric.write_json(path, out, indent=1)
    log("look_completed", commit, result=os.path.basename(path), confirmatory=confirmatory)

    shown = ("description", "n", "n_clusters", "auroc", "primary", "primary_per_seed", "verdict", "secondary")
    print("confirmatory:", confirmatory)
    print(json.dumps({k: out["pooled_cluster_cv"][k] for k in shown}, indent=1))
    print(json.dumps({k: v for k, v in out["train_to_test_transfer"].items() if k != "accuracy"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "estimate", "check"):
        sub.add_parser(name)
    sub.add_parser("extract").add_argument("scorer", choices=SCORERS)
    sub.add_parser("analyse").add_argument("--reason")
    args = ap.parse_args()

    needs_approval = args.cmd in ("status", "extract", "analyse")
    commit = gate() if needs_approval else None
    sample_ids = [s["sample_id"] for s in prepare_text()["samples"]]
    if args.cmd == "status":
        print("UNLOCKED: protocol committed and scoring approved. HEAD is", commit)
    elif args.cmd == "estimate":
        run_scorer(None)
    elif args.cmd == "check":
        print("text rebuilt from the dataset and matches the manifest")
        print(json.dumps({scorer: integrity_problems(scorer, sample_ids) for scorer in SCORERS}, indent=1))
    elif args.cmd == "extract":
        extract(args.scorer, commit, sample_ids)
    else:
        analyse(commit, sample_ids, args.reason)


if __name__ == "__main__":
    main()
