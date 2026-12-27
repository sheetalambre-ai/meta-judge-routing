"""Validity benchmark: matched coverage, honest static baselines, group-bootstrap CIs.

Follows configs/validity_protocol.json. Writes results/validity_v3/<dataset>.<inputs>.json.

    python scripts/run_validity_benchmark.py ragtruth_dev --inputs sentence
    python scripts/run_validity_benchmark.py ragtruth_dev --inputs sentence --encoders
    python scripts/run_validity_benchmark.py halueval_qa  --inputs v2      # original cached judge outputs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from extract_encoders import load_encoders
from extract_symmetric import SAMPLES_DIR, SCORES_DIR, SOURCES, write_json
from meta_judge.calibration import OptimalThresholdCalibrator, TemperatureScaler
from meta_judge.data import VerificationSample, make_group_kfold_splits
from meta_judge.features import ALL_FEATURE_GROUPS, build_feature_table, select_feature_columns
from meta_judge.judges import JudgeOutput
from meta_judge.pipeline import _binary_logits_from_out, _dict_to_out
from meta_judge.routers import CascadeRoutingRouter, JitkrittumDiff01Router, SADRGBDTRouter
from meta_judge.validity import (
    aggregate_support, cluster_bootstrap_ci, leakage_report, plugin_signed_advantage,
    routing_outcomes, threshold_centred_uncertainty, top_k_mask,
)

V2_FILES = {
    "ragtruth_dev": "pilot_ragtruth.json",
    "halueval_qa": "pilot_halueval_qa.json",
    "fixed_rag_qa": "pilot_fixed_rag_qa.json",
}
V3_FILES = {name: file_name for name, (file_name, _) in SOURCES.items()}
RESULTS_DIR = os.path.join(_ROOT, "results", "validity_v3")
ROUTERS = ("random", "confidence_thr_centred", "diff01", "cascade_routing", "sadr_gbdt")
INTERVAL = ("diff", "ci_low", "ci_high")


# --------------------------------------------------------------------------- loading
def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _nli_features(probs, logits, rows, best):
    """Router features from the pair that decided the verdict, plus the spread over all pairs."""
    p, ordered, entail = probs[best], np.sort(probs[best]), probs[rows, 0]
    return {
        "p_entail": p[0], "p_neutral": p[1], "p_contra": p[2],
        "entropy": float(-(p * np.log(np.clip(p, 1e-12, 1))).sum()),
        "margin_top2": ordered[-1] - ordered[-2],
        "msp_unc": 1 - ordered[-1],
        "energy": float(-np.log(np.exp(logits[best]).sum())),
        "logit_ent_minus_con": logits[best, 0] - logits[best, 2],
        "chunk_entail_std": float(entail.std()),
        "chunk_entail_mean": float(entail.mean()),
        "chunk_max_minus_mean": float(entail.max() - entail.mean()),
    }


def _judge_outputs(scores, judge, condition, n_items):
    """Aggregate pair scores into one JudgeOutput per item."""
    logits, tokens = np.array(scores["logits"]), np.array(scores["tokens"])
    probs = _softmax(logits)
    supported = scores["logit_order"].index("entail" if judge == "nli" else "supported")
    rows_by_item = {}
    for row, (item, cond, sentence) in enumerate(scores["pairs"]):
        if cond == condition:
            rows_by_item.setdefault(item, []).append((row, sentence))
    outputs = []
    for item in range(n_items):
        rows = np.array([row for row, _ in rows_by_item[item]])
        p, used = aggregate_support(probs[rows, supported], [sentence for _, sentence in rows_by_item[item]])
        best = rows[used]
        extra = {"num_chunks": float(len(rows))}
        if judge == "nli":
            extra.update(_nli_features(probs, logits, rows, best))
        outputs.append(JudgeOutput(p, logits[best].tolist(), int(p >= 0.5), 0.0, int(tokens[rows].sum()), extra))
    return outputs


def load_v3(name, condition, sample_file=None, samples_dir=SAMPLES_DIR, scores_dir=SCORES_DIR):
    """Samples and both judges' outputs from the symmetric extraction."""
    raw = _read(os.path.join(samples_dir, sample_file or V3_FILES[name]))
    ids = [s["sample_id"] for s in raw["samples"]]
    outputs = []
    for judge in ("nli", "minicheck"):
        scores = _read(os.path.join(scores_dir, f"{name}.{judge}.json"))
        if scores["sample_ids"] != ids:
            raise ValueError(f"{name}.{judge}: scores and samples list different items")
        outputs.append(_judge_outputs(scores, judge, condition, len(ids)))
    return raw, *outputs


def load_v2(name, samples_dir=SAMPLES_DIR):
    """Samples and judge outputs as cached by the original v2 pipeline."""
    raw = _read(os.path.join(samples_dir, V2_FILES[name]))
    return raw, *([_dict_to_out(o) for o in raw["stages"][judge]] for judge in ("nli", "minicheck"))


# --------------------------------------------------------------------------- evaluation
class _Tally:
    """Per-item correctness and routing counts, accumulated over seeds."""

    def __init__(self, n_items, n_seeds):
        self.n_items, self.n_seeds = n_items, n_seeds
        self.correct, self.counts = {}, {}

    def add(self, name, idx, correct):
        self.correct.setdefault(name, np.zeros(self.n_items))[idx] += correct

    def add_routed(self, name, idx, mask, c1, c2, group):
        self.add(f"beta:{name}" if group == "beta" else name, idx, np.where(mask, c2, c1).astype(float))
        outcome = routing_outcomes(mask, c1, c2)
        total = self.counts.setdefault(group, {}).setdefault(name, {"harm": 0, "rescue": 0, "n_escalated": 0})
        for key in total:
            total[key] += outcome[key] / self.n_seeds


def _calibrate(logits, y, cal, objective):
    """Temperature and threshold from the calibration part: correctness everywhere, threshold in logits."""
    scaler = TemperatureScaler().fit(logits[cal], y[cal])
    rule = OptimalThresholdCalibrator(objective).fit(scaler.transform(logits[cal]), y[cal])
    correct = (rule.predict(scaler.transform(logits)) == y).astype(int)
    return correct, scaler.temperature * np.log(rule.threshold / (1 - rule.threshold))


def _logistic_correct(Z, y, dev, te):
    model = LogisticRegression(C=1.0, max_iter=1000).fit(Z[dev], y[dev])
    return (model.predict(Z[te]) == y[te]).astype(float)


def _router_scores(X, c1, c2, l1, tier1_threshold, fold, seed, beta, rng):
    """Escalation scores on the test part for every router. Higher means escalate first."""
    tr, ca, te = fold["train"], fold["cal"], fold["test"]
    cal = dict(X_cal=X[ca], j1_correct_cal=c1[ca], j2_correct_cal=c2[ca])
    sadr = SADRGBDTRouter(cost_aware=False, seed=seed).fit(X[tr], c1[tr], c2[tr], **cal)
    diff01 = JitkrittumDiff01Router(cost_aware=False, seed=seed).fit(X[tr], c1[tr], c2[tr])
    cascade = CascadeRoutingRouter(cost_aware=False, seed=seed).fit(X[tr], c1[tr], c2[tr], **cal)
    q1, q2 = cascade.predict_quality_estimates(X[te])
    return {
        "random": rng.random(len(te)),
        "confidence_thr_centred": threshold_centred_uncertainty(l1[te], tier1_threshold),
        "diff01": diff01.predict_advantage(X[te]),
        "cascade_routing": plugin_signed_advantage(q1, q2, 1.0),
        "sadr_gbdt": sadr.predict_advantage(X[te], 1.0),
        "sadr_gbdt_beta": sadr.predict_advantage(X[te], beta),
        "cascade_routing_beta": plugin_signed_advantage(q1, q2, beta),
    }


def _harm_weight_masks(scores):
    """The harm weight used as a threshold, against other rankings at the same escalation count."""
    weighted = scores["sadr_gbdt_beta"] > 0
    k = weighted.sum()
    return {
        "sadr_beta_threshold": weighted,
        "sadr_beta1_threshold": scores["sadr_gbdt"] > 0,
        "sadr_beta1_ranking_matched": top_k_mask(scores["sadr_gbdt"], k),
        "cascade_beta_matched": top_k_mask(scores["cascade_routing_beta"], k),
        "diff01_matched": top_k_mask(scores["diff01"], k),
        "random_matched": top_k_mask(scores["random"], k),
    }


def evaluate(samples, claims, o1, o2, cfg, stages=None, folds=None):
    """Fit every baseline and router per fold. Returns per-item correctness averaged over seeds.

    `folds(seed)` yields train/cal/test index dicts; the default is grouped cross-validation.
    Items that are in no test fold keep a value of 0, so callers must subset them out.
    """
    cv, seeds, stages = cfg["cv"], cfg["cv"]["seeds"], stages or {}
    folds = folds or (lambda seed: make_group_kfold_splits(samples, cv["n_splits"], cv["cal_frac"], seed))
    y = np.array([s.label for s in samples])
    X, columns = build_feature_table(
        [s.document for s in samples], claims, o1,
        ce_logits=stages.get("ce_logits"), bi_cosines=stages.get("bi_cosines"),
        tier2_costs=np.array([max(1, o.input_tokens) for o in o2], float))
    X, _ = select_feature_columns(X, columns, ALL_FEATURE_GROUPS)
    l1, l2 = (np.array([_binary_logits_from_out(o) for o in outs]) for outs in (o1, o2))
    p1, p2 = (np.array([o.prob_positive for o in outs]) for outs in (o1, o2))
    Z = np.c_[l1, l2]

    tally, cumulative = _Tally(len(samples), len(seeds)), []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for fold in folds(seed):
            te, dev = fold["test"], np.concatenate([fold["train"], fold["cal"]])
            c1, tier1_threshold = _calibrate(l1, y, fold["cal"], cfg["threshold_objective"])
            c2, _ = _calibrate(l2, y, fold["cal"], cfg["threshold_objective"])

            # "static" uses one judge or none; "both" always pays for both judges
            tally.add("static:majority", te, (y[te] == round(y[dev].mean())).astype(float))
            tally.add("static:tier1_raw0.5", te, ((p1[te] >= 0.5) == y[te]).astype(float))
            tally.add("static:tier2_raw0.5", te, ((p2[te] >= 0.5) == y[te]).astype(float))
            tally.add("static:tier1_tuned", te, c1[te])
            tally.add("static:tier2_tuned", te, c2[te])
            tally.add("both:stacked_logreg", te, _logistic_correct(Z, y, dev, te))
            tally.add("static:tier1_logreg", te, _logistic_correct(Z[:, :1], y, dev, te))
            tally.add("both:oracle", te, np.maximum(c1, c2)[te])

            scores = _router_scores(X, c1, c2, l1, tier1_threshold, fold, seed, cfg["harm_weight"], rng)
            for budget in cfg["budgets"]:
                k = int(round(budget * len(te)))
                for name, score in scores.items():
                    tally.add_routed(f"{name}@{budget}", te, top_k_mask(score, k), c1[te], c2[te], "budget")
            for name, mask in _harm_weight_masks(scores).items():
                tally.add_routed(name, te, mask, c1[te], c2[te], "beta")
        cumulative.append({k: float(v.mean()) for k, v in tally.correct.items()})

    return {
        "A": {k: v / len(seeds) for k, v in tally.correct.items()},
        "per_seed": {k: np.diff([0.0] + [c[k] for c in cumulative]).tolist() for k in tally.correct},
        "counts": tally.counts["budget"], "beta_counts": tally.counts["beta"],
        "y": y, "groups": np.array([s.group_id for s in samples]), "p1": p1, "p2": p2,
    }


# --------------------------------------------------------------------------- reporting
def summarise(samples, o1, o2, r, cfg):
    """Accuracy, intervals against the best static baseline, and harm-weight comparisons."""
    A, groups, budget = r["A"], r["groups"], cfg["primary_budget"]
    accuracy = {k: float(v.mean()) for k, v in A.items()}
    best = max((k for k in accuracy if k.startswith("static:")), key=accuracy.get)
    routed = [k for k in accuracy if "@" in k and "_beta@" not in k]

    def interval(a, b):
        return cluster_bootstrap_ci(A[a] - A[b], groups, cfg["n_boot"])

    return {
        "n": len(samples), "n_groups": len(set(groups)),
        "leakage": leakage_report([s.document for s in samples], groups),
        "auroc": {"tier1": roc_auc_score(r["y"], r["p1"]), "tier2": roc_auc_score(r["y"], r["p2"])},
        "tier2_over_tier1_tokens": float(np.sum([o.input_tokens for o in o2]) / np.sum([o.input_tokens for o in o1])),
        "accuracy": accuracy, "best_static": best,
        "vs_best_static": {k: interval(k, best) for k in routed + ["both:stacked_logreg"]},
        "primary_vs_routers": {m: interval(f"sadr_gbdt@{budget}", f"{m}@{budget}") for m in ROUTERS[:-1]},
        "counts": r["counts"],
        "harm_weight": {
            "counts": r["beta_counts"],
            "acc_vs_beta1_matched": interval("beta:sadr_beta_threshold", "beta:sadr_beta1_ranking_matched"),
        },
    }


def print_summary(tag, out, cfg):
    accuracy, budget = out["accuracy"], cfg["primary_budget"]
    print(f"### {tag} n={out['n']} groups={out['n_groups']} AUROC T1 {out['auroc']['tier1']:.3f} "
          f"T2 {out['auroc']['tier2']:.3f} T2/T1 tokens {out['tier2_over_tier1_tokens']:.2f}")
    static = {k.split(":")[1]: round(v, 4) for k, v in accuracy.items() if k.startswith(("static:", "both:"))}
    print("static:", static, "| best:", out["best_static"])
    for name in ROUTERS:
        by_budget = " ".join(f"{accuracy[f'{name}@{b}']:.4f}" for b in cfg["budgets"])
        diff, low, high = (out["vs_best_static"][f"{name}@{budget}"][k] for k in INTERVAL)
        print(f"  {name:24s} {by_budget} | @{budget} vs best static {diff:+.4f} [{low:+.4f},{high:+.4f}]")
    print(f"  SADR vs routers @{budget}:",
          {m: [round(v[k], 4) for k in INTERVAL] for m, v in out["primary_vs_routers"].items()})
    print("  beta (escalated, harm, rescue, accuracy):",
          {m: [round(v[k], 1) for k in ("n_escalated", "harm", "rescue")] + [round(accuracy["beta:" + m], 4)]
           for m, v in out["harm_weight"]["counts"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(V2_FILES))
    ap.add_argument("--inputs", choices=("v2", "whole", "sentence"), required=True)
    ap.add_argument("--objective", choices=("accuracy", "balanced_accuracy"), default="accuracy")
    ap.add_argument("--subset-v2", action="store_true", help="restrict v3 RAGTruth to the 240 v2 pilot items")
    ap.add_argument("--encoders", action="store_true",
                    help="use scripts/extract_encoders.py output, for samples saved without encoder features")
    ap.add_argument("--task", help="restrict to one task_type")
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--scores-dir", default=SCORES_DIR)
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    args = ap.parse_args()
    cfg = _read(os.path.join(_ROOT, "configs", "validity_protocol.json"))["evaluation"]
    cfg["threshold_objective"] = args.objective

    if args.inputs == "v2":
        raw, o1, o2 = load_v2(args.dataset, args.samples_dir)
    else:
        raw, o1, o2 = load_v3(args.dataset, args.inputs, samples_dir=args.samples_dir, scores_dir=args.scores_dir)
    if args.encoders:
        raw["stages"] = load_encoders(args.dataset, [s["sample_id"] for s in raw["samples"]], args.scores_dir)
    keep = list(range(len(raw["samples"])))
    if args.subset_v2:
        pilot = _read(os.path.join(SAMPLES_DIR, V2_FILES[args.dataset]))["samples"]
        ids = {s["sample_id"] for s in pilot}
        keep = [i for i in keep if raw["samples"][i]["sample_id"] in ids]
    if args.task:
        keep = [i for i in keep if raw["samples"][i]["task_type"] == args.task]
    samples = [VerificationSample(**raw["samples"][i]) for i in keep]
    claims, o1, o2 = ([seq[i] for i in keep] for seq in (raw["eval_claims"], o1, o2))
    stages = {k: np.array(v, float)[keep] for k, v in raw["stages"].items() if k in ("ce_logits", "bi_cosines")}

    out = {
        "dataset": args.dataset, "inputs": args.inputs, "objective": args.objective,
        "task": args.task, "subset_v2": args.subset_v2,
        **summarise(samples, o1, o2, evaluate(samples, claims, o1, o2, cfg, stages), cfg),
    }
    tag = ".".join(filter(None, [
        args.dataset, args.inputs, args.task, "v2items" if args.subset_v2 else "",
        "encoders" if args.encoders else "",
        "" if args.objective == "accuracy" else "balacc"]))
    write_json(os.path.join(args.results_dir, tag + ".json"), out, indent=1)
    print_summary(tag, out, cfg)


if __name__ == "__main__":
    main()
