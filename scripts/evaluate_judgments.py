"""Compare the published decision rule with the corrected one, and measure how reliable the judges are.

    python scripts/evaluate_judgments.py --samples-dir DIR

Uses the committed judge scores and the live tool's own decision functions. CPU only. Thresholds are refitted
inside grouped cross-validation. Development items only, so the results are exploratory.
"""

from __future__ import annotations

import argparse
import os

import run_validity_benchmark as benchmark  # first: it limits the number of threads
import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from build_holdout import PROTOCOL, read_json
from extract_symmetric import SAMPLES_DIR, _ROOT, write_json
from meta_judge.calibration import TemperatureScaler, fit_log_odds_threshold
from meta_judge.cascade import CascadeSettings, judge_sentences, needs_tier2, support_log_odds
from meta_judge.data import VerificationSample, make_group_kfold_splits
from meta_judge.judgment import Judgment, Reading, judge_answer, nli_reading
from ragtruth_source import development_error_types

SCORES = os.path.join(_ROOT, "data", "dev_scores")
OUT = os.path.join(_ROOT, "data", "results", "judgment_semantics.json")
PUBLISHED = CascadeSettings(-4.716, -3.2069, 1.7065)  # shipped before the correction, fitted on all 450 items
SEEDS, CLOSE_CALLS, N_BOOT = range(10), 0.30, 5000


def load_sentences(n_items):
    """Per item: Tier-1 odds and readings, and Tier-2 odds, for every sentence."""
    nli, mini = (read_json(os.path.join(SCORES, f"ragtruth_dev.{j}.json")) for j in ("nli", "minicheck"))
    if nli["pairs"] != mini["pairs"]:
        raise ValueError("the judges scored different pairs")
    logits = np.array(nli["logits"])
    odds1, odds2 = support_log_odds(logits, "nli"), support_log_odds(np.array(mini["logits"]), "minicheck")
    rows = [{} for _ in range(n_items)]
    for row, (item, condition, sentence) in enumerate(nli["pairs"]):
        if condition == "sentence":
            rows[item].setdefault(sentence, []).append(row)
    items = []
    for sentences in rows:
        best = [max(r, key=lambda k: odds1[k]) for r in sentences.values()]
        items.append({
            "odds1": odds1[best], "readings": [nli_reading(logits[k]) for k in best],
            "odds2": np.array([odds2[r].max() for r in sentences.values()]),
            "conflict_somewhere": [any(nli_reading(logits[k]) is Reading.CONTRADICTION for k in r)
                                   for r in sentences.values()],
        })
    return items, nli


def published_rule(item, s):
    """The rule before the correction: a threshold on support odds, blind to contradictions."""
    weakest = item["odds1"].min()
    escalated = abs(weakest - s.tier1_threshold) < s.escalation_margin
    accepted = item["odds2"].min() >= s.tier2_threshold if escalated else weakest >= s.tier1_threshold
    return Judgment.SUPPORTED if accepted else Judgment.NOT_SUPPORTED, escalated


def corrected_rule(item, s):
    escalated = needs_tier2(item["odds1"], item["readings"], s)
    odds2 = item["odds2"] if escalated else None
    return judge_answer(judge_sentences(s, item["odds1"], item["readings"], odds2)), escalated


def tier2_only(item, s):
    return judge_answer(judge_sentences(s, odds2=item["odds2"])), True


SYSTEMS = {  # name -> (rule, threshold objective)
    "published": (published_rule, "accuracy"),
    "published_rule_balanced_thresholds": (published_rule, "balanced_accuracy"),
    "corrected_rule_accuracy_thresholds": (corrected_rule, "accuracy"),
    "corrected": (corrected_rule, "balanced_accuracy"),
    "tier2_accuracy_thresholds": (tier2_only, "accuracy"),
    "tier2_balanced_thresholds": (tier2_only, "balanced_accuracy"),
}


def fit_settings(weakest1, weakest2, y, objective):
    t1, t2 = fit_log_odds_threshold(weakest1, y, objective), fit_log_odds_threshold(weakest2, y, objective)
    return CascadeSettings(t1, t2, float(np.quantile(np.abs(weakest1 - t1), CLOSE_CALLS)))


def share_ci(value, include, groups, seed=0):
    """Mean of `value` over the included items, with a 95% bootstrap interval over source documents."""
    _, g = np.unique(groups, return_inverse=True)
    top, bottom = np.bincount(g, value * include), np.bincount(g, include.astype(float))
    draws = np.random.default_rng(seed).integers(0, len(top), (N_BOOT, len(top)))
    boot = top[draws].sum(1) / bottom[draws].sum(1)
    return {"value": float(top.sum() / bottom.sum()), "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975))}


def evaluate_systems(samples, items, y, kinds):
    groups = np.array([s.group_id for s in samples])
    weakest1, weakest2 = (np.array([i[k].min() for i in items]) for k in ("odds1", "odds2"))
    contradicted = np.array([Reading.CONTRADICTION in i["readings"] for i in items])
    acc = {name: {k: np.zeros(len(y)) for k in ("supported", "indeterminate", "escalated")} for name in SYSTEMS}
    for seed in SEEDS:
        for fold in make_group_kfold_splits(samples, seed=seed):
            fit = np.concatenate([fold["train"], fold["cal"]])
            settings = {o: fit_settings(weakest1[fit], weakest2[fit], y[fit], o)
                        for o in ("accuracy", "balanced_accuracy")}
            for name, (rule, objective) in SYSTEMS.items():
                for i in fold["test"]:
                    judgment, escalated = rule(items[i], settings[objective])
                    acc[name]["supported"][i] += (judgment is Judgment.SUPPORTED) / len(SEEDS)
                    acc[name]["indeterminate"][i] += (judgment is Judgment.INDETERMINATE) / len(SEEDS)
                    acc[name]["escalated"][i] += escalated / len(SEEDS)
    everything, weight = np.ones(len(y), bool), np.where(y == 1, 0.5 / np.mean(y == 1), 0.5 / np.mean(y == 0))
    tasks = np.array([s.task_type for s in samples])
    out = {}
    for name, r in acc.items():
        accept = r["supported"]
        correct = np.where(y == 1, accept, 1 - accept)
        out[name] = {
            "accuracy": share_ci(correct, everything, groups),
            "balanced_accuracy": share_ci(correct * weight, everything, groups),
            "false_positive_rate": share_ci(accept, y == 0, groups),
            "false_negative_rate": share_ci(1 - accept, y == 1, groups),
            "false_positive_rate_conflict": share_ci(accept, kinds == "conflict", groups),
            "false_positive_rate_baseless": share_ci(accept, kinds == "baseless", groups),
            "false_positive_rate_by_task": {t: share_ci(accept, (y == 0) & (tasks == t), groups) for t in np.unique(tasks)},
            "false_negative_rate_by_task": {t: share_ci(1 - accept, (y == 1) & (tasks == t), groups) for t in np.unique(tasks)},
            "indeterminate_share": float(r["indeterminate"].mean()),
            "indeterminate_share_of_supported": float(r["indeterminate"][y == 1].mean()),
            "escalated_share": float(r["escalated"].mean()),
            "accepted_despite_tier1_contradiction": float(accept[contradicted].sum()),
        }
    old, new = acc["published"]["supported"], acc["corrected"]["supported"]
    out["corrected_minus_published"] = {
        "accuracy": share_ci(np.where(y == 1, new - old, old - new), everything, groups),
        "balanced_accuracy": share_ci(np.where(y == 1, new - old, old - new) * weight, everything, groups),
        "false_positive_rate": share_ci(new - old, y == 0, groups),
        "false_negative_rate": share_ci(old - new, y == 1, groups),
    }
    return out


def label_mapping(items, nli, y):
    """What the prototype's mistake does to these scores: reading the contradiction column as support."""
    logits, out = np.array(nli["logits"]), {}
    probs = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
    for name, column in (("entailment_column", 0), ("contradiction_column", 2)):
        best = {}
        for row, (item, condition, sentence) in enumerate(nli["pairs"]):
            if condition == "sentence":
                best[item, sentence] = max(best.get((item, sentence), 0.0), probs[row, column])
        score = np.ones(len(y))
        for (item, _), p in best.items():
            score[item] = min(score[item], p)
        out[name] = {"accuracy_at_0.5": float(((score >= 0.5) == y).mean()), "auroc": float(roc_auc_score(y, score))}
    return out


def calibration_error(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * np.mean(b == k) for k in np.unique(b)))


def reliability(samples, items, y, kinds):
    weakest = {"tier1": np.array([i["odds1"].min() for i in items]), "tier2": np.array([i["odds2"].min() for i in items])}
    groups = [s.group_id for s in samples]
    out = {"calibration": {}, "agreement": {}}
    correct = {}
    for name, odds in weakest.items():
        scaled, verdict = np.zeros(len(y)), np.zeros(len(y), int)
        for fold in make_group_kfold_splits(samples, seed=0):
            fit = np.concatenate([fold["train"], fold["cal"]])
            scaled[fold["test"]] = TemperatureScaler().fit(odds[fit], y[fit]).transform(odds[fold["test"]])
            verdict[fold["test"]] = odds[fold["test"]] >= fit_log_odds_threshold(odds[fit], y[fit], "balanced_accuracy")
        out["calibration"][name] = {
            "ece_raw": calibration_error(1 / (1 + np.exp(-odds)), y), "ece_temperature_scaled": calibration_error(scaled, y)}
        correct[name] = verdict == y
        out[f"{name}_verdict"] = verdict
    v1, v2 = out.pop("tier1_verdict"), out.pop("tier2_verdict")
    wrong1, wrong2 = ~correct["tier1"], ~correct["tier2"]
    out["agreement"] = {
        "raw": float((v1 == v2).mean()), "cohen_kappa": float(cohen_kappa_score(v1, v2)),
        "both_wrong": float((wrong1 & wrong2).mean()),
        "both_wrong_if_independent": float(wrong1.mean() * wrong2.mean()),
    }
    contradiction = np.array([Reading.CONTRADICTION in i["readings"] for i in items])
    table = {k: float(contradiction[kinds == k].mean()) for k in ("conflict", "baseless", "supported")}
    out["tier1_reads_a_contradiction"] = {**table, "by_answer_label": "share of answers with at least one such sentence"}
    return out


def run(samples_dir):
    samples = [VerificationSample(**s) for s in read_json(os.path.join(samples_dir, "ragtruth.json"))["samples"]]
    y = np.array([s.label for s in samples])
    types = development_error_types(read_json(PROTOCOL)["sampling"]["dataset_revision"])
    kinds = np.array([types[s.sample_id] for s in samples])
    if not np.array_equal(kinds == "supported", y == 1):
        raise ValueError("error types and labels disagree")
    items, nli = load_sentences(len(samples))
    readings = [r for i in items for r in i["readings"]]
    passed = [r for i in items for r, o in zip(i["readings"], i["odds1"]) if o >= PUBLISHED.tier1_threshold]
    accepted = np.array([published_rule(i, PUBLISHED)[0] is Judgment.SUPPORTED for i in items])
    return {
        "n": len(y), "n_groups": len({s.group_id for s in samples}),
        "answers": {k: int((kinds == k).sum()) for k in ("supported", "conflict", "baseless")},
        "defect_in_published_settings": {
            "sentences": len(readings), "read_as_contradiction": readings.count(Reading.CONTRADICTION),
            "read_as_contradiction_but_passed_tier1": passed.count(Reading.CONTRADICTION),
            "unsupported_answers": int((y == 0).sum()), "unsupported_answers_accepted": int((accepted & (y == 0)).sum()),
        },
        "label_mapping": label_mapping(items, nli, y),
        "systems": evaluate_systems(samples, items, y, kinds),
        "reliability": reliability(samples, items, y, kinds),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    out = run(args.samples_dir)
    write_json(args.out, out, indent=1)
    for name, r in out["systems"].items():
        print(name, {k: [round(v[x], 3) for x in ("value", "ci_low", "ci_high")] if isinstance(v, dict) and "value" in v
                     else round(v, 3) for k, v in r.items() if "by_task" not in k})
    print({k: out[k] for k in ("answers", "defect_in_published_settings", "label_mapping", "reliability")})


if __name__ == "__main__":
    main()
