"""Do the judges tell supported, contradicted and unrelated evidence apart? Controlled edits, real models.

    python scripts/stress_test.py --samples-dir DIR            # score and evaluate (about 2 minutes on a laptop GPU)
    python scripts/stress_test.py --samples-dir DIR --saved    # evaluate the committed scores only

Base sentences come from development answers that annotators marked as fully supported and contain a number.
Each is checked four times: unchanged, with the number changed, negated, and against an unrelated source.
The edits are mechanical, so a few may not change the meaning. No text is saved.
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
import torch

from build_holdout import read_json
from evaluate_judgments import PUBLISHED, corrected_rule, published_rule, share_ci, tier2_only
from extract_symmetric import SAMPLES_DIR, _ROOT, write_json
from meta_judge.cascade import CascadeSettings, support_log_odds
from meta_judge.judgment import Judgment, nli_reading
from meta_judge.scoring import load_judge, score_pairs
from meta_judge.validity import split_claim_sentences, token_window_chunks

SCORES = os.path.join(_ROOT, "data", "dev_scores", "stress_test.json")
OUT = os.path.join(_ROOT, "data", "results", "stress_test.json")
N_BASE, SEED = 100, 0
CONDITIONS = ("unchanged", "number_changed", "negated", "unrelated_source")
# Sentences about the text rather than its content: changing their number may not make them false.
_ABOUT_TEXT = re.compile(r"\b(summary|words|passages?)\b", re.IGNORECASE)
_VERB = re.compile(r"\b(is|are|was|were|has|have|had|can|will)\b")
_NUMBER = re.compile(r"(?<![\w.,-])(\d{1,4})(?![\w.,:%/-]*\d)(?=\b)")


def change_number(sentence, source):
    """Replace the first plain number with one that appears nowhere in the source."""
    match = _NUMBER.search(sentence)
    if not match:
        return None
    value = int(match.group(1))
    for new in (value + step for step in (3, 7, 12, 25, 60)):
        if not re.search(rf"\b{new}\b", source):
            return sentence[:match.start()] + str(new) + sentence[match.end():]
    return None


def negate(sentence):
    """Insert "not" after the first auxiliary verb, unless the sentence is already negative."""
    if re.search(r"\b(not|no|never)\b|n't", sentence):
        return None
    match = _VERB.search(sentence)
    return sentence[:match.end()] + " not" + sentence[match.end():] if match else None


def build_cases(samples):
    """At most one base sentence per source document, in a fixed random order."""
    rng = np.random.default_rng(SEED)
    cases, used = [], set()
    for i in rng.permutation(len(samples)):
        s = samples[i]
        if s["label"] != 1 or s["group_id"] in used:
            continue
        for sentence in split_claim_sentences(s["claim"]):
            changed, negated = change_number(sentence, s["document"]), negate(sentence)
            if changed and negated:
                other = next(samples[j] for j in rng.permutation(len(samples)) if samples[j]["task_type"] != s["task_type"])
                claims = (sentence, changed, negated, sentence)
                sources = (s["document"],) * 3 + (other["document"],)
                cases += [{"sample_id": s["sample_id"], "group_id": s["group_id"], "condition": c,
                           "about_text": bool(_ABOUT_TEXT.search(sentence)), "claim": claim,
                           "source": source} for c, claim, source in zip(CONDITIONS, claims, sources)]
                used.add(s["group_id"])
                break
        if len(used) == N_BASE:
            break
    return cases


def score(cases):
    """Raw logits of both judges. One judge is on the GPU at a time, so 6 GB is enough."""
    judge = load_judge("nli")
    pairs = [(i, c["condition"], 0, window, c["claim"]) for i, c in enumerate(cases)
             for window in token_window_chunks(c["source"], c["claim"], judge.tokenizer)]
    out = {"cases": [{k: c[k] for k in ("sample_id", "group_id", "condition", "about_text")} for c in cases],
           "pairs": [p[0] for p in pairs]}
    out["nli"] = np.round(score_pairs(judge, pairs, 4)[0], 5).tolist()
    del judge
    torch.cuda.empty_cache()
    out["minicheck"] = np.round(score_pairs(load_judge("minicheck"), pairs, 4)[0], 5).tolist()
    return out


def evaluate(saved):
    logits, case_of = np.array(saved["nli"]), np.array(saved["pairs"])
    odds1, odds2 = support_log_odds(logits, "nli"), support_log_odds(np.array(saved["minicheck"]), "minicheck")
    items = []
    for i in range(len(saved["cases"])):
        rows = np.flatnonzero(case_of == i)
        best = rows[np.argmax(odds1[rows])]
        items.append({"odds1": odds1[[best]], "readings": [nli_reading(logits[best])], "odds2": odds2[rows].max(keepdims=True)})
    conditions = np.array([c["condition"] for c in saved["cases"]])
    groups = np.array([c["group_id"] for c in saved["cases"]])
    about_text = np.array([c["about_text"] for c in saved["cases"]])
    out = {"n_base_sentences": int((conditions == "unchanged").sum()),
           "n_about_text": int((about_text & (conditions == "unchanged")).sum())}
    current = CascadeSettings.load()
    for name, rule, settings in (("published", published_rule, PUBLISHED), ("corrected", corrected_rule, current),
                                 ("tier2_only", tier2_only, current)):
        judgments = [rule(item, settings)[0] for item in items]
        accepted = np.array([j is Judgment.SUPPORTED for j in judgments], float)
        out[name] = {c: {"accepted_as_supported": share_ci(accepted, conditions == c, groups),
                         "accepted_without_about_text": share_ci(accepted, (conditions == c) & ~about_text, groups),
                         "judgments": {j.value: int(sum(x is j for x, k in zip(judgments, conditions) if k == c))
                                       for j in Judgment if any(x is j for x, k in zip(judgments, conditions) if k == c)}}
                     for c in CONDITIONS}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--saved", action="store_true", help="use the committed scores instead of the models")
    args = ap.parse_args()
    if not args.saved:
        write_json(SCORES, score(build_cases(read_json(os.path.join(args.samples_dir, "ragtruth.json"))["samples"])))
    out = evaluate(read_json(SCORES))
    write_json(OUT, out, indent=1)
    for rule in ("published", "corrected", "tier2_only"):
        for c in CONDITIONS:
            r = out[rule][c]
            print(f"{rule:10s} {c:17s} accepted {r['accepted_as_supported']['value']:.2f} "
                  f"[{r['accepted_as_supported']['ci_low']:.2f}, {r['accepted_as_supported']['ci_high']:.2f}] "
                  f"without sentences about the text {r['accepted_without_about_text']['value']:.2f} {r['judgments']}")


if __name__ == "__main__":
    main()
