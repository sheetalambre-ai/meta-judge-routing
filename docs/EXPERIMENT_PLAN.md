# Experiment plan

Date: 2026-12-26. Everything runs locally at no API cost unless stated. Expected outcomes are hypotheses, not results.

## What exists now

| Area | Status |
|---|---|
| Data | RAGTruth (human labels), HaluEval-QA (LLM-generated errors), Fixed-RAG-QA (proxy labels, not usable as evidence) |
| Splits | Grouped 5-fold CV with a separate calibration part. Sound for RAGTruth and HaluEval |
| Baselines | Majority, raw, tuned and logistic judges; random, confidence, Diff-01, Cascade Routing; stacked logistic |
| Statistics | Source-group bootstrap; 10 CV seeds (re-splits, not independent samples) |
| Cost and latency | Escalation share only. No valid latency measurement yet |
| Failure analysis | Not done on corrected inputs |

## Missing experiments, ranked

1. **Confirmatory test on unseen RAGTruth groups (E1).** Without it, every result is exploratory.
2. **A stronger Tier 2 (E4).** Tests whether the negative result is specific to this pair of small judges.
3. **Effect of each evaluation flaw (E2).** This is the proposed contribution.
4. **Specialist detector baselines (E5):** LettuceDetect or a similar encoder trained for RAGTruth.
5. **Error analysis (E3):** shared errors by task type.
6. **Real latency (E6)**, single items after warm-up.
7. **Second human-labelled dataset (E7),** for example LLM-AggreFact subsets. Check its licence and its overlap with RAGTruth.

## Minimum experiment matrix

| ID | Research question | Hypothesis | Baselines | Methods | Data | Metrics | Ablation | Interpretation | Cost |
|---|---|---|---|---|---|---|---|---|---|
| **E1** | Does learned deferral beat simple choices on unseen data? | No router beats Tier 2 alone in accuracy; confidence matches learned routers | Tier 1 tuned, **Tier 2 tuned (fixed comparator)**, majority, random at the same count | Confidence, Diff-01, Cascade Routing, SADR | 1,000 RAGTruth train groups x 2 responses, plus 860 test items in 145 groups | Accuracy, balanced accuracy, harm, rescue; group intervals | 10, 20, 30 and 50% escalation | Interval above 0: routing helps. Below 0 or tight around 0: supports the negative claim. Wide: inconclusive | About 1.5 GPU hours |
| **E2** | Which evaluation flaws create false wins? | Weak thresholds inflate gains most | Fully corrected protocol | Re-introduce one flaw at a time: threshold, whole claims, truncation, unmatched coverage, item-level intervals | E1 data | Change in the apparent gain over baseline | The flaws are the ablation | A flaw matters if it changes the sign or significance | Under 1 hour, plus about 30 GPU minutes for truncated inputs |
| **E3** | Why is the gain small? | Judges make shared errors, and rescues are hard to predict | Independence expectation | Error overlap, oracle gap, disagreement AUROC | E1 data | Overlap ratio, AUROC, by task | Task type, response length | High overlap means the limit is the judges, not the router | CPU minutes, plus 2 hours of manual reading |
| **E4** | Does a stronger Tier 2 change the answer? | Cascades help more when Tier 2 is clearly better | Same as E1 | Same routers | 450 development items first, E1 data if promising | Same, plus cost ratio | Quantised vs full precision on a small sample | If still no gain, the claim generalises further | Unmeasured. Time 20 items first; stop if the total exceeds 6 hours |
| **E5** | Is a single specialist better than any cascade? | Yes, on RAGTruth | Best cascade from E1 | LettuceDetect | RAGTruth test items **only**, because it was trained on the train split | Accuracy, AUROC | None | If so, the cascade needs a different justification | Under 1 GPU hour; the model download needs approval |

**Essential for a preprint:** E1, E2, E3 and E4. **Strongly advised:** E5.

## How the costs were estimated

- Measured on 26 December for RAGTruth at sentence level: 34 pairs per second for Tier 1 and 11 for Tier 2, with about 15.5 pairs per response (including the whole-response condition).
- E1 has 2,860 responses, or 39,286 pairs at sentence level (counted): about 19 minutes for Tier 1 and 60 for Tier 2 at the measured speeds. The script's own estimate is lower because it uses an earlier, faster timing.
- **Precision:** the interval half-width was about 0.027 with 303 groups. From the development variance it should be about 0.011 to 0.013 with 1,118 clusters, enough to detect a difference of 1.6 to 1.9 points with 80% power. This leaves out refitting variability.
- **Disk:** 9.3 GB free. E4 should use a model already in the cache.

## E4 candidates

| Model | Status | Concern |
|---|---|---|
| Qwen3-4B, 4-bit | In the cache; `bitsandbytes` is installed | Needs a newer `transformers` than 4.41. Use a separate environment |
| Qwen2.5-1.5B-Instruct | In the cache; fits in 6 GB | May not be stronger than MiniCheck; check first |
| Bespoke-MiniCheck-7B | Not downloaded | Several GB of the remaining disk; needs approval |
| Paid frontier API | Not used | Costs money; needs explicit approval and a budget |

First check on the 450 development items: if the candidate's AUROC is not clearly above 0.797 (MiniCheck), it is not a stronger Tier 2.

## Rules for the confirmatory run

1. Commit the code and protocol locally **before** scoring the hold-out.
2. Record this amendment first: add the 1,000 train groups, and fix Tier 2 (tuned) as the comparator for RAGTruth.
3. Primary test: SADR minus Tier 2 at 30% escalation. Secondary tests use Holm correction.
4. The primary result pools all items with cluster-grouped cross-validation. Training on the train groups and testing on the test groups is a descriptive check.
5. Neither model card lists RAGTruth as training data. The training-data appendix of the MiniCheck paper still has to be read in full.
6. Report the result whichever way it comes out.

## Commands

```powershell
python scripts/extract_symmetric.py --estimate
```
```powershell
python scripts/run_validity_benchmark.py ragtruth_dev --inputs sentence
```

### Hold-out (E1)

The sampler, manifest and protocol exist: `scripts/build_holdout.py`, `configs/holdout_manifest.json` and `configs/holdout_protocol.json`. The protocol file is authoritative where it differs from this plan. `scripts/run_holdout.py` refuses to score until `src/meta_judge`, `scripts` and `configs` are fully committed **and** a separate approval file is committed. The pooled result is cross-validation on a mixed pool, not official test-set performance. Aggregate label rates for the unseen pools were seen before the protocol was written; see `docs/HOLDOUT_PREFREEZE_AUDIT.md`. **No hold-out item has been scored.**

```powershell
python scripts/build_holdout.py --check
```
```powershell
python scripts/run_holdout.py status
```

49 unseen source groups (47 train, 2 test) are excluded because they share a passage or a business with the development sample.
