# Audit report: Meta-Judge

> Paths below are as they were on 26 December. Since then the v1 scripts moved to `legacy/prototype_v1/`, the SADR study scripts to `legacy/sadr_v2/`, and older reports to `docs/archive/`. `paper/` is a withdrawn draft and is not published here.

Date: 2026-12-26. Scope: the uncommitted v2 project on top of commit `775e4fa`.
The earlier audit of the v1 prototype is kept at [docs/archive/AUDIT_REPORT_2026-12-20_legacy.md](archive/AUDIT_REPORT_2026-12-20_legacy.md). Its main findings (inverted NLI label, constant-zero judge) still stand and are not repeated here.

## Conclusion

The v2 engineering is much better than v1: tests pass, folds are grouped, and negative results are partly disclosed. **The paper's main claims still do not hold, and `paper/main.tex` and its arXiv tarball should not be submitted.**

- No router, SADR included, beats the best simple baseline on any of the three datasets, with the original or the corrected inputs.
- The headline harm-control result is true by construction.
- Judges were given whole responses instead of single claims, which badly weakened Tier 2.

## Severity

- **Critical:** invalidates a main conclusion.
- **High:** a reviewer could reject on this alone.
- **Medium:** weakens evidence or reproducibility.
- **Low:** maintenance.

## Critical issues

### C1. The harm-control result is a tautology
- **Where:** `scripts/run_complete_benchmark.py:288` `run_beta_asymmetry_eval`; `paper/main.tex:83`, `:405`, `:436`, `:556`.
- **Problem:** the rule escalates when `p_rescue - beta * p_harm > 0`. Raising beta can only shrink the escalated set, so the harm count cannot rise. "9 of 9 monotone" would hold for random predictions. No comparison at an equal number of escalations was made.
- **Evidence:** with 10 CV seeds and the escalation count matched, beta = 3 gave little or no benefit over the ordinary ranking. Harm / rescue / accuracy: Fixed-RAG 4.7/10.6/.6560 vs 5.7/12.5/.6605; HaluEval 3.8/5.3/.7490 vs 4.2/6.1/.7500; RAGTruth 3.7/16.7/.6508 vs 5.5/18.1/.6492.
- **Correction:** compare only at matched coverage. Withdraw H3.
- **Verify:** `tests/test_validity.py::test_harm_monotonicity_in_beta_holds_for_random_probabilities`; the `harm_weight` block in `results/validity_v3/*.json`.

### C2. Static baselines were weakened
- **Where:** `src/meta_judge/pipeline.py:186`, `:367`, `:369`; `run_significance_suite` (`:575`).
- **Problem:** judges are thresholded for balanced accuracy but scored on accuracy. Raw judges and the majority class are not in the router comparisons.
- **Evidence:** RAGTruth Tier 1 drops from 0.6750 (raw) to 0.6000, below the majority class (0.6708). Fixed-RAG Tier 2 drops from 0.6800 to 0.6350. The reported RAGTruth win over Tier 1 disappears against raw Tier 1 (31 wins, 34 losses at 30% budget).
- **Correction:** tune thresholds for the reported metric and always report majority, raw and tuned baselines.
- **Verify:** the `accuracy` and `best_static` fields in `results/validity_v3/*.v2.json`.

### C3. Whole responses were scored as one claim
- **Where:** `eval_claims` in the extraction scripts; `src/meta_judge/judges.py` `MiniCheckJudge.score_batch`.
- **Problem:** MiniCheck is meant for sentence-level claims. RAGTruth responses have a median of 125 words and a maximum of 288.
- **Correction:** split into sentences, take the maximum over chunks, then the minimum over sentences.
- **Evidence:** on the same 240 items, sentence-level input raised Tier-2 AUROC from 0.692 to 0.783.
- **Verify:** compare the `whole` and `sentence` files in `results/validity_v3`.

## Old versus corrected results

These results are **exploratory**: the data had already been inspected. Values are means over 10 CV seeds, with thresholds tuned for accuracy. Intervals are 95% bootstraps over source groups. Budgets are the share of items escalated.

### What the input fixes changed (same 240 RAGTruth items)

| Judge input | Tier-1 AUROC | Tier-2 AUROC |
|---|---|---|
| Original v2: whole response, Tier 2 limited to 320 words | 0.667 | 0.688 |
| Whole response, full document for both judges | 0.624 | 0.692 |
| Sentence-level claims, full document for both judges | 0.714 | 0.783 |

Sentence splitting mattered most. Removing the truncation alone changed Tier-2 AUROC by only 0.004, so C3 is a design flaw but **not** the main cause of the weak Tier 2.

### Main comparison at 30% escalation

| Dataset and input | Best simple baseline | Random | Confidence | Diff-01 | Cascade Routing | SADR | SADR minus best baseline |
|---|---|---|---|---|---|---|---|
| RAGTruth, 450 items, sentence | 0.7269 (Tier 2 only) | 0.6873 | 0.7078 | 0.7009 | 0.7084 | 0.7027 | -0.024 [-0.051, +0.002] |
| HaluEval-QA, 400 items | 0.7608 (Tier 1 logistic) | 0.7350 | 0.7408 | 0.7565 | 0.7555 | 0.7562 | -0.005 [-0.024, +0.016] |
| Fixed-RAG-QA, 200 items (diagnostic) | 0.6750 (Tier 2 raw) | 0.6350 | 0.6605 | 0.6580 | 0.6655 | 0.6585 | -0.017 [-0.075, +0.042] |

- **Correction, 27 December:** the RAGTruth row was run without the two encoder features. With them, SADR minus the best baseline is -0.014 [-0.043, +0.013]. The conclusion is unchanged. See [docs/HOLDOUT_PREFREEZE_AUDIT.md](HOLDOUT_PREFREEZE_AUDIT.md).
- **No router beats the best simple baseline.** Over all 15 configurations there are 300 router comparisons. One is above the baseline (SADR at 50% on the 240-item subset: +0.033 [+0.006, +0.061]) and 37 are below. That single result reverses on the full 450 items (-0.015 [-0.035, +0.005]).
- **SADR does beat random escalation** in all three rows. The routing signal is real, but small.
- **SADR is not better than plain confidence routing** in any of the three rows once confidence is centred on the actual threshold.
- **There is a cost argument.** On RAGTruth, confidence routing at 30% escalation recovers about two thirds of Tier 2's gain over tuned Tier 1 (0.6702 to 0.7078, of 0.7269). This is a trade-off, not an accuracy win.
- **Caveat:** the best baseline was picked on the same data, which slightly favours it. The confirmatory run must fix it in advance.

### How much the weakened baseline mattered (original v2 judge outputs, RAGTruth)

| Tier-1 baseline | Tier-1 accuracy | SADR at 30% | Apparent gain |
|---|---|---|---|
| Balanced-accuracy threshold (as in v2) | 0.5967 | 0.6629 | +0.066 |
| Accuracy threshold | 0.6567 | 0.6779 | +0.021 |
| Raw 0.5 threshold | 0.6750 | 0.6779 | +0.003 |

### Harm weight at a matched number of escalations

RAGTruth, sentence input, about 76 escalations. "Ordinary" is SADR with beta = 1.

| Ranking | Harms | Rescues | Accuracy |
|---|---|---|---|
| SADR, beta = 3 | 8.6 | 17.9 | 0.6909 |
| SADR, ordinary | 11.2 | 21.7 | 0.6936 |
| Cascade Routing plug-in, beta = 3 | 10.1 | 20.5 | 0.6933 |

Beta avoids some harms but gives up more rescues. The accuracy difference is -0.003 [-0.009, +0.004]. It was never significantly positive in any configuration.

## High-severity issues

### H1. Fixed-RAG-QA shares passages across folds
- **Where:** `src/meta_judge/data.py:277` `load_fixed_rag_qa`; claim at `paper/main.tex:224`.
- **Problem:** `group_id` is one per question, but questions retrieve from one small corpus.
- **Evidence:** 87% of items share a passage with another item. **152 of 200 items form a single connected component**, so passage-disjoint cross-validation is not possible with this data.
- **Correction:** drop it as evidence, or rebuild it with a separate corpus per fold.
- **Verify:** the `leakage` block in `results/validity_v3/fixed_rag_qa.*.json`.
- **RAGTruth is largely clean.** The same check flags 29% of its items, but all 492 shared passages in data2txt are JSON boilerplate such as opening hours. A few QA and summary passages do overlap.

### H2. Fixed-RAG-QA measures the wrong thing
- **Where:** `src/meta_judge/data.py:397`.
- **Problem:** labels mean "answer matches the gold answer" (F1 of at least 0.5), while the judges test "answer is supported by the passages". The generator also saw only the first 900 characters, less than the judges.
- **Correction:** use human support labels, or describe it as an answer-correctness proxy.

### H3. Selection on the test data
- **Where:** `run_significance_suite` (`best_sadr`), `run_auac_bootstrap_ci`; `paper/main.tex:225`, `:427`.
- **Problem:** the best backbone was picked per dataset on the same out-of-fold results. The "a-priori" SADR-GBDT was itself chosen for the best 5-seed mean. The 0.6950 headline is the best cell of 3 backbones x 5 betas on one seed; the 10-seed mean is about 0.656. Against pipeline Tier 1, p = 0.0026 becomes 0.116 after correcting for 45 cells.
- **Correction:** fix one method in advance and test it once on unseen groups.
- **Verify:** `configs/validity_protocol.json` predates the hold-out results.

### H4. "Pre-specified" hypotheses have no record
- **Where:** `paper/main.tex:79`, `:543`.
- **Problem:** everything is uncommitted and dated 20 December. H2's second part (harm-constrained superiority) was never tested.
- **Correction:** say "exploratory", or register the protocol before the confirmatory run.

### H5. Tier 2 is not clearly stronger or costlier
- **Evidence:** on HaluEval, Tier 2 (0.6775) is weaker than Tier 1 (0.7425). Tier-2/Tier-1 latency ratios were 0.70, 1.10 and 7.88 across datasets. RAGTruth-QA NLI AUROC was 0.534, near chance.
- **Correction:** add a stronger judge, and count the cost of Tier 1 and the feature encoders.

### H6. Confidence routing was handicapped
- **Where:** `src/meta_judge/routers.py:170` `CalibratedConfidenceRouter.score`.
- **Problem:** uncertainty peaks at probability 0.5, but the decision threshold is often elsewhere (mean 0.369 to 0.609). Raw confidence and entropy also rank items identically, so they count as one baseline.
- **Correction:** measure distance from the actual threshold.
- **Verify:** `test_uncertainty_peaks_at_decision_threshold`.

### H7. "CPU-only, no CUDA" is wrong for this machine
- **Where:** `paper/main.tex:234`, `:567`.
- **Evidence:** PyTorch detects an RTX 3050 Laptop GPU (6 GB), which ran the new extraction. The stated reason for small samples does not hold.

### H8. The novelty claim is pre-empted
See [NOVELTY_ASSESSMENT.md](NOVELTY_ASSESSMENT.md).

### H9. The two judges read different text
- **Where:** `scripts/run_pilot_extract.py:213` `run_minicheck_missing` (`max_words=320`, one chunk).
- **Problem:** on RAGTruth, Tier 1 read the whole document in overlapping chunks and Tier 2 read only the first 320 words. "Tier-2 harm" is therefore mixed with missing evidence.
- **Evidence:** 46.2% of RAGTruth pilot documents were cut (summary 73.8%, data2txt 47.5%, QA 17.5%). On Fixed-RAG-QA 48.5% exceed the limit; there Tier 1 was also cut, at 300 words.
- **Measured effect:** small. Full documents alone moved Tier-2 AUROC from 0.688 to 0.692. It is rated High because it makes the comparison unfair, not because it explains the results.
- **Correction:** `scripts/extract_symmetric.py` gives both judges the same complete chunks.
- **Verify:** `test_chunks_cover_whole_document_and_fit_budget`; `n_pairs_truncated` in `cache/extracted_v3`.

## Medium-severity issues

| ID | Where | Problem | Correction | Verify |
|---|---|---|---|---|
| M1 | `src/meta_judge/stats.py` | Intervals and McNemar treat items as independent; RAGTruth has 240 items in 157 groups | `cluster_bootstrap_ci` | `test_cluster_bootstrap_is_wider_when_items_are_duplicated` |
| M2 | `paper/main.tex:310` | CV seeds re-split the same data; they are not independent replications | Reword; use group intervals | Read the caption |
| M3 | `results/benchmark/INDEPENDENT_AUDIT_REPORT.md` | "Independent" check recomputes arithmetic from the same saved predictions | Call it a recomputation check | Compare inputs |
| M4 | `src/meta_judge/pipeline.py:330` | Scores from five fold models are ranked together | Match budgets within each fold | New runner does this |
| M5 | `src/meta_judge/routers.py:47` | Cost is divided by the test-batch mean, so a decision depends on other test items | Store the training mean | Score one item alone and in a batch |
| M6 | `src/meta_judge/data.py:277` | Cache check ignores `f1_threshold` | Add it to the check | Change the threshold and reload |
| M7 | `src/meta_judge/data.py:277` | Only the first SQuAD gold answer is used | Take the maximum over answers | Unit test with two answers |
| M8 | `src/meta_judge/judges.py` | No model revisions pinned | Save commit hashes | Inspect outputs |
| M9 | `src/meta_judge/judges.py` `OllamaJudge` | No temperature set; probabilities are hard 0/1; cache write is not atomic | Set temperature 0, write to a temporary file | Run the same prompt twice |
| M10 | `experiment.py` | Calls the LLM for every item, so it saves no cost | Describe as offline simulation | Count calls |
| M11 | `collect_llm_labels.py:39` | Runs on import and uses a shorter context than the pipeline, so cache keys do not match | Archive it | Compare keys |
| M12 | `models.py:121`, `judges.py:189` | v1 NLI context is cut to 500 characters | Archive v1 | Read the code |
| M13 | `src/meta_judge/pipeline.py` | Latency was measured in length-sorted batches; token cost barely tracks it (correlation 0.015, 0.755, 0.366) | Time single items after warm-up | Repeat timing |

## Low-severity issues

- `ExperimentConfig` (`src/meta_judge/config.py:52`) is not used by the scripts.
- Judge code exists in three places, and retrieval code in two.
- `update_json.py:4` reads `your_log.txt`, which does not exist.
- `requirements.txt` gives ranges only; there is no lock file.
- All of v2 was uncommitted, so one accident could have lost it. Fixed on 27 December.
- The repository URL in `paper/main.tex` was not checked against the intended account.

- **Added 27 December:** RAGTruth QA answers are scored as "Question: ... Answer: ...". In 5 of 150 QA items the question became a claim of its own. AUROC is unchanged to within 0.001, so the results stand.

## Security and licensing

- A pattern scan for OpenAI, Hugging Face, Google, GitHub and AWS keys found none in the working tree or the git history. Pattern scans can miss unusual formats.
- `models.py:58` reads `OPENROUTER_API_KEY` from the environment and stops if it is missing. This is correct.
- HaluBench is CC-BY-NC and requires an explicit opt-in. Keep it out of any commercial use.

## Are the paper's conclusions supported?

| Hypothesis | Paper | This audit |
|---|---|---|
| H1: SADR beats one-sided and confidence routing | Partial | Beats the legacy one-sided forest only. Not better than a properly centred confidence rule |
| H2: better AUAC, and superiority under a harm limit | Falsified at beta = 1 | Agreed. The harm-limit part was not tested |
| H3: harm control through beta | Supported | **Withdraw** (C1) |
| H4: feature groups and cost normalisation | Mixed | Exploratory; re-run on corrected inputs |
| H5: transfer to other domains | Mixed or negative | Exploratory; the negative finding fits the literature |

## What was checked

- **Tests:** 49 passed, 0 failed: 38 existing and 11 new. They ran on CPU in four parallel groups.
- **Original code and results:** a file comparison with the backup shows no existing source, result or paper file changed. Only `AUDIT_REPORT.md` was replaced. The original 465-cell check still passes (maximum difference 8.3e-17).
- **New extraction:** 7,610 pairs per judge, about 3.6 minutes for Tier 1 and 11 minutes for Tier 2, at no API cost. Two pairs per judge exceeded 512 tokens.
- **Not checked:** the legacy v1 pipeline end to end, Ollama and OpenRouter calls, and the paper's bibliography beyond the entries marked in the novelty assessment.
