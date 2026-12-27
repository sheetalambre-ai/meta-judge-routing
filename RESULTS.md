# Results

Every number here can be recomputed with `python scripts/reproduce.py`, except where marked. Terms are defined in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

All results are **exploratory**. They come from 450 RAGTruth development answers (303 supported, 147 not) that were also used while the method was built. Brackets are 95% bootstrap intervals over source documents.

## 1. Correction to the decision rule

The rule published until 27 December 2026 could accept a claim the source contradicts:

- Tier 1 read 206 of 3,211 sentences as contradictions. **192 of them still passed its cut-off.**
- The cascade accepted 102 of 147 unsupported answers.

Two causes: the cut-off was tuned for plain accuracy on data where 67% of answers are supported, which rewards accepting almost everything, and contradiction was never checked separately.

| Cross-validated, % | Published | Corrected | Change |
|---|---|---|---|
| Unsupported answers accepted | 60.3 [53.1, 67.3] | **16.0** [10.3, 22.4] | −44.3 [−51.7, −37.2] |
| Supported answers not accepted | **14.8** [11.2, 18.5] | 43.0 [37.4, 48.8] | +28.3 [+23.8, +33.0] |
| Balanced accuracy | 62.5 [58.5, 66.4] | **70.5** [64.9, 75.9] | +8.0 [+2.2, +14.1] |
| Accuracy | **70.4** [66.4, 74.3] | 65.8 [61.4, 70.0] | −4.6 [−9.7, +0.6] |

The correction trades one error for another. It is not an improvement on every measure.

**Which part did the work?** Mostly the thresholds.

| Rule | Thresholds tuned for | Unsupported accepted | Supported not accepted | Balanced accuracy | Escalated |
|---|---|---|---|---|---|
| Published | accuracy | 60.3 | 14.8 | 62.5 | 30% |
| Published | balanced accuracy | 20.5 | 35.5 | 72.0 | 30% |
| Corrected | accuracy | 26.9 | 31.0 | 71.1 | 61% |
| **Corrected (shipped)** | balanced accuracy | 16.0 | 43.0 | 70.5 | 35% |
| Tier 2 on everything | accuracy | 40.0 | 19.7 | 70.1 | 100% |
| Tier 2 on everything | balanced accuracy | 18.0 | 33.4 | **74.3** | 100% |

- With balanced thresholds, the contradiction check does not raise balanced accuracy. It is kept because it guarantees that a sentence Tier 1 reads as contradicted is never reported as supported.
- Tier 2 on everything has the highest balanced accuracy.
- **The corrected tool is close to unusable on structured data.** It does not accept 80.5% [69.7, 89.5] of supported answers that describe structured records (published rule: 34.8%).

## 2. Stress test: contradictions still get through

100 supported sentences were each checked unchanged, with a number changed, negated, and against an unrelated source. Share accepted as supported, %:

| | Published | Corrected | Tier 2 only |
|---|---|---|---|
| Unchanged (should be accepted) | 100 | 86 [79, 92] | 93 [87, 97] |
| Number changed | 94 [89, 98] | 53 [43, 63] | 74 [65, 83] |
| Negated | 95 [91, 99] | 48 [38, 58] | 87 [80, 93] |
| Unrelated source | 81 [73, 88] | 32 [23, 41] | 10 [5, 16] |

**About half of the contradicted claims are still accepted.** Tier 1 often reads them as entailed with high confidence, so they are neither flagged nor escalated. No rule built on Tier 1's reading can catch these.

The edits are mechanical and some do not make the sentence false. Without the sentences about the text itself ("a summary in 77 words"), the corrected rule accepts 49, 43 and 25. The base sentences come from the data used to set the thresholds.

## 3. Routing

At 30% escalation, difference from Tier 2 on everything, in points:

| Router | Accuracy (accuracy-tuned) | Balanced accuracy (balanced-tuned) |
|---|---|---|
| Cascade Routing | −1.0 [−3.8, +1.7] | −2.4 [−5.9, +1.0] |
| SADR | −1.4 [−4.3, +1.3] | −2.9 [−6.4, +0.4] |
| Confidence rule | −1.9 [−4.9, +1.0] | −2.0 [−5.2, +1.2] |
| Diff-01 | −2.1 [−4.9, +0.7] | −3.3 [−6.8, −0.1] |
| Random | −4.0 [−6.8, −1.2] | −4.9 [−8.3, −1.6] |

No router beats Tier 2 on everything under either objective. **There is no evidence that routing improves evaluation quality.** The first column was published before and is unchanged: it used the correct label mapping.

## 4. Judge reliability

| | Tier 1 | Tier 2 |
|---|---|---|
| AUROC | 0.725 | 0.797 |
| Calibration error, raw | 0.37 | 0.44 |
| Calibration error, temperature scaled | 0.21 | 0.20 |

- **Agreement** between the judges is 69.6% (Cohen's kappa 0.39).
- **Errors are shared.** Both are wrong on 17.3% of answers, against 10.4% if their errors were independent.
- **Contradiction readings are informative but weak.** Tier 1 sees one in 54% of answers with a conflict, 29% with unfounded claims only, and 17% of supported answers.
- **Scores are not probabilities**, even after temperature scaling.

## 5. Status of earlier results

| Result | Status |
|---|---|
| Prototype: 67.75% accuracy at 18% of the cost | **Invalid.** Support was read from the contradiction output, and the LLM judge answered 0 on every item. 67.75% is what always answering 0 scores. The raw outputs no longer exist, so it cannot be recomputed |
| Version 2 (SADR study) | **Withdrawn.** All 465 stored cells recompute from the saved predictions†, so the arithmetic was right. The design was not: see [docs/AUDIT.md](docs/AUDIT.md) |
| Version 3 router comparison | **Reproduced**, for accuracy-tuned thresholds |
| Version 3 latency (0.80 s against 1.10 s) | **Outdated.** Measured with the published rule. The corrected rule escalates 35% instead of 30% and has not been timed |
| Hold-out test | **Not run** |

† From local files that are not published.

The effect of the prototype's label error can be measured on the current scores: reading the contradiction column as support gives an AUROC of 0.38 and 33.1% accuracy at a cut-off of 0.5, against 0.72 and 56.2% for the correct column.
