# Experiment log

Oldest first. Entries are not rewritten. Corrections are added as new entries.

| Date | Experiment | Data | Outcome | Status |
|---|---|---|---|---|
| 2026-06-07 (commit date) | Prototype cascade with an NLI and an LLM judge | 400 items | 67.75% accuracy at 18% of the cost | Invalid: inverted label, failed requests saved as verdicts |
| 2026-12-20 | Version 2 benchmark of SADR and other routers | HaluEval, RAGTruth, a self-made question set | SADR reported as better | Withdrawn: unfair baseline, leakage, whole answers scored as one claim |
| 2026-12-26 to 27 | Version 3: sentence-level scoring, matched escalations, clustered intervals | RAGTruth, 450 items | No router beats Tier 2 on everything | Reproduced |
| 2026-12-27 | Latency of the live cascade | 100 of those items | 0.80 s against 1.10 s for Tier 2 | Outdated: older decision rule |
| 2026-12-27 | Hold-out protocol | RAGTruth, 2,860 other items | None | Locked, not run |

## 2026-12-27: contradiction scoring audit

- **Question:** can evidence that contradicts a claim be scored as support?
- **Prototype:** yes. `legacy/judges.py:127` reads column 2, which is "contradiction" for this model.
- **Published version 3:** the label mapping was right, but the decision rule still allowed it. Of 206 sentences read as contradictions, 192 passed the Tier 1 cut-off.
- **Change:** five explicit judgments, thresholds tuned for balanced accuracy, and escalation of any acceptance that Tier 1 does not read as entailed.
- **How the rule was chosen:** ten rule variants were compared, each under both threshold objectives, on the same 450 items. Requiring that contradictions are never accepted was fixed as a goal, not picked by score. The estimates may still be slightly optimistic.
- **Outcome:** [RESULTS.md, section 1](RESULTS.md#1-correction-to-the-decision-rule).

## 2026-12-27: revalidation

- Version 3: all 144 published numbers reproduce exactly.
- Version 2: 465 stored cells recompute from the saved predictions. Local files only.
- Prototype: cannot be recomputed. All 217 rows in its case tables show an LLM verdict of 0.

## 2026-12-27: stress test with controlled edits

- **Hypothesis:** the corrected rule rejects most negated claims, changed numbers and unrelated sources.
- **Outcome:** not confirmed for contradictions. It still accepts 48% of negated claims and 53% of claims with a changed number. For unrelated sources it accepts 32%.
- **Checked for a test error:** scores for unchanged sentences match the published ones within 0.008, on the 94 that could be matched.
- **Changed after the first run:** Tier 2 alone was added, and a second analysis without sentences about the text itself. Nothing was tuned on this test.
- **First attempt failed:** out of GPU memory, no output. The script now loads one judge at a time.
