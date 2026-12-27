# What the audit found

This project has had three versions. The first is in [`legacy/`](../legacy). The second proposed a new router, SADR, and was withdrawn before publication because of the problems below. The third is the code in this repository.

An AI assistant (Claude) did much of this audit and also wrote much of the code it checks, so it is **not independent**.

## Version 1: two bugs made every number meaningless

| Bug | Evidence | Now |
|---|---|---|
| The NLI "contradiction" output was read as "supported" | `legacy/judges.py` hard-codes the column | Columns are looked up by name (`test_nli_columns_are_looked_up_by_name`) |
| LLM request errors were saved as a "0" verdict | The LLM judge said 0 on all 400 test items | No LLM judge. Non-finite scores stop the run |

## Version 2: working code, wrong conclusions

The version 2 code is in this repository's history (commit `b89d0f3`). Its cached model outputs were never published, so readers cannot check the numbers marked †.

1. **The harm-control result was true by construction.** SADR escalates when `P(rescue) - beta * P(harm) > 0`. Raising beta can only shrink that set, so harm must fall, even for random predictions (`test_harm_monotonicity_in_beta_holds_for_random_probabilities`). Policies are now compared at equal escalation counts, where beta = 3 does not help.
2. **The baseline was handicapped.** Thresholds were tuned for balanced accuracy but scored on accuracy. That made SADR look 6.6 points better than Tier 1. Against the untuned Tier 1 the gain was 0.3 points†.
3. **Whole answers were scored as one claim.** The judges expect single sentences. On the 450 development items, scoring sentences raises Tier 2's AUROC from 0.70 to 0.80 and Tier 1's from 0.60 to 0.72.
4. **The confidence baseline was centred on 0.5** instead of the threshold actually used. It now uses the real threshold.
5. **One dataset leaked.** In a self-made RAG question set, 152 of 200 items were linked by shared passages, although their group ids differed†. It was dropped.
6. **Intervals treated answers from the same source as independent.** They now resample whole sources.

## Is the router new?

No. *When Is It Worth Asking the Large Model?* ([2612.21516](https://arxiv.org/abs/2612.21516), 14 December 2026) also weighs rescued answers against overturned ones. Two more preprints cover close ground: small gains from judge cascades ([2609.29769](https://arxiv.org/abs/2609.29769)) and random escalation at the same rate as a control ([2610.07177](https://arxiv.org/abs/2610.07177)). Only the last one was read in full.

## Current result

See the [README](../README.md#main-result). At 30% escalation, no router beats Tier 2 alone. SADR does beat random escalation.

These items were used while the method was being built, so the result is **exploratory**. The best simple baseline was also picked on the same data, which slightly favours it.

### Leakage checks

- No source document appears in two parts of a fold, and test labels cannot change a threshold or a routing score. Both are tested.
- 29% of development items share a 20-word passage with another source. In the restaurant data this is boilerplate such as opening hours. Properly linked, 303 sources become 299. Rerunning with linked sources in one fold (`--linked`) gives the same conclusion: SADR is 0.7 points below Tier 2 [−3.4, +2.0] instead of 1.4.
- That shift comes mostly from different fold assignments, so differences of about a point between routers mean nothing here.
- One router feature divides by the mean input length over all items, including test items. It uses no labels and only rescales the column.
- In 5 of 150 question items the question itself was scored as a claim. Tier 1 and Tier 2 AUROC change by less than 0.001 without them.

## The locked hold-out

[`configs/holdout_protocol.json`](../configs/holdout_protocol.json) fixes a test on 2,860 unseen answers from 1,118 source clusters: the sample, one primary comparison and how to read each outcome. `scripts/run_holdout.py` refuses to score it until an approval file is committed. **It has not been run.**

It is not fully blinded. Before the protocol was written, an audit command printed the share of supported answers among the unseen items (63.2% in the test split, 55.2% in the training split). No individual label was shown and no judge has scored a hold-out item.
