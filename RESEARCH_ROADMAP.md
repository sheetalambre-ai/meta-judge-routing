# Research roadmap

Plans, not results. Costs are estimates for one RTX 3050, at the measured 34 pairs per second for Tier 1 and 11 for Tier 2.

## Open problems, most important first

1. **Contradictions Tier 1 reads as entailment.** About half of the controlled contradictions are still accepted.
2. **Structured data.** Four in five supported answers about structured records are not accepted.
3. **One dataset.** Nothing here shows that the results carry over to other text.
4. **Weak judges.** Tier 2 is 5 points better than always giving the most common label.
5. **No independent confirmation.** The hold-out has not been run.

## Proposed experiments

Each needs its protocol committed before it is run.

### 1. Require Tier 2 to confirm every acceptance

- **Hypothesis:** if "supported" needs both judges, fewer than 30% of controlled contradictions are accepted.
- **Controls:** the current rule, and Tier 2 on everything, with the same thresholds.
- **Data:** a new stress set from other documents and with hand-checked edits, because the current one suggested the idea.
- **Metrics:** share accepted per edit type, balanced accuracy, escalation rate, latency.
- **Analysis:** paired differences with intervals over source documents, Holm correction over the edit types.
- **Success:** the upper end of the interval is below 30% for both kinds of contradiction, and at most 5 points of balanced accuracy are lost. **Failure:** anything else.
- **Cost:** about 5 GPU minutes, plus checking about 300 edits by hand.

### 2. A second dataset with contradiction labels

- **Hypothesis:** the corrected rule accepts fewer contradicted claims than the published one on expert-labelled text, without refitting.
- **Data:** SciFact, which labels claims as supported, contradicted or lacking evidence.
- **Metrics:** a 3 by 5 table of labels against judgments, recall per class, balanced accuracy.
- **Analysis:** intervals that resample claims, with thresholds frozen from RAGTruth.
- **Success:** the interval for the difference in accepted contradictions excludes zero. **Failure:** it does not, or balanced accuracy is at chance.
- **Cost:** about 5 GPU minutes and a small download.

### 3. Thresholds by task type

- **Hypothesis:** separate thresholds for structured data bring the false-negative rate there below 50% without raising the overall false-positive rate by more than 5 points.
- **Controls:** shared thresholds, and random groups of the same sizes to measure overfitting.
- **Analysis:** nested cross-validation on development data, then confirmation on unseen data.
- **Cost:** CPU minutes, using the saved scores.

### 4. A stronger second judge

- **Hypothesis:** a local instruction-tuned model beats MiniCheck by at least 5 points of balanced accuracy.
- **Controls:** the same windows and items, three paraphrased prompts to measure prompt sensitivity, and strict output parsing where an unreadable reply is an error.
- **Analysis:** paired differences by source document, agreement between prompts.
- **Failure:** the lower end of the interval is below zero, or the prompts disagree on more than 10% of items.
- **Cost:** unknown. Time 20 items first, and stop if the full run would take over 3 hours.

### 5. The locked hold-out

- **Question:** fixed in [`configs/holdout_protocol.json`](configs/holdout_protocol.json). It compares routers on accuracy.
- **Before unlocking:** decide whether to add balanced accuracy as a secondary outcome. That is only legitimate before any scoring.
- **Cost:** about 80 GPU minutes. Needs explicit approval.

## Engineering

- Time the live tool again with the corrected rule.
- Load each judge once per batch of answers, so that more than one answer can be checked per call.
