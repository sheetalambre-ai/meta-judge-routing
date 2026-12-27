# Architecture recommendation

Date: 2026-12-26. Principle: keep the existing project and change only what affects validity.

## Current architecture

```
root scripts (legacy v1)            src/meta_judge (v2)
data -> rag -> judges -> router     loaders -> extraction scripts -> cache/extracted/*.json
        |                                                             |
        full_results.json (invalid)           pipeline.run_oof_benchmark -> results/benchmark -> paper
```

- **Tier 1:** DeBERTa-v3-base NLI. **Tier 2:** MiniCheck-DeBERTa-v3-Large.
- **Router:** predicts from 36 Tier-1, lexical and encoder features whether Tier 2 will rescue or harm the verdict. Items are ranked by the score, and the top share within a budget is escalated.
- **Important:** v2 is an *offline simulation*. Both judges were run on every item, and routing only selects which cached verdict counts. That is right for research, but no latency or cost saving has been observed in operation.

## Main problems

1. Each judge has its own input path, so the two judges saw different text.
2. Judge scoring, claim handling, aggregation and thresholds are mixed together. A change in one silently changes "Tier-2 harm".
3. Static baselines are derived from the router's calibration path instead of being independent.
4. `group_id` is trusted without checking the text.
5. `ExperimentConfig` is not used by the scripts, so there is no single record of a run's settings.
6. Three copies of the judge code exist: `judges.py`, `models.py` and `src/meta_judge/judges.py`.

## Proposed architecture

```
samples ──> claim units ──> shared chunks ──> judge scoring ──> raw pair logits (cached)
           (whole/sentence)  (same text)       (one per judge)          |
                                                                        v
             leakage check ──> grouped CV ──> aggregate + calibrate each judge
                                                     |
                       ┌─────────────────────────────┼───────────────────────┐
                static baselines               routers (ranking)        both-judge baselines
             (majority, raw, tuned)      (random, confidence, Diff-01,   (stacked logistic)
                                          Cascade Routing, SADR)
                       └─────────────────────────────┼───────────────────────┘
                              same escalation count per fold (matched coverage)
                                                     v
                        accuracy, harm, rescue + source-group bootstrap intervals
```

### Routing mechanism

Keep it simple. The default should be **threshold-centred Tier-1 confidence**, with Diff-01 and Cascade Routing as learned options. SADR stays available for comparison. A learned router should become the default only if it beats confidence routing on held-out data with an interval that excludes zero.

### Evaluation pipeline

`configs/validity_protocol.json` holds every analysis choice, and `scripts/run_validity_benchmark.py` reads it. Raw pair-level logits are stored, so claim splitting, aggregation and thresholds can be changed without running the models again.

### Failure handling

| Failure | Behaviour |
|---|---|
| Non-finite logits | Stop the run (implemented) |
| Input over the token limit | Count it and record it in the output (implemented) |
| Cache does not match the samples | Stop the run (implemented) |
| Interrupted extraction | Atomic file replacement; the unfinished dataset is re-run (implemented) |
| Groups that share passages | Reported with every result (implemented); refuse confirmatory use (proposed) |
| Tier-2 failure in live use | Keep the Tier-1 verdict and flag it; never return a default 0 (proposed) |
| Unparseable LLM verdict | Raise and log; report the abstention rate (partly present in `OllamaJudge`) |

## Implemented on 2026-12-26

All changes are additive. **No existing source file was modified**, so v2 results remain reproducible.

| File | Purpose |
|---|---|
| `src/meta_judge/validity.py` | Shared chunking, claim splitting, aggregation, passage components, matched coverage, group bootstrap |
| `scripts/extract_symmetric.py` | Scores both judges on identical, complete inputs; `--estimate` prints the workload first |
| `scripts/run_validity_benchmark.py` | Runs the frozen protocol |
| `configs/validity_protocol.json` | Frozen analysis choices |
| `tests/test_validity.py` | 11 regression tests |

Backup of the original project: `../meta-judge-routing_backup_2026-12-26` (caches excluded; the existing caches were not modified).

## Recommended next, in order

1. Add a stronger Tier 2. Without it, the cascade has little to gain. See `EXPERIMENT_PLAN.md`, E4.
2. Move the balanced-accuracy threshold in `pipeline.py` (lines 186, 367 and 369) to an explicit setting, and report raw baselines in `run_significance_suite`.
3. Pin model revisions and save them with every output.
4. Move the root v1 scripts to `legacy/` once nothing depends on them. `tests/test_legacy_regression.py` imports some of them, so update it in the same change.
5. Remove or wire up `ExperimentConfig`.

## Not recommended now

Neural router ensembles, epistemic-uncertainty terms, additional conformal variants, online learning, or a service or user interface. None addresses the reasons the present claims fail.
