# Pre-freeze audit of the hold-out protocol

Date: 2026-12-26. No judge has been run on a hold-out item. This audit was done by the same assistant that wrote the protocol, so it is **not independent**. A second person should read `configs/holdout_protocol.json` before it is frozen.

## Label exposure

Aggregate hold-out label information **was** seen before the protocol was written. At 15:17 IST an audit command printed the share of supported items: 0.632 for the 872 unseen test responses and 0.552 for all 14,942 train responses. Another command printed 0.647 for the full test split. The first draft of the protocol wrongly said that no label counts had been computed.

The first sampler and the first rehearsal also loaded label columns into memory without printing or using them. No per-item hold-out label was displayed or saved, and no hold-out logits, routing decisions or accuracies exist. The search covered this session's transcript and its subagents, the caches and the results folder. It cannot cover work done outside them.

## Checks

| Check | Result |
|---|---|
| Overlap with development | No shared item. No shared 20-word passage or shared business |
| Clusters | 1,118; largest has 16 items; effective number 834.5 because sizes differ; 6 span both splits (62 items) |
| Residual similarity | Boilerplate weather, spoiler and recipe text. 4 dev/hold-out QA pairs have text similarity above 0.3, none above 0.5. At 10-word matching, 26 hold-out groups would link to development |
| Folds (real clusters, synthetic labels) | 50 folds: every item tested once per seed, no cluster in two parts |
| Test-fold leakage | None found. Thresholds and temperatures use calibration data, routers use training data. One cost feature is scaled by the mean over all items, which does not change tree splits materially |
| Bootstrap | Two implementations and an analytic interval agree. False-positive rate 4.3 to 4.8% on synthetic null data (target 5%) |
| Seeds | Averaged per item before the bootstrap, so they do not inflate n. The interval leaves out refitting variability; on development data, with the encoder features, the 10 seeds ranged from -5.3 to +1.1 points (SD 2.1) |
| Precision | Expected half-width 1.1 to 1.3 points; 80% power at 1.6 to 1.9 points |
| Input length | 0 of 39,286 hold-out pairs exceed 512 tokens for either judge (longest 508) |
| Tests | 69 of 69 passed. A rehearsal on the 450 development items reproduced -2.4 points without the encoder features and -1.4 points with them |

## Cache verification (27 December)

No cached file was taken at face value. Everything below was rebuilt or recomputed and compared.

| Cached item | Check | Result |
|---|---|---|
| Model weights and tokenizers | SHA hashes against the Hugging Face Hub | Match |
| RAGTruth files | Original file hash against the Hub; local text columns against the originals | Match |
| RAGTruth development sample (450) and HaluEval sample (400) | Redrawn from the datasets | Identical |
| Corrected-input scores (7,610 pairs per judge) | Both judges rerun | Largest difference 0.00000 |
| Original v2 judge outputs and encoder features | All models rerun | Largest difference 0.00001, no verdict changes |
| 15 saved benchmark results | Rerun with the cleaned code | All identical |
| Hold-out sample | Rebuilt from the dataset without the development cache | Identical |

**Not verifiable:** the Fixed-RAG-QA questions and generated answers were copied from the cache, because rebuilding them needs the original generation run. That dataset is already excluded as evidence. The HaluEval source file was not checked against the Hub. Files in `results/benchmark` and `results/pilot` were not regenerated.

The hold-out runner now rebuilds its text from the dataset for every command and rejects any score file whose SHA-256 differs from the one logged at scoring.

## Encoder features (added 27 December)

The corrected RAGTruth run left out the two encoder features that the original routers used. On the 450 development items at 30% escalation (difference from Tier 2 alone):

| Router | Without | With |
|---|---|---|
| SADR | -0.024 [-0.051, +0.002] | -0.014 [-0.043, +0.013] |
| Cascade Routing | -0.018 [-0.045, +0.008] | -0.010 [-0.038, +0.017] |
| Diff-01 | -0.026 [-0.053, +0.001] | -0.021 [-0.049, +0.007] |

The conclusion holds, but the routers were handicapped. The features are now part of the hold-out run, so a negative result cannot be blamed on missing inputs. This was decided after seeing development results only, and it favours the routers.

- `python scripts/run_holdout.py extract encoders` computes them from the first 320 words of each document, as v2 did.
- They sit behind the same lock, run log, SHA-256 and rescoring rules as the judges. The analysis refuses to load labels until they pass.
- Model revisions are pinned in the protocol, and the local model files match the Hub hashes.
- They run on the CPU. 450 development items took 534 s on a busy machine, so 2,860 hold-out items could take about an hour. API cost is $0.
- The development rehearsal with them gave SADR minus Tier 2 = -0.014 [-0.043, +0.014], verdict "no gain as large as the smallest effect of interest".

## Status after the commits

All of this is committed on the branch `improve/honest-evaluation`. **The protocol is not frozen for scoring:** that needs a separate `configs/holdout_approval.json` naming the frozen commit, and none exists. No hold-out item has been scored.

`cache/` and `results/` are git-ignored. The development scores and the result files behind the README are in `data/`.
