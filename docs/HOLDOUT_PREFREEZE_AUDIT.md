# Pre-freeze audit of the hold-out protocol

Date: 2026-12-26. Nothing has been committed, and no judge has been run on a hold-out item. This audit was done by the same assistant that wrote the protocol, so it is **not independent**. A second person should read `configs/holdout_protocol.json` before it is frozen.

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

## Commit plan

Three local commits keep the two bodies of work apart. 90 files in total.

### Commit 1: pre-existing v2 work (68 files, plus the original `AUDIT_REPORT.md`)

Byte-identical to the backup taken before the audit. The original `AUDIT_REPORT.md` is committed here from the backup, so its history is kept.

- `.gitignore`
- `BENCHMARK_REPORT.md`
- `LICENSE`
- `LICENSES_THIRD_PARTY.md`
- `README.md`
- `RESEARCH_FOUNDATION.md`
- `ablation.py`
- `cache_utils.py`
- `data.py`
- `experiment.py`
- `extra-plots.py`
- `judges.py`
- `llm_validation.py`
- `metrics.py`
- `models.py`
- `paper/arxiv_submission.tar.gz`
- `paper/build_and_validate.py`
- `paper/figures/fig1_pareto_frontiers.pdf`
- `paper/figures/fig1_pareto_frontiers.png`
- `paper/figures/fig2_signed_advantage_mechanism.pdf`
- `paper/figures/fig2_signed_advantage_mechanism.png`
- `paper/figures/fig3_ablations.pdf`
- `paper/figures/fig3_ablations.png`
- `paper/figures/fig4_ood_transfer_heatmap.pdf`
- `paper/figures/fig4_ood_transfer_heatmap.png`
- `paper/figures/fig5_calibration_and_audit.pdf`
- `paper/figures/fig5_calibration_and_audit.png`
- `paper/figures/fig6_beta_asymmetry.pdf`
- `paper/figures/fig6_beta_asymmetry.png`
- `paper/main.bbl`
- `paper/main.pdf`
- `paper/main.tex`
- `paper/references.bib`
- `plot.py`
- `plotting.py`
- `pyproject.toml`
- `quantitative_analysis.py`
- `real_significance.py`
- `requirements.txt`
- `scripts/audit_sadr_claims.py`
- `scripts/extract_features.py`
- `scripts/probe_env_and_data.py`
- `scripts/regenerate_paper_figures.py`
- `scripts/run_complete_benchmark.py`
- `scripts/run_experiments.py`
- `scripts/run_pilot_experiments.py`
- `scripts/run_pilot_extract.py`
- `scripts/verify_metrics_from_raw.py`
- `significance_test.py`
- `src/meta_judge/__init__.py`
- `src/meta_judge/calibration.py`
- `src/meta_judge/config.py`
- `src/meta_judge/data.py`
- `src/meta_judge/features.py`
- `src/meta_judge/judges.py`
- `src/meta_judge/metrics.py`
- `src/meta_judge/pipeline.py`
- `src/meta_judge/plotting.py`
- `src/meta_judge/routers.py`
- `src/meta_judge/stats.py`
- `tests/test_calibration_and_routers.py`
- `tests/test_data_splits.py`
- `tests/test_faithful_baselines.py`
- `tests/test_judges_and_features.py`
- `tests/test_legacy_regression.py`
- `tests/test_metrics.py`
- `tests/test_pipeline_smoke.py`
- `tests/test_stats.py`

### Commit 2: audit work (13 files)

`AUDIT_REPORT.md` replaces the version in commit 1.

- `ARCHITECTURE_RECOMMENDATION.md`
- `AUDIT_REPORT.md`
- `DECEMBER_26_31_ROADMAP.md`
- `EXPERIMENT_PLAN.md`
- `NOVELTY_ASSESSMENT.md`
- `PAPER_READINESS_CHECKLIST.md`
- `configs/validity_protocol.json`
- `docs/archive/AUDIT_REPORT_2026-12-20_legacy.md`
- `scripts/extract_encoders.py`
- `scripts/extract_symmetric.py`
- `scripts/run_validity_benchmark.py`
- `src/meta_judge/validity.py`
- `tests/test_validity.py`

### Commit 3: hold-out study (9 files)

- `configs/holdout_manifest.json`
- `configs/holdout_protocol.json`
- `docs/HOLDOUT_PREFREEZE_AUDIT.md`
- `scripts/build_holdout.py`
- `scripts/ragtruth_source.py`
- `scripts/verify_caches.py`
- `scripts/run_holdout.py`
- `src/meta_judge/holdout.py`
- `tests/test_holdout.py`

### Left out

LaTeX build output. `paper/main.log` also contains a local user path. The files stay on disk.

- `paper/main.aux`
- `paper/main.blg`
- `paper/main.log`
- `paper/main.out`

`cache/` and `results/` are git-ignored, so the committed repository will not contain the scores or result files behind the reported numbers.

## Known side effect

`README.md` and `judges.py` point to `AUDIT_REPORT.md` for the original v1 findings. That path now holds the new audit, which links to the original in `docs/archive/`. Neither file was edited.
