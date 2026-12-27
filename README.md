# Meta-Judge Routing: Audited Codebase & SADR Framework

A research codebase for cost-efficient, uncertainty-aware routing between lightweight Small Language Model (SLM) judges and stronger Tier-2 verification judges.

---

## ⚠️ Audit Notice & Historical Results Preservation

A comprehensive audit (see [AUDIT_REPORT.md](AUDIT_REPORT.md)) identified critical bugs in the original baseline commit (`775e4fa`) that **invalidate its committed headline metrics** (`0.6775` accuracy at `0.1775` cost):
1. **Inverted NLI label index:** `MoritzLaurer/deberta-v3-base-mnli-fever-anli` maps `{0: entailment, 1: neutral, 2: contradiction}`, but the original `judges.py` read `probs[:, 2]` (*contradiction*) as entailment.
2. **Constant-zero LLM collapse:** `LLMJudge` swallowed all HTTP/parse errors into `pred = 0` and cached the zeros. Cross-checking `table_failure_analysis.csv` and `table_hard_cases.csv` proves `LLMJudge` predicted `0` on **400/400** test samples.
3. **Dataset, threshold, and statistical issues:** Sequential `.select(range(1000))` skew, train-only corpus starvation, train/eval SLM threshold mismatch, dropped partial batch, arbitrary `cost_penalty = 0.25`, inconsistent GT F1 thresholds, non-standard normalization, and overlapping multi-seed test pooling.

**Historical artifacts are intentionally preserved unmodified** in the repository root (`full_results.json`, `table_*.csv`, `*_significance_results.csv`, `fig_*.png/pdf`, etc.) for scientific traceability and **must not** be cited as valid results. All corrected scripts write strictly to `results/`.

---

## Architecture

### 1. Corrected Legacy Prototype (Root Modules)
- `judges.py` / `models.py`: Dynamic `config.label2id` NLI resolution, strict `RuntimeError` failure handling (no silent `0` fallback), canonical `predict_from_scores()`, SADR ternary default (`mode="sadr"`, `cost_penalty=0.0`), partial-batch flushing.
- `data.py`: Seeded full-split shuffling, `validation` split default, group-aware splitting (`group_split_data`), and full deduplicated retrieval corpus across all splits.
- `metrics.py`: Official SQuAD/HotpotQA `normalize()`, edge-case-safe `f1_score()`, `exact_match()`, canonical `GT_F1_THRESHOLD = 0.5` via `is_answer_correct()`.
- `cache_utils.py`: Atomic UTF-8 JSON cache reads/writes.
- `significance_test.py` / `real_significance.py`: Overflow-safe exact two-sided McNemar (`binomtest`), centered symmetric paired bootstrap, permutation test, Holm-Bonferroni correction, and non-overlapping `GroupKFold` OOF evaluation.
- `ablation.py`: Genuine feature-column dropping (`use_unc=False` drops uncertainty instead of zero-filling); writes to `results/`.
- `plot.py` / `plotting.py` / `extra-plots.py` / `quantitative_analysis.py` / `llm_validation.py`: Import-safe (`if __name__ == "__main__":`) and write strictly to `results/`.

### 2. Modular SADR Research Package (`src/meta_judge/`)
- `routers.py`: **Signed-Advantage Deferral Routing (SADR)** (`SADRLinearRouter`, `SADRGBDTRouter`, 5-member PyTorch `SADRNeuralEnsembleRouter` with Residual MLP, joint CE + signed-advantage MSE, epistemic uncertainty) with sign-safe cost normalization (`adv / c` for `adv >= 0`, `adv * c` for `adv < 0`) and `predict_route()`, alongside baselines (`RandomRouter`, `RawConfidenceRouter`, `EntropyRouter`, `CalibratedConfidenceRouter`, `ConformalCascadeRouter`, `OneSidedRFRouter`, `OneSidedGBDTRouter`).
- `judges.py`: `NLIJudge` (chunked, dynamic `label2id`), `MiniCheckJudge`, `GenerativeSLMJudge` (single-forward-pass Yes/No log-odds), and strict `OllamaJudge`.
- `features.py`: Grouped features (`nli_core`, `cross_family`, `lexical_structural`, `cost_proxy`) for clean ablations.
- `calibration.py`: `TemperatureScaler`, `OptimalThresholdCalibrator`, `SplitConformalDeferral`, `RiskControlledBudgetCalibrator` (Clopper-Pearson UCB).
- `data.py`: Unified loaders with strict `group_id` leakage prevention (`StratifiedGroupKFold`) and explicit `allow_noncommercial=False` guard for `PatronusAI/HaluBench` (CC-BY-NC-4.0).
- `pipeline.py`, `plotting.py`, `stats.py`, `metrics.py`, `config.py`: Zero-leakage OOF evaluation, OOD transfer matrix, ablation suites, Holm-Bonferroni tests, and 300-DPI figures.

---

## Licensing & Ethical Data Use

- Repository code: **MIT License** ([LICENSE](LICENSE)).
- Third-party model/dataset licenses and academic-only non-commercial flags: [LICENSES_THIRD_PARTY.md](LICENSES_THIRD_PARTY.md).
- Literature review (2017–2026), critical novelty evaluation, hypotheses H1–H5, and baseline faithfulness audit: [RESEARCH_FOUNDATION.md](RESEARCH_FOUNDATION.md).
- Complete real-data benchmark report (5-seed, ablations, OOD transfer, independent raw verification, negative results): [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).
- `PatronusAI/HaluBench` (`CC-BY-NC-4.0`) requires explicit `allow_noncommercial=True` opt-in.

---

## Setup & Verification

```bash
pip install -r requirements.txt
pytest -v
```

*(Running full LLM/MiniCheck extraction requires local Ollama or cached Hugging Face models; see `scripts/extract_features.py` and `scripts/run_experiments.py`.)*
