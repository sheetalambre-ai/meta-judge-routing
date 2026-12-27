# Repository Audit & Remediation Report (`meta-judge-routing`)

**Audit Date:** 2026-12-20  
**Audited Baseline Commit:** `775e4fa`  
**Historical Artifacts Policy:** All original experiment outputs (`full_results.json`, `table_*.csv`, `*_significance_results.csv`, `clean_qualitative_cases.csv`, `paper_*.csv`, `qualitative_cases_table.csv`, `fig_*.png/pdf`, `cost_accuracy.png`, `efficiency.png`, `zoomed_tradeoff.png`, `util/img/*.png`) are **preserved unmodified** for full scientific traceability.

---

## Executive Summary

A full code, data, statistical, licensing, and forensic result audit of `meta-judge-routing` (`commit 775e4fa`) uncovered **two catastrophic validity failures** that invalidate the historical headline numbers (`0.6775` accuracy at `0.1775` cost), **three bugs/edge cases in the new `src/meta_judge/` SADR implementation**, and **ten critical methodological, statistical, and licensing issues**. Every critical code issue has been fixed and verified with regression tests, and all corrected script outputs now write to `results/` without overwriting historical artifacts.

---

## 1. Forensic Proof: Historical Results Invalidated (`commit 775e4fa`)

Cross-checking `full_results.json`, `table_failure_analysis.csv` (129 rows), and `table_hard_cases.csv` (66 rows) proves mathematically that **the historical `LLMJudge` predicted `0` on 400/400 test samples (100% constant-zero classifier)**:

| Artifact | Evidence |
| :--- | :--- |
| `table_failure_analysis.csv` (129 errors = 32.25% of 400) | 123 rows: `gt=1, slm=0, llm=0, used_llm=False`; 6 rows: `gt=1, slm=1, llm=0, used_llm=True`; **0 rows** with `gt=0, pred=1`; **0 rows** with `llm_pred=1`. |
| `table_hard_cases.csv` (all 66 disagreements) | 60 rows: `slm=1, llm=0, gt=0`; 6 rows: `slm=1, llm=0, gt=1`; **0 rows** with `slm=0, llm=1`. |
| `full_results.json` | `llm` accuracy (`0.6775`) == `best_final` accuracy (`0.6775`) == majority-class (`gt=0`, 271/400) baseline. |
| `clean_qualitative_cases.csv`, `paper_final_cases.csv` | **Zero** "Easy Accept" cases exist anywhere in the test set. |

Combined with the inverted NLI label index (below), the historical Random Forest router simply learned `slm_pred == 1 → route to constant-0 LLM`, flipping 66 positive predictions to 0 (60 false positives rescued, 6 true positives lost).

---

## 2. Audit Findings & Corrections Across All 8 Dimensions

### A. SADR Implementation (`src/meta_judge/`)
1. **Negative-advantage cost-normalization inversion (`src/meta_judge/routers.py`) — FIXED**
   - *Issue:* Previously returned `adv / cost` for all samples. When `adv < 0`, dividing by a larger cost yielded a *less negative* score (e.g., `-0.2 / 10 = -0.02 > -0.2 / 1 = -0.2`), ranking expensive harmful samples **higher** than cheaper harmful samples.
   - *Fix:* Added `_cost_normalize_signed_score(adv, cost_vec)` using mean-normalized positive cost: `adv / norm_cost` when `adv >= 0`, and `adv * norm_cost` when `adv < 0`. Added explicit `predict_route(X, cost_vec, lam)` returning `adv > lam * norm_cost` on `SADRLinearRouter`, `SADRGBDTRouter`, and `SADRNeuralEnsembleRouter`.
2. **Temperature-calibration consistency (`src/meta_judge/routers.py`) — FIXED**
   - *Issue:* `SADRNeuralEnsembleRouter` fit temperature `T` on mean logits `mean(m_logits)` but evaluated `mean(softmax(m_logits / T))` instead of `softmax(mean(m_logits) / T)`. Also `SADRLinearRouter` crashed on degenerate single-class folds and used deprecated `multi_class="multinomial"`.
   - *Fix:* Computed calibrated `mean_probs = softmax(mean_logits / T)` and `mean_adv` consistently with how `T` was fit (keeping `adv_std` from per-member scaled probabilities); added single-class handling and removed `multi_class="multinomial"`.
3. **Double-calibration bias in baseline comparison (`src/meta_judge/pipeline.py`) — FIXED**
   - *Issue:* `run_oof_benchmark` and `run_ood_transfer_matrix` passed already temperature-scaled Tier-1 probabilities to `RawConfidenceRouter`, `EntropyRouter`, `CalibratedConfidenceRouter`, and `ConformalCascadeRouter`, erasing the distinction between uncalibrated and calibrated baselines.
   - *Fix:* Pass raw uncalibrated `t1_raw` to those baselines while keeping temperature-scaled `p1_*` strictly for calibrated Tier-1 verdict accuracy (`c1_*`).
4. **Input validation & NumPy 2.x compatibility (`src/meta_judge/metrics.py`, `src/meta_judge/data.py`) — FIXED**
   - Added strict positivity validation on `cost_vec` in `select_top_budget`, `getattr(np, "trapezoid", np.trapz)` in `compute_auac`, and group-count validation (`n_unique_groups >= n_splits`) in `make_group_kfold_splits`.

### B. NLI Label Mapping (`judges.py`, `models.py`, `src/meta_judge/judges.py`)
- *Issue:* Historical `judges.py:127` hardcoded `entail = probs[:, 2]`. In `MoritzLaurer/deberta-v3-base-mnli-fever-anli`, verified `config.label2id` is `{'entailment': 0, 'neutral': 1, 'contradiction': 2}`. The SLM judge literally treated **contradiction** as entailment! Legacy `models.py` also assumed fixed `[0, 1, 2]` indices.
- *Fix:* Added dynamic `resolve_nli_label_indices(label2id)` to both `judges.py` and `src/meta_judge/judges.py`, reused in `models.py`.

### C. LLM Failure Handling & Cache Safety (`judges.py`, `models.py`, `llm_validation.py`, `cache_utils.py`)
- *Issue:* Historical `LLMJudge.judge_cached` swallowed all exceptions (`except Exception: pred = 0`) and mapped unparseable responses to `0`, silently poisoning persistent caches and causing the constant-zero collapse. `models.py` used Python's process-salted `str(hash(q + ans))` and lacked API key validation. `cache_utils.py` used unclosed file handles without atomic writes.
- *Fix:* Removed all silent error/parse fallbacks in `judges.py`, `models.py`, and `llm_validation.py`; all now raise explicit `RuntimeError` and never write failed calls to cache. Switched to deterministic versioned SHA-256 keys (including `model` and context), Ollama `temperature=0`, and atomic UTF-8 temp-file writes in `cache_utils.py`.

### D. Dataset Integrity (`data.py`, `src/meta_judge/data.py`)
- *Issue:* Legacy `data.py` used `.select(range(1000))` sequentially from `squad_v2` train (causing severe Beyoncé/Chopin article dominance visible across historical CSVs), built `corpus` solely from `train` passages (starving `val`/`test` of gold evidence), and performed random sample-level splitting without grouping by passage.
- *Fix:* Legacy `data.py` now shuffles across the full split with explicit `seed`, defaults to `split="validation"`, performs passage-grouped splitting (`group_split_data`) with zero group overlap across `train`/`val`/`test`, and builds a deduplicated retrieval corpus across all selected passages. `src/meta_judge/data.py` enforces strict `StratifiedGroupKFold` and excludes overlapping `halueval`/`RAGTruth` subsets from `PatronusAI/HaluBench`.

### E. Ground-Truth Definitions (`metrics.py`, `experiment.py`, `ablation.py`, `real_significance.py`, `llm_validation.py`, `quantitative_analysis.py`)
- *Issue:* Three conflicting ground-truth definitions existed (`f1 > 0.3`, `f1 > 0.5`, and substring/`f1 >= 0.60`), and `metrics.normalize()` skipped punctuation and article (`a/an/the`) removal.
- *Fix:* Implemented official SQuAD/HotpotQA normalization (`lowercase`, strip punctuation, strip `a/an/the`, collapse whitespace), edge-case-safe `f1_score` (`""` vs `""` = 1.0), and one canonical `GT_F1_THRESHOLD = 0.5` via `is_answer_correct()` shared across every script.

### F. Routing Logic & Ablations (`judges.py`, `experiment.py`, `ablation.py`, `plot.py`, `plotting.py`, `extra-plots.py`)
- *Issues:*
  - Train/eval SLM threshold mismatch (`>0.5, <0.4` in `Router.fit` vs `>0.4, <0.35` in eval scripts).
  - `Router.fit` never flushed the final partial batch (`len(data) % 16 != 0`).
  - Hardcoded `cost_penalty = 0.25` shifted `route()` threshold to `lam + 0.25`.
  - One-sided target `1[LLM right & SLM wrong]` ignored harm (`1[SLM right & LLM wrong]`).
  - `AblationRouter` zeroed out the uncertainty column instead of removing it.
  - `plot.py` crashed at import with `NameError: name 'results' is not defined`.
  - `plotting.py`, `extra-plots.py`, `real_significance.py`, and `quantitative_analysis.py` ran side effects at import time and overwrote root CSVs/PNGs/PDFs.
- *Fixes:* Canonical `predict_from_scores()` everywhere; partial batch flush in `Router.fit`; SADR ternary signed-advantage default (`mode="sadr"`, `cost_penalty=0.0`); `use_uncertainty=False` genuinely drops the column (`(3,)` vs `(4,)`); `plot.py` refactored into `generate_tables()` under `if __name__ == "__main__":`; all corrected outputs directed to `results/`.

### G. Licensing & Ethics (`LICENSE`, `LICENSES_THIRD_PARTY.md`, `src/meta_judge/data.py`)
- *Issue:* Repository lacked a `LICENSE` file, third-party license/attribution table, and explicit safeguard against accidentally using non-commercial (`CC-BY-NC-4.0`) data.
- *Fix:* Added MIT `LICENSE`, complete `LICENSES_THIRD_PARTY.md`, `DATASET_LICENSES` registry, and an opt-in `allow_noncommercial=False` guard on `load_halubench(...)` raising `PermissionError` unless explicitly enabled for academic-only evaluation. Note: `scripts/extract_features.py` passes `allow_noncommercial=True` explicitly with an academic-only comment.

### H. Statistical Validity (`significance_test.py`, `real_significance.py`, `experiment.py`, `src/meta_judge/stats.py`)
- *Issues:*
  - Historical `significance_test.py` used overflow-prone `math.comb(n, i) * 0.5**n` and an uncentered one-sided-style bootstrap p-value (`min(2 * mean(diffs <= 0), 1.0)`).
  - Historical `real_significance.py` pooled 3 overlapping random-split test sets as if i.i.d. (same questions evaluated multiple times).
  - Historical `experiment.py` reported cached dict-lookup time as inference latency.
- *Fixes:* Overflow-safe exact two-sided `scipy.stats.binomtest` McNemar test, centered two-sided paired bootstrap with deterministic RNG, two-sided sign-flip permutation test, Holm-Bonferroni correction, disjoint `GroupKFold` OOF evaluation in `real_significance.py`, and explicit `cached_eval_wall_time` labeling in `experiment.py`.

---

## 3. Verification & Remaining Limitations

- **Regression & Unit Tests:** See `tests/test_legacy_regression.py`, `tests/test_calibration_and_routers.py`, `tests/test_data_splits.py`, `tests/test_judges_and_features.py`, `tests/test_metrics.py`, `tests/test_stats.py`, and `tests/test_pipeline_smoke.py`. Run `pytest -v`.
- **Remaining Research Limitations (Documented Honestly):**
  - Historical root CSVs/JSON/figures remain invalid outputs from commit `775e4fa` and **must not** be cited as valid empirical evidence.
  - The real offline `NLI → MiniCheck-DeBERTa-v3-Large` benchmark (`n=840` across `pilot_halueval_qa`, `pilot_ragtruth`, and `pilot_fixed_rag_qa`) is now complete in `results/benchmark/` (see `BENCHMARK_REPORT.md` and `results/benchmark/INDEPENDENT_AUDIT_REPORT.md`). Larger-scale GPU runs (`n ≥ 1,500–3,000` per dataset), `HaluBench` academic OOD extraction, and full generative `Qwen2.5-1.5B-Instruct` extraction remain future work due to CPU-only hardware constraints (~4.6 GB available RAM).
  - Original prototype conflates context faithfulness (NLI) with QA answer correctness (`F1 >= 0.5`); the `src/meta_judge/` suite cleanly separates faithfulness benchmarks (`HaluEval`, `RAGTruth`, `HaluBench` OOD) from RAG QA correctness (`fixed_rag_qa`).
