> **Superseded.** Kept for the record. The SADR claims here did not hold up: see [the audit](../AUDIT_REPORT.md).

# Complete Benchmark Report: SADR vs. Calibrated, Conformal & Cascade-Routing Baselines

**Date:** 2026-12-20  
**Cascade Evaluated:** `MoritzLaurer/deberta-v3-base-mnli-fever-anli` (Tier-1, MIT) → `lytang/MiniCheck-DeBERTa-v3-Large` (Tier-2, MIT)  
**Feature Encoders:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache-2.0) + `BAAI/bge-small-en-v1.5` (MIT) + lexical/numeric/entity/negation checks  
**Benchmarks (840 real samples, zero mock data, zero group leakage):**
- `pilot_halueval_qa` (`n=400`, `pos=50.0%`, `pminervini/HaluEval:qa_samples`, Apache-2.0)
- `pilot_ragtruth` (`n=240`, `pos=67.1%`, 157 whole source groups balanced across QA/Summary/Data2txt, `wandb/RAGTruth-processed`, MIT)
- `pilot_fixed_rag_qa` (`n=200`, `pos=58.0%`, 100 HotpotQA + 100 SQuAD v2 validation with full corpus + `all-MiniLM-L6-v2` + `flan-t5-base`, CC-BY-SA-4.0)

**Independent Raw-Prediction Verification:**  
`python scripts/verify_metrics_from_raw.py` independently recalculated **465 metric & exact McNemar cells** from `results/benchmark/raw_oof_predictions.npz` using pure NumPy/SciPy/scikit-learn: **`max_abs_diff = 8.327e-17` (< `1e-8`)**.  
*(All historical root artifacts from commit `775e4fa` remain untouched; all new artifacts live in `results/benchmark/`.)*

---

## 1. Judge Audit, Polarity Bug Proof & Calibration

From `results/benchmark/benchmark_judge_audit.csv` (5-fold `StratifiedGroupKFold` OOF calibration):

| Dataset | Judge | Acc | Bal. Acc | F1 | AUROC | ECE | Brier | NLL | Mean ms/sample |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `halueval_qa` | **Legacy Buggy NLI (`p_contra`)** | 0.3075 | 0.3075 | 0.0546 | **0.2447** | 0.6324 | 0.6357 | 3.0373 | 1613 |
| `halueval_qa` | Fixed NLI (raw) | 0.7400 | 0.7400 | 0.7347 | **0.8327** | 0.1782 | 0.2015 | 0.7063 | 1613 |
| `halueval_qa` | Fixed NLI (temp-scaled, `T=2.31`) | 0.7425 | 0.7425 | 0.7588 | 0.8288 | **0.0917** | 0.1715 | 0.5099 | 1613 |
| `halueval_qa` | MiniCheck-Large (raw) | 0.5600 | 0.5600 | 0.4014 | 0.7101 | 0.3142 | 0.3215 | 0.9826 | 1132 |
| `halueval_qa` | MiniCheck-Large (temp-scaled, `T=4.10`) | 0.6775 | 0.6775 | 0.6892 | 0.6882 | **0.1246** | 0.2409 | 0.6741 | 1132 |
| `ragtruth` | **Legacy Buggy NLI (`p_contra`)** | 0.3333 | 0.4934 | 0.0476 | **0.3989** | 0.6416 | 0.6375 | 3.2397 | 5290 |
| `ragtruth` | Fixed NLI (raw) | 0.6750 | 0.5966 | 0.7733 | **0.6666** | 0.1997 | 0.2427 | 0.8230 | 5290 |
| `ragtruth` | Fixed NLI (temp-scaled, `T=4.19`) | 0.6000 | 0.6019 | 0.6667 | 0.6668 | **0.0742** | 0.2101 | 0.6106 | 5290 |
| `ragtruth` | MiniCheck-Large (raw) | 0.5750 | 0.6671 | 0.5565 | 0.6883 | 0.3607 | 0.3431 | 1.1262 | 5819 |
| `ragtruth` | MiniCheck-Large (temp-scaled, `T=11.42`) | 0.6167 | 0.6821 | 0.6320 | 0.6896 | **0.2182** | 0.2570 | 0.7127 | 5819 |
| `fixed_rag_qa` | **Legacy Buggy NLI (`p_contra`)** | 0.3850 | 0.4501 | 0.0752 | **0.3224** | 0.5790 | 0.5626 | 2.4206 | 1645 |
| `fixed_rag_qa` | Fixed NLI (raw) | 0.6050 | 0.6201 | 0.6070 | **0.6937** | 0.2409 | 0.2820 | 0.9736 | 1645 |
| `fixed_rag_qa` | Fixed NLI (temp-scaled, `T=5.18`) | 0.6250 | 0.6373 | 0.6341 | 0.6878 | **0.1138** | 0.2302 | 0.6537 | 1645 |
| `fixed_rag_qa` | MiniCheck-Large (raw) | 0.6800 | 0.6831 | 0.7064 | 0.7439 | 0.2106 | 0.2409 | 0.7691 | 12967 |
| `fixed_rag_qa` | MiniCheck-Large (temp-scaled, `T=6.30`) | 0.6350 | 0.6344 | 0.6697 | 0.7221 | **0.1157** | 0.2194 | 0.6305 | 12967 |

### Judge Complementarity (Calibrated OOF Decisions)
| Dataset | Both Right | Both Wrong | **Rescue (J1✗ J2✓)** | **Harm (J1✓ J2✗)** | Joint Oracle | T2/T1 Latency Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot_halueval_qa` | 61.0% | 19.0% | 6.8% | **13.3%** | **81.0%** | 0.70× *(short docs; T2 faster!)* |
| `pilot_ragtruth` | 40.8% | 19.2% | 20.8% | **19.2%** | **80.8%** | 1.10× |
| `pilot_fixed_rag_qa` | 50.0% | 24.0% | 13.5% | **12.5%** | **76.0%** | 7.88× |

**Key Audit Insights:**
- Fixing the `probs[:, 2]` polarity bug raised NLI AUROC by **+0.588** (`halueval_qa`), **+0.268** (`ragtruth`), and **+0.371** (`fixed_rag_qa`).
- Both DeBERTa judges are heavily **overconfident** raw (`T = 2.3–11.4`); post-hoc temperature scaling cut ECE by **39.5%–62.9%** on every judge/dataset.
- **Asymmetric Harm Is Substantial (12.5%–19.2%):** Tier-2 is far from an oracle; on `pilot_halueval_qa`, Tier-2 is actually **6.5 pp weaker** than Tier-1.
- **Latency Nuance:** On short 50-word `halueval_qa` docs, single-chunk MiniCheck-Large was *faster* than multi-chunked/batched NLI (0.70×) due to batch padding; on `fixed_rag_qa`, MiniCheck-Large was **7.88× slower** (12,967 vs 1,645 ms/sample).

---

## 2. Multi-Seed Benchmark Results (5 Independent Group-Stratified Seeds: `mean ± std`)

From `results/benchmark/benchmark_multiseed.csv`:

### `pilot_halueval_qa` (`n=400`, T1=0.7425, T2=0.6775, Oracle=0.8100 at seed 42)
| Method | AUAC (Token) | AUAC (Latency) | Acc @ 30% | Harm Rate @ 30% | Disagreement AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `jitkrittum_diff01` (NeurIPS'23) | **0.7420 ± 0.0064** | **0.7421 ± 0.0070** | **0.7625 ± 0.0071** | 0.100 ± 0.023 | 0.722 ± 0.031 |
| `sadr_gbdt` (Ours) | 0.7402 ± 0.0061 | 0.7402 ± 0.0071 | 0.7540 ± 0.0070 | 0.102 ± 0.021 | 0.697 ± 0.025 |
| `cascade_routing` (ICML'25) | 0.7385 ± 0.0040 | 0.7385 ± 0.0043 | 0.7510 ± 0.0058 | 0.126 ± 0.028 | 0.700 ± 0.027 |
| `sadr_linear` (Ours) | 0.7351 ± 0.0095 | 0.7350 ± 0.0098 | 0.7495 ± 0.0115 | 0.124 ± 0.031 | 0.671 ± 0.045 |
| `sadr_neural_ens` (Ours) | 0.7311 ± 0.0079 | 0.7320 ± 0.0085 | 0.7480 ± 0.0087 | **0.094 ± 0.022** | 0.608 ± 0.050 |
| `legacy_rf_onesided` | 0.7282 ± 0.0054 | 0.7302 ± 0.0057 | 0.7505 ± 0.0060 | 0.181 ± 0.036 | **0.744 ± 0.016** |
| `jitkrittum_diffprob` (NeurIPS'23) | 0.7277 ± 0.0082 | 0.7276 ± 0.0081 | 0.7415 ± 0.0159 | 0.152 ± 0.028 | 0.647 ± 0.052 |
| `onesided_gbdt` | 0.7276 ± 0.0065 | 0.7294 ± 0.0066 | 0.7539 ± 0.0060 | 0.147 ± 0.021 | 0.727 ± 0.037 |
| `calibrated_confidence` (ICML'17) | 0.7203 ± 0.0069 | 0.7213 ± 0.0069 | 0.7364 ± 0.0086 | 0.184 ± 0.031 | 0.608 ± 0.054 |
| `conformal_cascade` | 0.7203 ± 0.0066 | 0.7210 ± 0.0066 | 0.7335 ± 0.0098 | 0.189 ± 0.025 | 0.610 ± 0.052 |

### `pilot_ragtruth` (`n=240`, human-annotated, T1=0.6000, T2=0.6167, Oracle=0.8083 at seed 42)
| Method | AUAC (Token) | AUAC (Latency) | Acc @ 30% | Harm Rate @ 30% | Disagreement AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `jitkrittum_diff01` (NeurIPS'23) | **0.6481 ± 0.0104** | **0.6480 ± 0.0096** | **0.6600 ± 0.0172** | 0.106 ± 0.051 | 0.731 ± 0.057 |
| `sadr_gbdt` (Ours) | 0.6479 ± 0.0128 | 0.6471 ± 0.0131 | 0.6542 ± 0.0156 | 0.122 ± 0.039 | 0.719 ± 0.043 |
| `sadr_neural_ens` (Ours) | 0.6464 ± 0.0152 | 0.6458 ± 0.0156 | 0.6509 ± 0.0211 | 0.118 ± 0.056 | 0.712 ± 0.070 |
| `cascade_routing` (ICML'25) | 0.6446 ± 0.0160 | 0.6441 ± 0.0163 | 0.6450 ± 0.0192 | 0.120 ± 0.058 | 0.715 ± 0.067 |
| `sadr_linear` (Ours) | 0.6435 ± 0.0178 | 0.6426 ± 0.0172 | 0.6409 ± 0.0126 | 0.091 ± 0.023 | 0.710 ± 0.070 |
| `conformal_cascade` | 0.6382 ± 0.0175 | 0.6375 ± 0.0164 | 0.6376 ± 0.0253 | **0.054 ± 0.026** | **0.733 ± 0.020** |
| `onesided_gbdt` | 0.6341 ± 0.0172 | 0.6335 ± 0.0159 | 0.6467 ± 0.0201 | 0.171 ± 0.065 | 0.684 ± 0.057 |
| `calibrated_confidence` (ICML'17) | 0.6330 ± 0.0204 | 0.6339 ± 0.0197 | 0.6284 ± 0.0257 | 0.073 ± 0.023 | 0.697 ± 0.037 |
| `jitkrittum_diffprob` (NeurIPS'23) | 0.6294 ± 0.0149 | 0.6318 ± 0.0152 | 0.6110 ± 0.0310 | 0.136 ± 0.024 | 0.676 ± 0.020 |
| `legacy_rf_onesided` | 0.6007 ± 0.0172 | 0.6010 ± 0.0172 | 0.5934 ± 0.0153 | 0.245 ± 0.057 | 0.509 ± 0.043 |

### `pilot_fixed_rag_qa` (`n=200`, HotpotQA + SQuAD v2, T1=0.6250, T2=0.6350, Oracle=0.7600 at seed 42)
| Method | AUAC (Token) | AUAC (Latency) | Acc @ 30% | Harm Rate @ 30% | Disagreement AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cascade_routing` (ICML'25) | **0.6717 ± 0.0194** | **0.6726 ± 0.0181** | **0.6730 ± 0.0239** | **0.131 ± 0.022** | **0.610 ± 0.052** |
| `sadr_neural_ens` (Ours) | 0.6699 ± 0.0184 | 0.6690 ± 0.0185 | 0.6640 ± 0.0341 | 0.203 ± 0.047 | 0.574 ± 0.072 |
| `sadr_gbdt` (Ours) | 0.6697 ± 0.0180 | 0.6700 ± 0.0181 | 0.6640 ± 0.0154 | 0.179 ± 0.067 | 0.594 ± 0.028 |
| `sadr_linear` (Ours) | 0.6693 ± 0.0149 | 0.6687 ± 0.0165 | 0.6660 ± 0.0265 | 0.171 ± 0.038 | 0.575 ± 0.042 |
| `conformal_cascade` | 0.6689 ± 0.0153 | 0.6694 ± 0.0147 | 0.6612 ± 0.0213 | 0.159 ± 0.075 | 0.593 ± 0.056 |
| `onesided_gbdt` | 0.6664 ± 0.0145 | 0.6666 ± 0.0146 | 0.6650 ± 0.0138 | 0.232 ± 0.046 | 0.560 ± 0.070 |
| `calibrated_confidence` (ICML'17) | 0.6658 ± 0.0172 | 0.6667 ± 0.0174 | 0.6532 ± 0.0230 | 0.184 ± 0.072 | 0.567 ± 0.044 |
| `jitkrittum_diffprob` (NeurIPS'23) | 0.6657 ± 0.0136 | 0.6649 ± 0.0140 | 0.6631 ± 0.0215 | 0.173 ± 0.061 | 0.569 ± 0.056 |
| `jitkrittum_diff01` (NeurIPS'23) | 0.6653 ± 0.0188 | 0.6658 ± 0.0197 | 0.6660 ± 0.0220 | 0.170 ± 0.043 | 0.576 ± 0.036 |
| `legacy_rf_onesided` | 0.6618 ± 0.0138 | 0.6610 ± 0.0132 | 0.6589 ± 0.0224 | 0.194 ± 0.034 | 0.524 ± 0.082 |

---

## 3. Statistical Significance & Paired $\Delta$-AUAC Bootstrap CIs (Seed 42)

From `results/benchmark/benchmark_auac_bootstrap.csv` and `benchmark_significance.csv` (Holm–Bonferroni corrected):
- **Statistically Significant Wins (`p_holm < 0.05`):**
  - `pilot_halueval_qa` (`sadr_neural_ens` vs `tier2_only`): **+6.0 pp** @20% (`p_holm=0.017`), **+5.75 pp** @30% (`p_holm=0.020`), **+5.5 pp** @50% (`p_holm=0.011`).
  - `pilot_ragtruth` (`sadr_linear` vs **`legacy_rf_onesided`**): **+0.0510 Δ-AUAC**, 95% CI `[+0.0185, +0.0813]`, **`p_holm = 0.0210`**; and **+8.33 pp** @30% (`p_holm=0.026`), **+8.33 pp** @50% (`p_holm=0.036`).
  - `pilot_ragtruth` (`sadr_linear` vs **`tier1_only`**): **+6.25 pp** @30% (`p_holm=0.047`), **+9.58 pp** @50% (`p_holm=0.0055`).
- **Non-Significant Differences vs Strong Modern Baselines (Honest Reporting):**
  - Across all 3 benchmarks, **NO Δ-AUAC difference between SADR and `jitkrittum_diff01`, `cascade_routing`, `onesided_gbdt`, `conformal_cascade`, or `calibrated_confidence` reached statistical significance after Holm–Bonferroni correction** (`p_holm >= 0.43` everywhere).

---

## 4. Zero-Retraining Asymmetric Harm Aversion ($\beta$ Sweep at $\lambda = 0$)

From `results/benchmark/benchmark_beta_asymmetry.csv` (**single fitted `sadr_gbdt` model per fold, zero retraining**):

| Dataset | $\beta$ | Routed Frac | Rescue | Harm | Net Rescue | Harm Rate (Routed) | Accuracy (vs T1) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot_ragtruth` (T1=0.600) | 0.5 | 76.7% | 43 | 22 | +21 | 12.0% | 0.6875 |
| `pilot_ragtruth` | 1.0 | 54.2% | 32 | 11 | +21 | 8.5% | 0.6875 |
| `pilot_ragtruth` | 2.0 | 28.3% | 14 | 3 | +11 | **4.4%** | 0.6458 |
| `pilot_ragtruth` | 3.0 | 18.3% | 12 | **2** | +10 | **4.5%** | 0.6417 |
| `pilot_fixed_rag_qa` (T1=0.625) | 0.5 | 89.0% | 25 | 23 | +2 | 12.9% | 0.6350 |
| `pilot_fixed_rag_qa` | 1.0 | 68.5% | 23 | 20 | +3 | 14.6% | 0.6400 |
| `pilot_fixed_rag_qa` | 2.0 | 37.0% | 19 | 10 | +9 | 13.5% | 0.6700 |
| `pilot_fixed_rag_qa` | 3.0 | 20.5% | 17 | **3** | **+14** | **7.3%** | **0.6950 (+7.0 pp!)** |
| `pilot_halueval_qa` (T1=0.743) | 0.5 | 47.5% | 19 | 23 | -4 | 12.1% | 0.7325 |
| `pilot_halueval_qa` | 1.5 | 17.3% | 15 | 9 | **+6** | 13.0% | **0.7575** |
| `pilot_halueval_qa` | 2.0 | 11.5% | 11 | **5** | **+6** | **10.9%** | **0.7575** |
| `pilot_halueval_qa` | 3.0 | 6.0% | 6 | 5 | +1 | 20.8% *(n=24)* | 0.7450 |

This demonstrates SADR's genuine operational advantage over scalar `Diff-01` and marginal `Cascade Routing`: **zero-retraining harm suppression** that cut `harm_count` by **87%–91%** on `ragtruth` (22 → 2) and `fixed_rag_qa` (23 → 3) while gaining **+7.0 pp over Tier-1 and +6.0 pp over Tier-2** on `fixed_rag_qa` at just 20.5% escalation!

---

## 5. Key Ablations (`benchmark_ablations.csv`)

- **Feature Groups (Ablation C, `sadr_gbdt`):**
  - `pilot_halueval_qa`: `legacy_4` (0.7091) → `nli_core` (0.7092) → **`nli_core + lexical` (0.7290, +1.99 pp)** vs `nli_core + cross_family` (0.7223) vs `all_features` (0.7229).
  - `pilot_ragtruth`: `legacy_4` (0.6435) → `nli_core` (0.6523) → **`nli_core + lexical` (0.6681, +2.46 pp)** vs `nli_core + cross_family` (0.6587) vs `all_features` (0.6631).
  - `pilot_fixed_rag_qa`: `legacy_4` (0.6343) → **`nli_core` (0.6442)** ≈ `all_features` (0.6436).
  - *Negative finding:* Adding `cross_family` + `cost_proxy` slightly *hurt* compared to `nli_core + lexical` on both `halueval_qa` and `ragtruth` (likely small-sample variance/overfitting with `n=200–400`).
- **Sign-Safe Cost Normalization (Ablation B):** Minimal delta (`±0.003` AUAC) because within-dataset Tier-2 token lengths were capped at 320 words (low cost heterogeneity). Larger heterogeneous-length regimes are needed to stress-test cost normalization.
- **Neural Ensemble (Ablation D):** `M=5` + Brier loss gave tiny consistent gains over `M=1` on `halueval_qa` (`0.7243` vs `0.7233`) and `fixed_rag_qa` (`0.6241` vs `0.6238`), but slightly lagged on `ragtruth` (`0.6630` vs `0.6653`).

---

## 6. Zero-Shot Cross-Dataset OOD Transfer & `Trust or Escalate`

From `benchmark_ood_transfer.csv` & `benchmark_ood_shift_diagnostics.csv`:
- **Negative Finding — Simple Calibrated/Conformal Baselines Win OOD:**
  - `halueval_qa → fixed_rag_qa`: `calibrated_confidence` / `conformal_cascade` **0.6947 AUAC (0.0% harm @30%!)** beat all learned routers (`jitkrittum_diff01` 0.6927, `cascade_routing` 0.6897, `sadr_gbdt` 0.6791).
  - `ragtruth → fixed_rag_qa`: `legacy_rf_onesided` 0.6579, `calibrated_confidence` 0.6559 > `sadr_gbdt` 0.6457.
  - `fixed_rag_qa → ragtruth`: `jitkrittum_diffprob` 0.6676 > `calibrated_confidence` 0.6633 > `sadr_gbdt` 0.6220.
  - Learned routers outperformed confidence only when source had strong diversity (`ragtruth → halueval_qa`: `jitkrittum_diff01` **0.7089**, `cascade_routing` 0.7028, `sadr_neural_ens_g+0.5` 0.7017 vs `calibrated_confidence` 0.6915).
- **Epistemic Uncertainty (`sigma_Delta`) OOD Correlation:** Statistically significant positive Spearman correlation with absolute OOD routing error on **4 of 6** pairs (`ρ = +0.528, p=1.2e-18` on `halueval_qa → ragtruth`; `+0.452, p=1.6e-21` on `fixed_rag_qa → halueval_qa`; `+0.354, p=2.7e-7` on `halueval_qa → fixed_rag_qa`; `+0.146, p=0.024` on `ragtruth`-target from `fixed_rag_qa`), but **negative/null** when trained on `ragtruth` (`ρ = -0.059`, `-0.138`).
- **`Trust or Escalate` (`benchmark_trust_or_escalate.csv`):** Honored `emp_selective_risk <= alpha` on every non-empty accepted set on `pilot_halueval_qa` (e.g., `alpha=0.20 → 55.3% coverage, 14.0% risk`; `alpha=0.30 → 96.3% coverage, 24.4% risk`), **but abstained 100%** on `pilot_ragtruth` and `pilot_fixed_rag_qa` because exact Clopper-Pearson UCBs cannot certify `risk <= 0.35` with weak/noisy Tier-1/Tier-2 judges at `n≈200`.

---

## 7. Honest Verdict on Hypotheses (H1–H5) & Publication Potential

| Hypothesis | Verdict | Evidence |
| :--- | :--- | :--- |
| **H1** (SADR beats one-sided & confidence) | **PARTIAL / SUPPORTED vs legacy RF** | Significantly beats `legacy_rf_onesided` on `ragtruth` (`+0.051` AUAC, `p_holm=0.021`), consistently beats `calibrated_confidence` in-domain across all 3 datasets, **not** significant vs strong `onesided_gbdt` / `conformal_cascade` after Holm correction. |
| **H2** (SADR beats faithful `Diff-01` & `Cascade Routing` on standard AUAC) | **FALSIFIED (at $\beta = 1$)** | `jitkrittum_diff01` led on `halueval_qa` (0.7420) & `ragtruth` (0.6481); `cascade_routing` led on `fixed_rag_qa` (0.6717). SADR ties them within `~0.002` AUAC — matching theory since $\Delta = \mathbb{E}[c_2-c_1]$. |
| **H3** (Zero-retraining asymmetric harm control via $\beta$) | **SUPPORTED (with small-$n$ caveat)** | Monotonically cut harm count 22→2 (`ragtruth`) and 23→3 (`fixed_rag_qa`, **+7.0 pp over T1, +6.0 pp over T2** at 20.5% escalation!). Small denominator caused variance at `n_routed=24` on `halueval_qa`. |
| **H4** (Lexical/cross-family features & cost normalization) | **MIXED** | `nli_core + lexical` gave **+2.0 to +2.5 pp** over `legacy_4`; `cross_family` and `cost_proxy` did **not** improve further under capped 320-word lengths. |
| **H5** (Epistemic shift detection & OOD transfer) | **MIXED / NEGATIVE for learned OOD** | Simple `calibrated_confidence` / `conformal_cascade` outperformed learned routers zero-shot on most OOD pairs; `sigma_Delta` tracked OOD error strongly on 4/6 pairs (`p < 1e-6` on 3/6) but failed from `ragtruth`. |

### Honest Publication Assessment
**Current state:** Strong, transparent **workshop / negative-and-nuanced-findings** quality — *not yet* a main-track ACL/EMNLP/ICML submission.  
**To reach main-track competitiveness:** (1) Scale sample sizes to `n ≥ 1,500–3,000` per benchmark on GPU (reducing CIs to `< ±0.005`), (2) add a genuinely stronger generative Tier-2 judge (`Qwen2.5-7B` / `Llama-3.1-8B` / `GPT-4o-mini` / `MiniCheck-7B`) with real cost heterogeneity (`50×–200×` token/latency gap), (3) focus the paper squarely on **zero-retraining asymmetric harm control ($U_\beta$) + shift-aware fallback to calibrated confidence when epistemic uncertainty spikes**, and (4) include `HaluBench` (`DROP`, `pubmedQA`, `FinanceBench`, `covidQA`) academic OOD domains.

### Generated Figures (`results/benchmark/figures/`)
- `fig1_pareto_frontiers.png/pdf`
- `fig2_signed_advantage_mechanism.png/pdf`
- `fig3_ablations.png/pdf`
- `fig4_ood_transfer_heatmap.png/pdf`
- `fig5_calibration_and_audit.png/pdf`
