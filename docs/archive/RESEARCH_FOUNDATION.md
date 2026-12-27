> **Superseded.** Kept for the record. The SADR claims here did not hold up: see [the audit](../AUDIT_REPORT.md).

# Research Foundation: Literature Review, Novelty Critique, Hypotheses & Baseline Faithfulness

**Last Verified:** 2026-12-20  
**Scope:** Cascade deferral, LLM-as-a-judge routing, asymmetric harm, conformal prediction, uncertainty calibration, and grounded faithfulness verification (2017–2026).

---

## 1. Verified Literature Matrix (2017–2026)

Every citation below has been verified for exact title, author list, venue/year, and arXiv identifier.

| Paper | Authors | Venue / Year | arXiv ID | Core Method / Formulation | Key Limitation Relevant to This Work |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *On Calibration of Modern Neural Networks* | Guo, Pleiss, Sun, & Weinberger | ICML 2017 | `1706.04599` | Post-hoc logit **temperature scaling** minimizing NLL on a held-out calibration split. | Calibrates single-model confidence; ignores Tier-2 error structure (`p_harm`). |
| *Consistent Estimators for Learning to Defer to an Expert* | Mozannar & Sontag | ICML 2020 | `2006.01862` | Bayes-consistent surrogate cross-entropy loss for joint classifier + deferral to one expert. | Assumes joint training of base model; not plug-and-play for frozen SLM/LLM judges. |
| *When Does Confidence-Based Cascade Deferral Suffice?* | Jitkrittum, Gupta, Menon, Narasimhan, Rawat, & Kumar | NeurIPS 2023 | `2307.02764` | Proves confidence deferral fails for specialist/skewed/noisy experts; proposes post-hoc MSE **`Diff-01`** ($z = \mathbb{I}[y=h_2]-\mathbb{I}[y=h_1]$), MAE **`Diff-Prob`** ($z = p^{(2)}_y - p^{(1)}_y$), and **`MaxProb`**. | Regresses a **scalar** difference, collapsing `(p_harm, p_tie, p_rescue)` so asymmetric harm aversion ($\beta \neq 1$) requires full retraining; ignores per-sample cost $c(x)$. |
| *Two-Stage Learning to Defer with Multiple Experts* | Mao, Mohri, Mohri, & Zhong | NeurIPS 2023 *(follow-up: `2403.19494`)* | — | Two-stage surrogate losses decoupling predictor and deferral learning across multiple experts. | Multi-expert classification focus; does not exploit ternary judge-outcome decomposition or cost-per-token normalization. |
| *FrugalGPT* | Chen, Zaharia, & Zou | TMLR / arXiv 2023 | `2305.05176` | Learned LLM cascade + proxy scorer (e.g., DistilBERT) stopping when estimated quality meets threshold. | Relies on single-model quality threshold rather than paired Tier-1/Tier-2 advantage or harm probability. |
| *HaluEval* | Li, Cheng, Zhao, Nie, & Wen | EMNLP 2023 | `2305.11747` | Large-scale hallucination benchmark across QA, summarization, and dialogue (Apache-2.0 on HF). | Synthetic LLM-generated hallucinations; must be paired with human-annotated real RAG corpora. |
| *Conformal Risk Control* | Angelopoulos, Bates, Fisch, Lei, & Schuster | ICLR 2024 | `2208.02814` | Finite-sample distribution-free control of monotone expected risk under exchangeability. | Exchangeability breaks under cross-domain/task distribution shift. |
| *RAGTruth* | Niu et al. | ACL 2024 | `2401.00396` | Human-annotated real LLM RAG hallucination corpus across QA, Summary, Data2txt (`MIT`). | Class/domain distribution shifts strongly across generators and tasks. |
| *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents* | Tang, Laban, & Durrett | EMNLP 2024 | `2404.10774` | Sub-1B grounded fact-checkers (e.g., DeBERTa-v3-Large, MIT) rivaling GPT-4 + `LLM-AggreFact`. | ~15× slower than DeBERTa-base on CPU; creates a strong, realistic Tier-2 judge for cascades. |
| *AutoMix* | Aggarwal, Madaan, Anand, Potharaju, Mishra, Zhou, Gupta, Rajagopal, Kappaganthu, Yang, Upadhyay, Mausam, & Faruqui | NeurIPS 2024 | `2310.12963` | Self-verification + POMDP router escalating small-LLM outputs to larger LLMs. | Requires repeated sampling for self-verification, inflating Tier-1 latency and cost. |
| *RouteLLM* | Ong, Almahairi, Wu, Chiang, Wu, Gonzalez, Kadous, & Stoica | ICLR 2025 | `2406.18665` | Preference-trained upfront router (Chatbot Arena + synthetic LLM-judge labels) between weak and strong LLM. | Upfront **routing** only (cannot inspect Tier-1 logits/uncertainty before escalating). |
| *JudgeBench* | Tan, Zhuang, Montgomery, Tang, Cuadron, Wang, Popa, & Stoica | ICLR 2025 | `2410.12784` | Benchmark testing LLM judges on objective factual/logical correctness rather than style preference. | Exposes judge weakness/disagreement even for frontier models (no uniform oracle). |
| *Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement* | Jung, Brahman, & Choi | ICLR 2025 | `2407.18370` | **Cascaded Selective Evaluation** with Simulated Annotators + **Fixed-Sequence Clopper-Pearson UCB** testing (`delta / |M|` union bound across stages). | Controls marginal human-agreement risk using Tier-1 confidence only; does not model explicit Tier-2 harm `P(J1✓, J2✗)`. |
| *A Unified Approach to Routing and Cascading for LLMs* | Dekoninck, Baader, & Vechev | ICML 2025 | `2410.10347` | **Cascade Routing**: derives optimal policies using **independent** quality estimators $\hat{q}_1(x), \hat{q}_2(x)$ and marginal gain per unit cost $(\hat{q}_2 - \hat{q}_1)/c(x)$. | Estimates marginal accuracies independently (loses joint error covariance); does not expose `p_harm` separately for test-time asymmetric risk tuning. |
| *CP-Router* | Su, Lin, Feng, Zheng, Wang, Xiao, Zhao, Liu, Cheng, & Wang | arXiv 2025 | `2505.19970` | Conformal prediction set size over answer-option logits routes between LLM and LRM. | Relies purely on Tier-1 conformal set ambiguity; blind to specialist Tier-2 harm. |
| *Conformal Cascade: Distribution-Free Accuracy Guarantees for Multi-Tier LLM Inference* | Yifan Dou, Shikan Lian, & Shibo Li | arXiv 2026 | `2607.25018` | Prediction-set-size deferral across multi-tier LLM cascades with per-tier union-bound guarantees. | Same Tier-1-only exchangeability limitation under domain shift or specialist Tier-2 errors. |
| *JEV-as-a-Judge: Accept When Confident, Escalate When Unsure* | Li, Miao, Krishnan, & Padman | arXiv 2026 | `2609.26550` | Decision-only judge label probabilities driving frozen confidence deferral to frontier judge. | Does not learn a joint ternary advantage or cross-family disagreement router. |
| *SHIFT-JEV: Certified Abstention and Gain-Gated Continual Adaptation for LLM-Based Decision Models under Distribution Shift* | Muhammad Atif Saeed, Azka Atiq, Adarsh Kumar, Akhtar Jamil, Uzair Iqbal, & Roland Aydin | arXiv 2026 | `2610.34329` | Risk score $r(x)$ + LTT/CRC abstention certification + drift/label-shift adaptation. | Targets abstention/adaptation under shift rather than ternary rescue-vs-harm routing decomposition. |

*(Note: `arXiv:2502.04365` was an erroneous search hit during initial lookup — the verified arXiv ID for Jung, Brahman, & Choi, ICLR 2025 "Trust or Escalate" is **`2407.18370`**, confirmed directly above.)*

---

## 2. Brutally Honest Critical Evaluation of SADR vs. Prior Art

### What Is **NOT** Novel in SADR (Do Not Overclaim!)
1. **The Bayes-optimal signed accuracy advantage $\Delta(x) = P(\text{rescue}\mid x) - P(\text{harm}\mid x) = \mathbb{E}[c_2 - c_1 \mid x]$ is NOT novel.**  
   It is mathematically identical in expectation to the Bayes-optimal deferral score analyzed by **Jitkrittum et al. (NeurIPS 2023, `arXiv:2307.02764`)** and estimated directly by **`Diff-01`**.
2. **Marginal gain divided by per-sample cost $(\hat{q}_2(x) - \hat{q}_1(x))/c(x)$ is NOT novel.**  
   That exact cost-efficiency criterion is formalized in **Dekoninck, Baader, & Vechev (ICML 2025, `arXiv:2410.10347`)** for *Cascade Routing*.
3. **Selective judge cascades with finite-sample Clopper-Pearson bounds are NOT novel.**  
   That is **Jung, Brahman, & Choi (ICLR 2025, `arXiv:2407.18370`)**.
4. **Conformal prediction-set deferral in cascades is NOT novel.**  
   That is **Angelopoulos et al. (ICLR 2024, `arXiv:2208.02814`)**, **CP-Router (`2505.19970`)**, and **Conformal Cascade (`2607.25018`)**.

### Where **Genuine, Experimentally Defensible Novelty** Lies
SADR's defensible contribution is **narrow, clean, and testable** — NOT "reinventing cascade deferral," but solving three specific operational failures left open by scalar regression (`Diff-01`) and marginal estimators (`Cascade Routing`):

1. **Joint Ternary Outcome Decomposition for Test-Time Asymmetric Harm Control (without Retraining):**  
   Whereas `Diff-01` predicts a scalar $\hat{z}(x) \in [-1, 1]$ and `Cascade Routing` estimates marginals $\hat{q}_1(x), \hat{q}_2(x)$ separately (losing the covariance $\text{Cov}(c_1, c_2 \mid x)$ that distinguishes high-volatility disagreements from low-disagreement ties), SADR predicts the **full calibrated ternary distribution** $\hat{p}(x) = (\hat{p}_{\text{harm}}, \hat{p}_{\text{tie}}, \hat{p}_{\text{rescue}}) \in \Delta^2$ via a joint CE + advantage-Brier objective.  
   This exposes a **zero-retraining test-time harm-aversion knob** $\beta \ge 0$:
   $$U_\beta(x) = \hat{p}_{\text{rescue}}(x) - \beta \cdot \hat{p}_{\text{harm}}(x), \qquad \text{route iff } U_\beta(x) > \lambda \tilde{c}(x).$$
   For $\beta = 1$, $U_1(x)$ recovers exact Bayes-optimal expected accuracy gain. For $\beta > 1$ (e.g., high-stakes verification where breaking an already-correct Tier-1 verdict is worse than leaving an error unchanged), SADR continuously trades coverage for lower **harm rate** without retraining. Scalar `Diff-01` and marginal `Cascade Routing` **cannot** compute $U_\beta(x)$ for $\beta \neq 1$.
2. **Sign-Safe Cost Normalization Preventing Negative-Advantage Inversion:**  
   Naive division $\hat{\Delta}(x) / c(x)$ reverses ranking order whenever $\hat{\Delta}(x) < 0$ (e.g., $-0.2/10 = -0.02 > -0.2/1 = -0.2$, prioritizing expensive harmful samples ahead of cheaper harmful samples). SADR uses mean-normalized positive cost $\tilde{c}(x) = c(x)/\bar{c}$ with:
   $$s_{\text{SADR}}(x) = \begin{cases} U_\beta(x) / \tilde{c}(x), & U_\beta(x) \ge 0, \\ U_\beta(x) \cdot \tilde{c}(x), & U_\beta(x) < 0, \end{cases}$$
   preserving exact Pareto priority under heterogeneous token/latency budgets.
3. **Lightweight Cross-Family Grounding Disagreement Features + Epistemic OOD Diagnostics:**  
   Using ultra-cheap frozen CPU encoders (`ms-marco-MiniLM-L-6-v2` + `bge-small-en-v1.5` + lexical/numeric/entity/negation checks, all orders of magnitude cheaper than Tier-2 `MiniCheck-DeBERTa-v3-Large` or generative SLMs) as cross-family disagreement signals, paired with a 5-member Residual MLP Deep Ensemble measuring epistemic advantage variance $\sigma_\Delta(x)$ under zero-shot cross-dataset shift.

### Honest Publication Potential Assessment
- **Without real completed multi-benchmark empirical runs:** **Not publishable yet** (currently a rigorously audited, verified research codebase and theoretical framing).
- **If empirical experiments confirm H1–H4** across `HaluEval`, `RAGTruth`, `HaluBench` (academic OOD), and `fixed_rag_qa` with both `NLI → MiniCheck` and `NLI → Qwen2.5-1.5B` cascades: strong fit for a **focused EMNLP/ACL Findings, NeurIPS/ICML workshop (Safe/Efficient Evaluation, Selective Prediction), or TMLR** paper emphasizing (a) the asymmetric harm/rescue trade-off in real judge cascades, (b) faithful comparisons against `Diff-01`, `Cascade Routing`, `Trust or Escalate`, and `Conformal Cascade`, and (c) transparent cross-dataset failure analysis.

---

## 3. Formalized Falsifiable Hypotheses (H1–H5)

All hypotheses are evaluated out-of-fold under **zero-leakage `StratifiedGroupKFold`** ($K=5$) with exact two-sided McNemar, centered paired bootstrap ($10{,}000$ resamples), paired sign-flip permutation ($10{,}000$ perms), and **Holm-Bonferroni** family-wise error correction ($\alpha_{\text{FWER}} = 0.05$).

- **H1 (Asymmetric Harm & Disagreement Discrimination vs. One-Sided & Tier-1-Only Routing):**  
  *Claim:* On cascades with non-trivial Tier-2 harm ($P(J_1=1, J_2=0) \ge 0.05$), SADR ($\beta = 1$) achieves higher token-weighted AUAC and higher disagreement AUROC (separating rescue from harm) than (a) `CalibratedConfidenceRouter`, (b) `ConformalCascadeRouter`, and (c) `OneSidedGBDTRouter`.  
  *Null $H_{0,1}$:* $\text{AUAC}(\text{SADR}) - \text{AUAC}(\text{baseline}) \le 0$.  
  *Falsified if:* 95% paired bootstrap CI crosses 0 or Holm-adjusted $p \ge 0.05$ across the primary benchmarks.

- **H2 (Ternary Decomposition vs. Faithful Scalar `Diff-01` & Marginal `Cascade Routing`):**  
  *Claim:* SADR matches or exceeds `JitkrittumDiff01Router` (MSE on $c_2 - c_1$) and `CascadeRoutingRouter` (independent calibrated $\hat{q}_2 - \hat{q}_1$) on accuracy-cost AUAC at $\beta = 1$, **and** strictly dominates both in **harm-constrained deployment** (maximizing net rescue subject to routed harm rate $\le \tau$).  
  *Null $H_{0,2}$:* No improvement in harm-constrained AUAC or disagreement AUROC over `Diff-01` / `Cascade Routing`.  
  *Falsified if:* Scalar `Diff-01` or marginal `Cascade Routing` matches or beats SADR on both standard AUAC *and* harm-constrained utility across datasets.

- **H3 (Zero-Retraining Asymmetric Harm Aversion via $\beta$):**  
  *Claim:* Increasing `harm_weight` $\beta \in \{0.5, 1.0, 1.5, 2.0, 3.0\}$ on a *single fitted* SADR model monotonically reduces the routed harm rate (`harm_count / n_used`) and total routed fraction at $\lambda = 0$, while shifting operating points cleanly along the Rescue-vs-Harm Pareto frontier.  
  *Null $H_{0,3}$:* Non-monotone or negligible change in harm rate across $\beta$.

- **H4 (Cross-Family Disagreement & Sign-Safe Cost Normalization):**  
  *Claim:* Adding `cross_family` + `lexical_structural` features improves AUAC over `legacy_4` and `nli_core` alone; sign-safe cost normalization improves token-weighted AUAC over uniform scoring when Tier-2 prompt lengths vary substantially.  
  *Null $H_{0,4}$:* $\Delta\text{AUAC} \le 0$ for both ablations.

- **H5 (Epistemic Calibration & OOD Shift Behavior):**  
  *Claim:* Under zero-shot cross-dataset transfer (e.g., `HaluEval → RAGTruth`, `RAGTruth → HaluBench`), learned routers degrade relative to ID, and `SADRNeuralEnsembleRouter` epistemic uncertainty $\sigma_\Delta(x)$ correlates positively with out-of-distribution routing prediction error.  
  *Honest contingency:* If simple `CalibratedConfidenceRouter` or `ConformalCascadeRouter` beats learned routers zero-shot OOD, we **explicitly report** that shift-robustness boundary rather than hiding it.

---

## 4. Baseline Faithfulness Audit Table

| Class (`src/meta_judge/`) | Source Paper & arXiv ID | Faithfulness Status & Exact Equation / Algorithm | Known Deviations / Adaptations |
| :--- | :--- | :--- | :--- |
| `RawConfidenceRouter` | Standard MSP baseline | Faithful: $s(x) = 1 - \max(p_1, 1-p_1)$ on **raw uncalibrated** $p_1$. | Fixed double-calibration bug in `pipeline.py` so input is strictly raw `t1_raw`. |
| `EntropyRouter` | Shannon entropy baseline | Faithful: $s(x) = H(p_1)$ on raw uncalibrated $p_1$. | — |
| `CalibratedConfidenceRouter` | Guo et al., ICML 2017 (`1706.04599`) | Faithful: L-BFGS logit temperature scaling $T$ on `cal` split, then $1 - \max(p_{\text{cal}}, 1 - p_{\text{cal}})$. | Accepts exact raw logits via `j1_logits_cal`/`j1_logits`. |
| `SplitConformalDeferral` / `ConformalCascadeRouter` | Angelopoulos et al., ICLR 2024 (`2208.02814`); Su et al. (`2505.19970`); Dou et al. (`2607.25018`) | Faithful: nonconformity $s(x, y) = 1 - p_y(x)$, exact finite-sample quantile $\hat{q}_{1-\alpha}$, defer iff $\lvert C_\alpha(x)\rvert \neq 1$. | Adds smooth tie-break ($+10^{-3} p_{(2)}$) in continuous budget sweeps. |
| `TrustOrEscalateCalibrator` | Jung, Brahman, & Choi, ICLR 2025 (`2407.18370`) | Faithful **Algorithms 1 & 2**: Fixed-Sequence Testing downward over thresholds with exact Clopper-Pearson UCBs and $\delta / \lvert \mathcal{M}\rvert$ union bound. | Uses calibrated Tier-1 confidence probabilities instead of LLM-prompted Simulated Annotators (no extra LLM calls). |
| `JitkrittumDiff01Router` | Jitkrittum et al., NeurIPS 2023 (`2307.02764`) | Faithful: MSE regression onto $z = \mathbb{I}[y=h^{(2)}] - \mathbb{I}[y=h^{(1)}] \in \{-1,0,+1\}$. | Supports `backbone="lgbm"\|"ridge"` and optional `cost_aware` flag for apples-to-apples comparisons. |
| `JitkrittumDiffProbRouter` | Jitkrittum et al., NeurIPS 2023 (`2307.02764`) | Faithful: L1/MAE regression onto continuous $z = p^{(2)}_y - p^{(1)}_y \in [-1, 1]$. | Uses `LGBMRegressor(objective="regression_l1")`. |
| `CascadeRoutingRouter` | Dekoninck, Baader, & Vechev, ICML 2025 (`2410.10347`) | Faithful: two independent temperature-calibrated correctness estimators $\hat{q}_1(x), \hat{q}_2(x)$ scored by $(\hat{q}_2 - \hat{q}_1)/\tilde{c}(x)$. | Restricted to 2-stage judge cascade (`J1 -> J2`); uses sign-safe cost adjustment for negative gains. |
| `OneSidedRFRouter` / `OneSidedGBDTRouter` | Legacy prototype / naive one-sided deferral | Faithful: binary classification onto $y = \mathbb{I}[J_1 \text{ wrong} \land J_2 \text{ right}]$. | Exposed specifically to isolate the cost of ignoring `p_harm`. |
| `SADRLinearRouter` / `SADRGBDTRouter` / `SADRNeuralEnsembleRouter` | **Proposed (This Work)** | Ternary $(p_{\text{harm}}, p_{\text{tie}}, p_{\text{rescue}})$ + cal temperature scaling + $U_\beta = p_{\text{rescue}} - \beta p_{\text{harm}}$ + sign-safe cost normalization. | Neural ensemble adds joint CE + advantage-Brier loss and epistemic std $\sigma_\Delta(x)$. |
