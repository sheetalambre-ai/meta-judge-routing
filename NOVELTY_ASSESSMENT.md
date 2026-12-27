# Novelty assessment

Date: 2026-12-26. Scope: the SADR paper in `paper/main.tex` and possible alternatives.

## Verdict

**SADR is not a defensible method contribution.** Its scoring idea was already derivable from standard cost-sensitive decision theory, and a paper posted on 14 December 2026 states the asymmetric rescue/overturn weight directly. In this project's own data it also gives no measurable benefit at a matched number of escalations.

**The strongest defensible direction is an evaluation study:** when do learned judge cascades beat trivial baselines, and which evaluation choices create false wins? The broad finding ("cascades barely beat the best single judge") is already published, so the study must contribute the *controlled evaluation protocol and its measured effect*, not the headline.

## How sources were read

- **Full** = abstract page and the full text were read.
- **Part** = abstract page plus part of the full text; other details came from a machine summary.
- **Abstract** = abstract page only.
- **Search** = search-result text only. Read before citing.

Anything not marked Full must be read by the author before it is cited. The reading was done on 2026-12-26. Most 2026 items are unreviewed preprints.

## Closest work

### Judge cascades and routing among judges

| Paper | Read | Contribution, method, data | Overlap with this project | What remains different |
|---|---|---|---|---|
| Rao, Callison-Burch, *Decision Models vs. LLMs as Rubric Judges: Cheaper, Faster, and Wrong in the Same Places*, 2026, [2609.29769](https://arxiv.org/abs/2609.29769) | Part | Cheap decision models vs LLM judges on 5,003 pairs from seven benchmarks. Confidence cascades with cross-fitted thresholds gained at most about 1.5 points over the best single judge. LLM judges repeated 96% of one model's most confident errors, against 50.3% expected under independence. | **Very high.** Compares cascades with the best single judge and explains the small gain by shared errors. | Confidence cascades only, no learned deferral. Not grounded RAG checking. No count of overturned correct verdicts in the parts read. |
| Li, Miao, Krishnan, Padman, *JEV-as-a-Judge: Accept When Confident, Escalate When Unsure*, 2026, [2609.26550](https://arxiv.org/abs/2609.26550) | Part | Confidence cascade to GPT-6 with a frozen 1,610-pair held-out set: 93.4% vs 92.5% for GPT-6 alone (+0.9, CI [0.24, 1.66]) at 41% of its fee. | **High.** Same setting, with a properly frozen test. Already cited in the paper. | Reports complementarity, not harm at matched coverage. |
| Nandakishore, *CLM-as-a-Judge*, 2026, [2610.07177](https://arxiv.org/abs/2610.07177) | Full | Preregistered. Compares a confidence gate with **random escalation at the same rate** and finds the gate "adds little beyond its volume". | **Very high.** This is the matched-coverage control this project lacked. | One gate type; no learned routers, no harm weighting. |
| Zhang, Zhang, Xiang, Cai, *Reasoning Is Not Free* (RACER), ICML 2026, [2605.10805](https://arxiv.org/abs/2605.10805) | Part | Learned routing between reasoning and non-reasoning judge modes under a budget. RewardBench, RewardBench-2, JudgeBench. Gains of 0.64 to 1.10 points over the strongest baseline. | **High.** Cost-aware learned judge routing, already at a top venue. | Preference judging; does not model overturned verdicts. |
| Liu, Chang, Gao, Hu, Zheng Zhang, *From Confidence to Reliability* (JASCO), 2026, [2612.06384](https://arxiv.org/abs/2612.06384) | Part | Online calibration, two-threshold cascade and abstention under an error budget. | High on calibrated judge cascades. | Pooled error only. |
| Jung, Brahman, Choi, *Trust or Escalate*, ICLR 2025, [2407.18370](https://arxiv.org/abs/2407.18370) | Search | Selective evaluation cascade with a guarantee on human agreement. | High; implemented here as a baseline. | Guarantee-driven. |
| Verga et al., *Replacing Judges with Juries*, 2024, [2404.18796](https://arxiv.org/abs/2404.18796) | Search | Panel of smaller judges. | Medium (multi-judge). | Runs all judges. |
| Kohli, *Nine Judges, Two Effective Votes*, 2026, [2605.29800](https://arxiv.org/abs/2605.29800) | Part | Nine-judge panel carries about 2.18 effective votes on MNLI. Panel 72.0% vs best judge 71.8%. | High for the correlated-error explanation. | Panels, not routing. |

### Deferral and cascade theory

| Paper | Read | Contribution | Consequence for SADR |
|---|---|---|---|
| Subramanian et al., *When Is It Worth Asking the Large Model?* (Glance), 14 Dec 2026, [2612.21516](https://arxiv.org/abs/2612.21516) | Part | Splits escalation gain into the probability of rescuing a wrong answer and of overturning a correct one, with separate heads. Sec. 3.3 has an asymmetric weight that penalises overturned answers more than it rewards rescues. Also adds a probing action. | **Pre-empts the central idea** (`U_beta = p_rescue - beta * p_harm`). |
| Bouchard, *Is Escalation Worth It?*, 2026, [2605.06350](https://arxiv.org/abs/2605.06350) | Part | Optimality conditions for thresholds; a decomposition of gain over random escalation that isolates items where correctness changes. | Provides the analysis the paper presents as motivation. |
| Jitkrittum et al., *When Does Confidence-Based Cascade Deferral Suffice?*, NeurIPS 2023, [2307.02764](https://arxiv.org/abs/2307.02764) | Part | Post-hoc deferral (Diff-01, Diff-Prob, MaxProb). Sec. 4.1 covers the case where the second model is worse. | SADR at beta = 1 targets the same quantity, as the paper admits. |
| Dekoninck, Baader, Vechev, *A Unified Approach to Routing and Cascading for LLMs*, ICML 2025, [2410.10347](https://arxiv.org/abs/2410.10347) | Search | Optimal routing and cascading from quality estimates. | Its two estimates give a beta-weighted plug-in that performs like SADR here. |
| Elkan, *The Foundations of Cost-Sensitive Learning*, IJCAI 2001, [link](https://ijcai.org/proceedings/2001/133) | Part | Learn probabilities once, then compute optimal decisions for the costs at hand. | "Zero-retraining" cost adjustment is textbook. |
| Dou, Lian, Li, *Conformal Cascade*, 2026, [2607.25018](https://arxiv.org/abs/2607.25018) | Abstract | Conformal set size as the deferral rule. | Existing baseline. |
| Su et al., *CP-Router*, 2025, [2505.19970](https://arxiv.org/abs/2505.19970) | Abstract | Conformal router between an LLM and a reasoning model. | Existing related work. |
| Kolawole et al., *Agreement-Based Cascading*, TMLR 2025, [2407.02348](https://arxiv.org/abs/2407.02348) | Abstract | Defers on ensemble disagreement. | Missing from the paper. |

### Evidence that learned routers often fail to beat simple ones

| Paper | Read | Finding |
|---|---|---|
| Lu et al., *The Routing Plateau*, 2026, [2606.07587](https://arxiv.org/abs/2606.07587) | Abstract | 21 routing methods plateau well below an oracle. |
| Li et al., *LLMRouterBench*, 2026, [2601.07206](https://arxiv.org/abs/2601.07206) | Abstract | Several routers do not reliably beat a simple baseline (over 400K instances). |
| Li, *When Simple kNN Beats Complex Learned Routers*, 2025, [2505.12601](https://arxiv.org/abs/2505.12601) | Abstract | Tuned kNN matches or beats learned routers. |

### Grounded checking of RAG output

| Paper | Read | Relevance |
|---|---|---|
| Liu, Chen, Jingtao Zhang, Lyu, *RAGScope*, 2026 (listed as accepted at IEEE ICTAI 2026), [2609.39075](https://arxiv.org/abs/2609.39075) | Part | Grouped CV and group bootstrap on 2,700 RAGTruth items with cheap gates. **Escalation is mentioned but not evaluated.** This is the clearest open gap. |
| Tang, Laban, Durrett, *MiniCheck*, EMNLP 2024, [2404.10774](https://arxiv.org/abs/2404.10774) | Search | The Tier-2 model. Sentence-level claims are expected; the v2 pipeline gave it whole responses. |
| Niu et al., *RAGTruth*, ACL 2024, [2401.00396](https://arxiv.org/abs/2401.00396) | Search | Human-annotated dataset used here. |
| *LettuceDetect*, 2025, [2502.17125](https://arxiv.org/abs/2502.17125); *Luna*, COLING Industry 2025, [link](https://aclanthology.org/2025.coling-industry.34/) | Search | Stronger encoder detectors for RAGTruth. Neither is a baseline here, and both should be. |

Surveys to cite: Gu et al. [2411.15594](https://arxiv.org/abs/2411.15594); Li et al. [2411.16594](https://arxiv.org/abs/2411.16594). On meta-evaluation: Norman et al., *Reliability without Validity*, [2606.19544](https://arxiv.org/abs/2606.19544). All three were seen in search results only.

## Claims in the current paper

| Claim | Status |
|---|---|
| Expected signed advantage, cost-normalised gain, conformal and Clopper-Pearson guarantees | **Established.** The paper says so correctly. |
| Ternary rescue/tie/harm modelling with weight beta | **Implemented, not novel.** Stated in Glance; follows from Elkan. |
| Marginal estimators cannot support beta without retraining | **Misleading.** True without assumptions, but the plug-in `(1-q1)q2 - beta*q1(1-q2)` works as well here, and refitting Diff-01 for a new beta took 14 to 26 ms. |
| Harm falls in 9 of 9 cases as beta rises | **Unsupported as evidence.** Guaranteed by construction, even for random predictions (`tests/test_validity.py`). |
| 0.6950 accuracy on Fixed-RAG-QA | **Unsupported.** Best cell of a grid on one seed; about 0.656 over 10 seeds. |
| "Leakage-free" Fixed-RAG-QA | **False at passage level.** |
| Hypotheses were pre-specified | **Unverifiable.** No dated record exists. |
| Sign-safe cost normalisation | Implemented; an engineering detail. |
| Audit of the inverted label and constant-zero judge | Correct and useful, but it is a bug fix in the author's own prototype, not a research result. |
| Matched-coverage and honest-baseline evaluation of learned judge deferral on grounded checking | **Potentially novel**, as a combination. Parts exist in 2610.07177 and 2609.39075. |

## Answers to the six questions

1. **Is the core idea genuinely novel?** No.
2. **Is the question meaningful?** Yes. "Does escalating to a second, imperfect judge help, and how would you know?" matters in practice and is an active topic.
3. **Is the methodology defensible?** Not as written. Baselines, inputs, leakage and the harm comparison all need repair. The grouped-CV framework and tests are reusable.
4. **What would a reviewer reject?** The tautological harm result; missing raw and majority baselines; the Tier-2 judge reading a truncated document; 240 items on the only human-labelled dataset; a Tier-2 judge that is not clearly stronger; prior work on the same weight.
5. **What experiments are necessary?** See `EXPERIMENT_PLAN.md`.
6. **Is there a realistic path to a credible preprint by 31 December?** Not for SADR. For the evaluation study, a confirmatory run and an internal draft are realistic. Posting by 31 December is not advisable.

## Recommended direction: the smallest defensible change

> *When does learned deferral between imperfect judges help? A matched-coverage study on grounded hallucination checking.*

Keep the code base, judges, routers and RAGTruth. Demote SADR to one of several routers. The contribution becomes:

1. A protocol: honest static baselines, matched escalation counts, identical inputs for both judges, passage-level grouping, and group-level intervals.
2. A measurement of how much each violation changes the conclusion, using this project's v2 pipeline as the worked example. So far, baseline thresholds and claim splitting changed the picture a lot, and document truncation hardly at all.
3. A confirmatory result on unseen RAGTruth groups, whichever way it comes out.

**Main risk:** reviewers may see it as a small replication of 2609.29769 and 2610.07177. The defence is point 2, which neither paper covers in the parts read. That claim needs a full reading of both before it is written down.
