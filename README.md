# Meta-Judge: cost-aware checking of AI answers against their sources

[![tests](https://github.com/sheetalambre-ai/meta-judge-routing/actions/workflows/tests.yml/badge.svg)](https://github.com/sheetalambre-ai/meta-judge-routing/actions/workflows/tests.yml)

Meta-Judge checks whether an AI-generated answer is supported by its source document, sentence by sentence. A small model judges every answer. A larger model rechecks only the answers the small one is unsure about. Each sentence is reported as supported, contradicted, lacking evidence or indeterminate.

The repository contains the tool and a controlled evaluation of the routing step: **does sending only some answers to the larger model work as well as sending all of them?**

**Finding:** on 450 human-labelled answers, no routing method was more accurate than using the larger model on everything. Routing can save time, but nothing here shows that it improves accuracy.

> **Correction, 27 December 2026.** The tool's earlier decision rule could report a claim as supported although the small model read the source as contradicting it. The corrected rule cuts accepted unsupported answers from 60% to 16%, but now fails to accept 43% of supported ones (15% before). In a stress test it still accepts about half of deliberately contradicted claims. The router comparison below is not affected. Details: [RESULTS.md](RESULTS.md).

## Why this matters

Retrieval-augmented systems can state things their sources do not say. Checking each answer with a second model catches some of these errors, but it adds time to every request. A cascade promises to cut that cost by using the larger model selectively.

That promise is easy to overstate. A router can look useful because the baseline was poorly tuned, because it was allowed more escalations than its rival, or because related documents appear in both training and test data. The evaluation here controls for each of these.

## Architecture

```mermaid
flowchart LR
    A[Answer] --> B[Split into sentences]
    D[Source document] --> E[Overlapping windows]
    B --> F[Tier 1: small NLI model]
    E --> F
    F --> G{Close call, or accepted<br/>without entailment?}
    G -- no --> H[Judgment per sentence]
    G -- yes --> I[Tier 2: MiniCheck-Large] --> H
```

- **Tier 1:** DeBERTa-v3-base, trained for natural language inference.
- **Tier 2:** MiniCheck-DeBERTa-v3-Large, trained for grounded fact-checking.
- **Judgment:** each sentence takes its best-supporting window. An answer counts as supported only if every sentence is. [docs/METHODOLOGY.md](docs/METHODOLOGY.md) defines each category.

| Path | Contents |
|---|---|
| `src/meta_judge/judgment.py` | What each judgment means and how scores become one |
| `src/meta_judge/cascade.py`, `scoring.py` | Live tool: escalation, pinned models, batched scoring |
| `src/meta_judge/routers.py` | Three learned routers |
| `src/meta_judge/validity.py` | Matched escalation counts, clustered intervals, leakage checks |
| `scripts/` | Benchmark, reproduction, calibration, hold-out runner |
| `data/` | Judge scores and results behind this page |
| `legacy/` | First prototype, unchanged. Its results are invalid |
| [RESULTS.md](RESULTS.md), [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md) | Verified results, what was run and when, what is planned |

## Engineering decisions

| Decision | Reason |
|---|---|
| Score sentences, not whole answers | Raises Tier 2's AUROC from 0.70 to 0.80 on the same answers |
| Give both judges identical overlapping windows | Long documents are not cut off, and differences between judges are not caused by different input |
| Escalate by distance from the tuned threshold | The best cut-off is far from a probability of 0.5, so distance from 0.5 measures the wrong uncertainty |
| Use the confidence rule in the live tool | It needs no extra models, and the learned routers were not measurably better |
| Look up model labels by name and pin model revisions | Prevents silently inverted verdicts and changes in upstream models |
| Never report support where Tier 1 reads a contradiction | A tuned cut-off alone let 192 of 206 such sentences through |
| Tune the live tool for balanced accuracy | Plain accuracy rewards accepting almost everything when most answers are supported |
| Load Tier 2 only when needed | Confident answers never pay for it |

## Evaluation method

- **Data:** 450 RAGTruth answers from 303 source documents, covering question answering, summaries and descriptions of structured data. Labels are human annotations.
- **Splits:** 5-fold cross-validation over 10 seeds. Training, calibration and test parts never share a source document.
- **Baselines:** the most common label, each judge alone, a confidence rule and random escalation. Thresholds are tuned for accuracy, the metric reported.
- **Fair comparison:** routers are compared at the same number of escalations.
- **Uncertainty:** 95% bootstrap intervals that resample whole source documents.

Routers compared: Cascade Routing, Diff-01, and SADR, which predicts whether escalating would fix or break a verdict. SADR is not a new method: [a December 2026 paper](https://arxiv.org/abs/2612.21516) describes the same weighting.

## Results

![Accuracy by share of answers escalated, for four routers and Tier 2 alone](docs/images/results.png)

| Method | Accuracy | Difference from Tier 2 on everything |
|---|---|---|
| Always the most common label | 67.3% | |
| Tier 1 only | 67.0% | |
| **Tier 2 only** | **72.7%** | |
| Cascade Routing, 30% escalated | 71.6% | −1.0 points [−3.8, +1.7] |
| SADR, 30% | 71.2% | −1.4 points [−4.3, +1.3] |
| Confidence rule, 30% | 70.8% | −1.9 points [−4.9, +1.0] |
| Diff-01, 30% | 70.6% | −2.1 points [−4.9, +0.7] |
| Random, 30% | 68.7% | −4.0 points [−6.8, −1.2] |

- **No router beat Tier 2 alone.** The intervals include zero, so this does not show that they are equally good either.
- **Routing does better than chance.** SADR beat random escalation by 2.5 points [1.0, 4.0].
- **The routers cannot be ranked.** Changing the fold assignment moves these gaps by about a point.
- **The same holds for balanced accuracy.** With thresholds tuned for it, every router is 2 to 3 points below Tier 2 alone.
- **The cascade was faster.** On 100 single answers it averaged 0.80 s, against 1.10 s for Tier 2, on a laptop RTX 3050. This was measured before the correction, which escalates slightly more often.

These results are exploratory, because the same data was used during development. A larger hold-out test is specified in [`configs/holdout_protocol.json`](configs/holdout_protocol.json) and **has not been run**.

## Usage

Python 3.10, about 3 GB of disk for the models. A GPU helps but is not required.

```bash
git clone https://github.com/sheetalambre-ai/meta-judge-routing
cd meta-judge-routing
pip install -r requirements.txt
pip install --no-deps -e .

meta-judge check --document examples/source.txt --answer-file examples/answer_unsupported.txt
```

```text
CONTRADICTED  (decided by tier1, 5418 ms)
  [SUPPORTED] The Northfield Library reopened in March 2025 after a two-year renovation.
  [CONTRADICTED] It is open seven days a week.
```

The source says the library opens Tuesday to Saturday. This run used a CPU. Exit codes are 0 for supported, 1 for not supported, 2 for an error and 3 for indeterminate. `--json` prints every score, and `--mode tier1` or `--mode tier2` uses one judge.

```python
from meta_judge.cascade import Cascade

verdict = Cascade().check(document=source_text, answer=answer_text)
verdict.judgment, verdict.supported, verdict.sentences
```

## Reproducing the results

```bash
pytest                          # no model downloads needed
python scripts/reproduce.py     # CPU only; downloads RAGTruth and recomputes every result
```

`reproduce.py` starts from the saved judge scores and compares 876 numbers with the committed results. It fails if any differs by more than 0.005. CI runs it on every pull request, and also runs the live tool with freshly downloaded models.

<details>
<summary>Rescore from scratch (GPU recommended, about 15 minutes on an RTX 3050)</summary>

```bash
python -c "from meta_judge.scoring import MODELS, model_path; [model_path(m, download=True) for m in MODELS]"
python -c "from huggingface_hub import snapshot_download as get; get('cross-encoder/ms-marco-MiniLM-L-6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a'); get('BAAI/bge-small-en-v1.5', revision='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a')"
python scripts/reproduce.py --samples-out work
python scripts/extract_symmetric.py --judge nli       --samples-dir work --scores-dir work
python scripts/extract_symmetric.py --judge minicheck --samples-dir work --scores-dir work
python scripts/extract_encoders.py --samples-dir work --scores-dir work
python scripts/run_validity_benchmark.py --encoders --samples-dir work --scores-dir work --results-dir work
python scripts/stress_test.py --samples-dir work
```

</details>

## Limitations

- **Contradictions still get through.** The small model often reads a negated or altered claim as entailed, with high confidence.
- **Weak on structured data.** The tool does not accept 80% of supported answers that describe structured records.
- **Narrow evidence:** one human-labelled dataset and one pair of small English models. Tier 2 is only 5 points better than always giving the most common label.
- **Thresholds are specific to RAGTruth.** Recalibrate with `scripts/calibrate_cascade.py` before using the tool on other text. Do not use it for important decisions without human review.
- **Routing cost is partly uncounted.** The learned routers need two extra encoder models that the accuracy table does not charge for. The live tool does not use them.
- **Latency comes from one laptop and one run.** The slowest answers gain little, because they pay for both judges.

## Earlier versions

The first prototype reported 67.75% accuracy at 18% of the cost. That result is invalid: it read the model's "contradiction" output as "supported" and recorded failed LLM requests as verdicts. [docs/AUDIT.md](docs/AUDIT.md) documents these errors, later corrections, leakage checks and related work.

## Credits and licence

Code: [MIT](LICENSE). Models and datasets: [third-party licences](LICENSES_THIRD_PARTY.md). Data: [RAGTruth](https://arxiv.org/abs/2401.00396). Tier 2: [MiniCheck](https://arxiv.org/abs/2404.10774). Baseline routers follow [Jitkrittum et al.](https://arxiv.org/abs/2307.02764) and [Dekoninck et al.](https://arxiv.org/abs/2410.10347).
