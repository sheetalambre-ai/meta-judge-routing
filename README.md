# Meta-Judge: when is a second opinion worth paying for?

[![tests](https://github.com/sheetalambre-ai/meta-judge-routing/actions/workflows/tests.yml/badge.svg)](https://github.com/sheetalambre-ai/meta-judge-routing/actions/workflows/tests.yml)

Checks whether an AI-generated answer is supported by its source document. A small model judges every answer, and a larger model rechecks only the uncertain ones.

The project also asks whether that routing actually helps, and the honest answer so far is **it saves time but does not improve accuracy**.

## Main result

![Accuracy by share of answers escalated, for four routers and Tier 2 alone](docs/images/results.png)

450 human-labelled RAGTruth answers, 10 cross-validation seeds, 95% intervals over source documents:

| Method | Accuracy | Against Tier 2 on everything |
|---|---|---|
| Always the most common label | 67.3% | |
| Tier 1 only (DeBERTa-v3-base NLI) | 67.0% | |
| **Tier 2 only (MiniCheck-DeBERTa-v3-Large)** | **72.7%** | |
| Cascade Routing, 30% sent to Tier 2 | 71.6% | −1.0 points [−3.8, +1.7] |
| SADR (my router), 30% | 71.2% | −1.4 points [−4.3, +1.3] |
| Confidence rule, 30% | 70.8% | −1.9 points [−4.9, +1.0] |
| Random 30% | 68.7% | −4.0 points [−6.8, −1.2] |

- **No router beats Tier 2 alone.** All three intervals include zero, and the point estimates are negative.
- **Routing still carries real signal:** SADR beats random escalation by 2.5 points [1.0, 4.0].
- **The routers are not distinguishable from each other.** Changing how items are assigned to folds moves these gaps by about a point.
- **It is faster:** on 100 single answers the live cascade took 72% of Tier 2's average time (0.80 s against 1.10 s on a laptop RTX 3050).

These are exploratory results on data used while building the method. A larger locked test is written down in advance but **has not been run**.

## Try it

Python 3.10, about 3 GB of disk for the models. A GPU helps but is not required.

```bash
git clone https://github.com/sheetalambre-ai/meta-judge-routing
cd meta-judge-routing
pip install -r requirements.txt
pip install --no-deps -e .

meta-judge check --document examples/source.txt --answer-file examples/answer_unsupported.txt
```

```text
NOT SUPPORTED  (decided by tier2, escalated, 8080 ms)
  [ok] The Northfield Library reopened in March 2025 after a two-year renovation.
  [??] It is open seven days a week.
```

The source says the library opens Tuesday to Saturday. The time includes the first use of the GPU. Exit codes are 0 for supported, 1 for not supported and 2 for bad input. `--json` prints every score, and `--mode tier1` or `--mode tier2` uses one judge.

```python
from meta_judge.cascade import Cascade

verdict = Cascade().check(document=source_text, answer=answer_text)
verdict.supported, verdict.decided_by, verdict.sentences
```

## How it works

```mermaid
flowchart LR
    A[Answer] --> B[Split into sentences]
    D[Source document] --> E[Overlapping windows]
    B --> F[Tier 1: small NLI model]
    E --> F
    F --> G{Close to the<br/>decision threshold?}
    G -- no --> H[Verdict]
    G -- yes --> I[Tier 2: MiniCheck-Large] --> H
```

A sentence is supported if any window of the source supports it. An answer is supported only if its weakest sentence is. The live tool uses the confidence rule because it needs no extra feature models.

| Path | Contents |
|---|---|
| `src/meta_judge/cascade.py`, `scoring.py` | The live tool: decision rule, pinned models, batched scoring |
| `src/meta_judge/routers.py` | SADR, Diff-01 and Cascade Routing |
| `src/meta_judge/validity.py` | Matched escalation counts, clustered intervals, leakage checks |
| `scripts/` | Benchmark, reproduction, calibration and the locked hold-out runner |
| `data/` | Judge scores for the development items and the results on this page |
| `docs/AUDIT.md` | What was wrong before, prior work, leakage checks and hold-out status |
| `legacy/` | The first prototype, unchanged. Its results are invalid |

## What went wrong, and what it taught me

The first version claimed 67.75% accuracy at 18% of the cost. That number was meaningless, and the second version had subtler problems.

| Mistake | Effect | Fix |
|---|---|---|
| Read the NLI model's "contradiction" output as "supported" | Tier 1's scores were inverted | Look labels up by name, with a regression test |
| Turned LLM request errors into a "0" verdict | The LLM judge said "0" on all 400 test items | Fail loudly |
| Scored whole answers as one claim | Tier 2 AUROC of 0.70 instead of 0.80 | Score each sentence |
| Tuned the baseline for one metric and scored it on another | SADR looked much better than it was | Tune for the reported metric |
| Compared harm between policies that escalate different amounts | A "result" that holds even for random numbers | Compare at equal escalation counts |

SADR is also **not new**: a December 2026 paper weighs rescues against harms in the same way. The [audit](docs/AUDIT.md) has the evidence.

## Reproduce

```bash
pytest                          # no model downloads needed
python scripts/reproduce.py     # CPU only; downloads RAGTruth and refits every router
```

`reproduce.py` starts from saved judge scores and compares 144 accuracies, AUROCs and intervals with the committed result. It fails if any differs by more than 0.005. CI runs it on every pull request.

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
```

</details>

## Limitations

- One human-labelled dataset and one pair of small English models. Tier 2 is only 5 points better than always giving the most common label.
- The thresholds were fitted on RAGTruth. Recalibrate them (`scripts/calibrate_cascade.py`) before using the tool on other text, and do not use it for decisions that matter without human review.
- The learned routers also need two extra encoder models, whose cost is not counted above. The live tool does not use them.
- Latency comes from one laptop and one run. The slowest 5% of answers gain little, because they pay for both judges.

## Credits and licence

Code: [MIT](LICENSE). Models and datasets: [third-party licences](LICENSES_THIRD_PARTY.md). Data: [RAGTruth](https://arxiv.org/abs/2401.00396). Tier 2: [MiniCheck](https://arxiv.org/abs/2404.10774). Baseline routers follow [Jitkrittum et al.](https://arxiv.org/abs/2307.02764) and [Dekoninck et al.](https://arxiv.org/abs/2410.10347).
## Authorship

I built the original prototype and chose the direction of this version. An AI assistant (Claude) wrote much of the current code, tests, audit and documentation, and the commits credit it.
