# Roadmap, 26 to 31 December 2026

Goal by 31 December: **a confirmatory result and an internal draft of the evaluation study.** Not an arXiv submission. If a completion criterion is missed, later days move; the criteria do not.

## 26 December: audit (done)

| | |
|---|---|
| **Tasks** | Audit, literature review, backup, validity module, corrected development run |
| **Files** | The six documents; `src/meta_judge/validity.py`; `scripts/extract_symmetric.py`; `scripts/run_validity_benchmark.py`; `configs/validity_protocol.json`; `tests/test_validity.py` |
| **Tests** | 49 of 49 passed; original 465-cell check passed |
| **Your decision** | Accept the change of direction from SADR to an evaluation study |

## 27 December: freeze and prepare

**Progress, 26 December:** direction accepted. The sampler (task 2) and the protocol (task 3, in a new file `configs/holdout_protocol.json`) are written and tested. A pre-freeze audit is in `docs/HOLDOUT_PREFREEZE_AUDIT.md`. Still open: approval to commit, separate approval to score, the full reading of the four papers, and the "superseded" notes.

| | |
|---|---|
| **Tasks** | 1. Commit all current work locally. 2. Add the hold-out sampler. 3. Amend the protocol as listed in `EXPERIMENT_PLAN.md`, then commit again. 4. Read 2609.29769, 2610.07177, 2612.21516 and 2609.39075 in full. 5. Add a "superseded" note to the old paper and reports |
| **Files** | `scripts/extract_symmetric.py`, `src/meta_judge/data.py` (new function only), `configs/validity_protocol.json`, `README.md`, `BENCHMARK_REPORT.md`, `paper/main.tex` (banner only) |
| **Tests** | Hold-out groups do not overlap development groups; sampler is deterministic; all existing tests pass |
| **Done when** | The protocol commit exists before any hold-out score, and no paper read contradicts the planned contribution |
| **Blockers** | If 2609.29769 or 2610.07177 already covers the evaluation-flaw study, stop and revise the question |

## 28 December: confirmatory run

| | |
|---|---|
| **Tasks** | 1. Run E1 extraction, about 1.5 GPU hours. 2. Run the frozen analysis once. 3. In parallel on CPU: set up the separate environment for Qwen3-4B. 4. After the GPU is free: time 20 items, then score the 450 development items |
| **Files** | `cache/extracted_v3/`, `results/validity_v3/`, new `scripts/extract_generative.py` |
| **Tests** | No non-finite scores; under 0.1% truncated pairs; result re-created from the saved scores |
| **Done when** | The E1 table with intervals exists, and E4 has a go or no-go based on AUROC and measured time |
| **Blockers** | GPU heat (82 C today) or sleep mode. Keep the laptop plugged in and awake |

## 29 December: ablations and errors

| | |
|---|---|
| **Tasks** | 1. E2, one flaw at a time. 2. E3 error overlap. 3. Read 50 harms and 50 rescues by hand. 4. Full E4 run overnight if it passed |
| **Files** | New `scripts/run_flaw_ablation.py`, `scripts/error_analysis.py`, `results/validity_v3/error_cases.csv` |
| **Tests** | With no flaw switched on, the ablation script reproduces the E1 numbers exactly |
| **Done when** | Every flaw has a measured effect with an interval, and the manual labels are saved |
| **Dependencies** | E1 |

## 30 December: consolidate and draft

| | |
|---|---|
| **Tasks** | 1. Generate all tables and figures from result files. 2. Write a new draft; do not edit the SADR paper into shape. 3. Run E5 only if the download is approved |
| **Files** | New `paper/evaluation_study/main.tex` and `references.bib`; new `scripts/make_study_tables.py` |
| **Tests** | LaTeX builds; every number in the text comes from a generated file; every reference was opened and checked |
| **Done when** | A full internal draft exists with no placeholder results |
| **Dependencies** | E1 to E3. If E4 is missing, state the limitation in the abstract |

## 31 December: independent review and decision

| | |
|---|---|
| **Tasks** | 1. Reproduce the main table from a clean checkout. 2. Send the draft to someone who did not build it. 3. Complete `PAPER_READINESS_CHECKLIST.md`. 4. Record go or no-go |
| **Files** | `PAPER_READINESS_CHECKLIST.md`, new `REVIEW_NOTES.md` |
| **Tests** | Full test suite; clean-checkout reproduction |
| **Done when** | A written decision exists |

**Go for external review** only if E1 to E3 are complete, E4 is complete or its absence is stated, and the draft makes no claim beyond its intervals. **A same-day arXiv post is not recommended in any case.**

## Postponed to January or later

- arXiv submission
- Second human-labelled dataset (E7) and transfer across domains
- Paid or frontier judges
- Real latency and deployment tests
- Preference-judging benchmarks (RewardBench, JudgeBench)
- Moving v1 to `legacy/`, neural routers, conformal extensions
