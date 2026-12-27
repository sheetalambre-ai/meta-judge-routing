# Paper readiness checklist

Date: 2026-12-26.

## Rating

| Paper | Rating |
|---|---|
| Current SADR paper (`paper/main.tex`) | **Not yet research-ready.** Do not submit it or the arXiv tarball |
| Proposed evaluation study | **Research direction promising, evidence incomplete** |

## Section by section (proposed study)

| # | Section | Evidence available | Missing |
|---|---|---|---|
| 1 | Title | Working title in `NOVELTY_ASSESSMENT.md` | Final wording after E1 |
| 2 | Abstract | Development results only | Confirmatory numbers |
| 3 | Introduction | Clear practical question; worked example of false wins | Full reading of the four closest papers |
| 4 | Related work | Reviewed list with reading status | Full reading of every cited paper; missing 2026 judge-cascade work added |
| 5 | Problem formulation | Rescue, harm and tie definitions; matched coverage | Attribution to Glance, Elkan, Jitkrittum and Dekoninck |
| 6 | Proposed method (protocol) | Implemented and tested | A protocol commit made before the hold-out run |
| 7 | Experimental setup | Models, data, splits, hardware known | Pinned revisions; judge training-data overlap check; stronger Tier 2 |
| 8 | Results | Exploratory: 450 RAGTruth, 400 HaluEval | E1 confirmatory result; E4 |
| 9 | Ablation studies | First evidence on thresholds, claim splitting, truncation | E2 with intervals on the E1 data |
| 10 | Discussion | Routing beats random, not the best baseline | Error overlap and manual cases (E3) |
| 11 | Limitations | Known and listed below | Update after E1 to E4 |
| 12 | Conclusion | None yet | Depends on E1 |

## Limitations to state

- One human-labelled dataset and one judge pair, both DeBERTa encoders.
- HaluEval errors are LLM-generated.
- Development data had been inspected before the protocol was frozen.
- Minimum over sentences is one possible aggregation; others were not tested.
- Offline simulation: savings are estimated, not observed.

## Checklist before any external sharing

**Validity**
- [x] Static baselines include majority, raw and tuned judges
- [x] Both judges receive the same complete input
- [x] Harm compared at matched escalation counts
- [x] Intervals resample source groups
- [ ] Primary comparison fixed and committed before the hold-out is scored
- [ ] Hold-out scored once
- [ ] A clearly stronger Tier 2 tested, or its absence stated in the abstract

**Reproducibility**
- [x] Tests pass (49 of 49)
- [x] Raw pair-level scores saved
- [ ] All work committed locally
- [ ] Model and dataset revisions pinned
- [ ] Locked environment file
- [ ] Main table reproduced from a clean checkout

**Claims**
- [ ] SADR novelty, H3, "leakage-free Fixed-RAG-QA", 0.6950 and "CPU-only" removed
- [ ] "Pre-specified" used only for the committed protocol
- [ ] Every reference opened and checked
- [ ] Non-significant results described as inconclusive, not as "equal"

**Review**
- [ ] Read by someone who did not build the project
- [ ] Written go or no-go decision
