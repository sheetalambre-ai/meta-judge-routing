# Methodology

## Judgment categories

Defined in [`judgment.py`](../src/meta_judge/judgment.py) and tested in [`test_judgment.py`](../tests/test_judgment.py).

| Judgment | Meaning | When it is given |
|---|---|---|
| `supported` | The source states or implies the claim | The deciding judge accepts it, and Tier 1 does not read a contradiction. Tier 1 alone must read entailment |
| `contradicted` | The source conflicts with the claim | Rejected, and Tier 1 reads a contradiction |
| `insufficient` | The source neither supports nor conflicts. Includes unrelated sources | Rejected, and Tier 1 reads neutral |
| `indeterminate` | The judges disagree, or Tier 1 has no confident reading | Accepted although Tier 1 reads a contradiction, accepted by Tier 1 alone without entailment, or rejected although Tier 1 reads entailment |
| `not_supported` | Rejected, reason unknown | Tier 2 ran alone. It cannot tell contradiction from missing evidence |

- **Answer level:** the most serious sentence decides, in the order contradicted, insufficient, not supported, indeterminate, supported.
- **Unrelated evidence has no category of its own**, because neither judge was trained to separate it from missing evidence.
- **The guarantee is limited.** A sentence *that Tier 1 reads as contradicted* is never reported as supported. A contradiction Tier 1 misses can still be.
- **Conflicting sources:** a sentence supported by one window while Tier 1 reads a contradiction in another stays supported and is flagged `conflicting_evidence`.

## From text to score

1. Split the answer into sentences and the source into overlapping windows. Both judges see the same pairs.
2. A judge's support score is its log-odds for "supported" against all its other labels.
3. A sentence takes its best window. An answer takes its weakest sentence.
4. Tier 2 decides instead of Tier 1 if the weakest sentence is close to the threshold, or if Tier 1 would accept a sentence it does not read as entailed.

Labels are looked up by name and model revisions are pinned. Non-finite scores and failed model calls raise an error and never become a verdict. The command line then exits with 2.

## Thresholds and metrics

- **The live tool tunes for balanced accuracy.** With plain accuracy on data that is 67% supported, accepting nearly everything scores well.
- **Router comparisons report each metric with thresholds tuned for it.** Tuning for one and scoring another handicaps the baselines, which was an error in version 2.
- **False positive:** an unsupported answer accepted. **False negative:** a supported answer not accepted, which includes `indeterminate`.
- **Error types:** RAGTruth annotators marked conflicts and unfounded claims separately. An answer with both counts as a conflict.

## Statistics

- 5-fold cross-validation over 10 seeds. Thresholds, temperatures and routers are fitted without the test part, and no source document is in two parts.
- Intervals are 95% bootstraps that resample source documents. They treat the fitted thresholds as given, and are not corrected for multiple comparisons.
- Routers are compared at equal numbers of escalations.
- An interval that includes zero is not evidence that two methods are equal.

## What is not measured

- **Prompt sensitivity:** neither judge takes a prompt.
- **Generalisation:** there is one human-labelled dataset. Labels from a second one are needed.
- **Annotator agreement:** the processed RAGTruth release has one label set, so there is no human ceiling to compare with.
- **Model bias:** only differences between the three task types are reported.

## Reproducing

`python scripts/reproduce.py` runs on a CPU in a few minutes and checks 876 numbers against the files in `data/results/`. It starts from the saved judge scores. The README explains how to recompute those.
