import numpy as np
import pytest

from meta_judge.data import DATASET_LICENSES, VerificationSample, load_halubench, make_group_kfold_splits


def test_halubench_requires_explicit_noncommercial_opt_in():
    assert "CC-BY-NC-4.0" in DATASET_LICENSES["PatronusAI/HaluBench"]
    with pytest.raises(PermissionError, match="CC-BY-NC-4.0"):
        load_halubench(allow_noncommercial=False)


def test_group_kfold_too_few_groups_raises():
    samples = [
        VerificationSample(f"s_{i}", "syn", "qa", "q", "d", "c", i % 2, "only_one_group")
        for i in range(6)
    ]
    with pytest.raises(ValueError, match="unique groups"):
        make_group_kfold_splits(samples, n_splits=5)


def test_group_kfold_zero_leakage():
    samples = []
    # 50 groups, 4 items each (2 pos, 2 neg)
    for g in range(50):
        for k in range(4):
            samples.append(
                VerificationSample(
                    sample_id=f"s_{g}_{k}",
                    dataset="synthetic",
                    task_type="qa",
                    question="q",
                    document=f"doc {g}",
                    claim=f"claim {k}",
                    label=k % 2,
                    group_id=f"group_{g}",
                )
            )

    folds = make_group_kfold_splits(samples, n_splits=5, cal_frac=0.25, seed=42)
    assert len(folds) == 5
    groups = np.array([s.group_id for s in samples])
    all_test = set()
    for f in folds:
        tr_g = set(groups[f["train"]])
        ca_g = set(groups[f["cal"]])
        te_g = set(groups[f["test"]])
        assert len(tr_g & ca_g) == 0
        assert len(tr_g & te_g) == 0
        assert len(ca_g & te_g) == 0
        assert len(f["train"]) > 0 and len(f["cal"]) > 0 and len(f["test"]) > 0
        assert len(all_test & set(f["test"].tolist())) == 0
        all_test.update(f["test"].tolist())
    assert len(all_test) == len(samples)
