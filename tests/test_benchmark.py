"""Splits, calibration, routers and features used by the benchmark. No model downloads."""

import numpy as np
import pytest

import run_validity_benchmark as benchmark
from meta_judge.calibration import TemperatureScaler, best_accuracy_threshold
from meta_judge.data import JudgeOutput, VerificationSample, build_eval_claim, make_group_kfold_splits
from meta_judge.features import COLUMNS, build_feature_table, extract_lexical_features
from meta_judge.routers import CascadeRoutingRouter, Diff01Router, SADRRouter, compute_ternary_targets
from meta_judge.scoring import nli_columns
from reproduce import differences


def _sample(i, group, task="qa", question="Why?", claim="Because."):
    return VerificationSample(str(i), "d", task, question, "doc", claim, i % 2, group)


# --------------------------------------------------------------------------- the prototype's label bug
def test_nli_columns_are_looked_up_by_name():
    assert nli_columns({"entailment": 0, "neutral": 1, "contradiction": 2}) == [0, 1, 2]
    assert nli_columns({"CONTRADICTION": 0, "NEUTRAL": 1, "ENTAILMENT": 2}) == [2, 1, 0]
    with pytest.raises(ValueError, match="entailment"):
        nli_columns({"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2})


# --------------------------------------------------------------------------- splits and leakage
def test_folds_never_share_a_group_and_test_every_item_once():
    samples = [_sample(i, f"g{i // 4}") for i in range(200)]
    groups = np.array([s.group_id for s in samples])
    tested = []
    for fold in make_group_kfold_splits(samples, seed=3):
        parts = [set(groups[fold[k]]) for k in ("train", "cal", "test")]
        assert all(parts) and not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        tested += fold["test"].tolist()
    assert sorted(tested) == list(range(200))
    with pytest.raises(ValueError, match="unique groups"):
        make_group_kfold_splits([_sample(i, "one") for i in range(6)])


def test_test_labels_cannot_influence_thresholds_or_routing():
    rng = np.random.default_rng(0)
    n = 300
    fold = {"train": np.arange(0, 180), "cal": np.arange(180, 240), "test": np.arange(240, n)}
    X, logits, y = rng.normal(size=(n, 5)), rng.normal(size=n), rng.integers(0, 2, n)

    def decisions(y):
        c1, threshold = benchmark._calibrate(logits, y, fold["cal"])
        c2 = (X[:, 0] > 0).astype(int) ^ (1 - y)
        return threshold, benchmark._router_scores(X, c1, c2, logits, threshold, fold, 0, 3.0, np.random.default_rng(1))

    flipped = y.copy()
    flipped[fold["test"]] = 1 - flipped[fold["test"]]
    (t_a, a), (t_b, b) = decisions(y), decisions(flipped)
    assert t_a == t_b
    assert all(np.array_equal(a[name], b[name]) for name in a)


# --------------------------------------------------------------------------- calibration
def test_temperature_scaling_recovers_a_known_temperature():
    rng = np.random.default_rng(0)
    true = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-true))).astype(int)
    assert TemperatureScaler().fit(4 * true, y).temperature == pytest.approx(4, rel=0.05)


def test_threshold_maximises_accuracy():
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y = np.array([0, 0, 1, 1, 1])
    t = best_accuracy_threshold(p, y)
    assert ((p >= t) == y).all() and 0.2 < t <= 0.3


def test_log_odds_agree_with_the_live_cascade():
    from meta_judge.cascade import support_log_odds

    logits = np.array([[2.0, 0.5, -1.0]])
    p = np.exp(logits[0]) / np.exp(logits[0]).sum()
    assert benchmark.log_odds(JudgeOutput(p[0], logits[0].tolist(), 5)) == pytest.approx(support_log_odds(logits, "nli")[0])
    assert benchmark.log_odds(JudgeOutput(0.9, [1.0, 3.0], 5)) == support_log_odds(np.array([[1.0, 3.0]]), "minicheck")[0]


# --------------------------------------------------------------------------- routers
def _routing_data(n=600):
    """Escalating fixes the verdict when x0 is high and breaks it when x0 is low."""
    X = np.random.default_rng(1).normal(size=(n, 5))
    return X, (X[:, 0] <= 0.7).astype(int), (X[:, 0] >= -0.7).astype(int)


def test_ternary_targets():
    assert compute_ternary_targets([1, 0, 1, 0], [0, 1, 1, 0]).tolist() == [0, 2, 1, 1]


def test_every_router_ranks_rescue_above_tie_above_harm():
    X, c1, c2 = _routing_data()
    tr, ca, te = slice(0, 360), slice(360, 480), slice(480, 600)
    cal = X[ca], c1[ca], c2[ca]
    q1, q2 = CascadeRoutingRouter(0).fit(X[tr], c1[tr], c2[tr], *cal).predict_quality(X[te])
    outcome = compute_ternary_targets(c1[te], c2[te])
    for score in (SADRRouter(0).fit(X[tr], c1[tr], c2[tr], *cal).predict_advantage(X[te]),
                  Diff01Router(0).fit(X[tr], c1[tr], c2[tr]).predict_advantage(X[te]), q2 - q1):
        harm, tie, rescue = (score[outcome == k].mean() for k in (0, 1, 2))
        assert harm < tie - 0.3 and tie < rescue - 0.3


def test_sadr_probabilities_and_harm_weight():
    X, c1, c2 = _routing_data()
    router = SADRRouter(0).fit(X, c1, c2, X[:100], c1[:100], c2[:100])
    p = router.predict_probs(X)
    assert p.sum(axis=1) == pytest.approx(np.ones(len(X)))
    assert router.predict_advantage(X, 3.0) == pytest.approx(p[:, 2] - 3 * p[:, 0])


def test_routers_handle_a_fold_with_missing_outcomes():
    X, c1, c2 = _routing_data()
    ones = np.ones(len(X), dtype=int)
    for a, b, expected in ((ones, ones, 0), (1 - ones, ones, 1), (ones, 1 - ones, -1)):
        assert np.all(SADRRouter(0).fit(X, a, b, X, a, b).predict_advantage(X) == expected)
        assert np.all(Diff01Router(0).fit(X, a, b).predict_advantage(X) == expected)
        q1, q2 = CascadeRoutingRouter(0).fit(X, a, b, X, a, b).predict_quality(X)
        assert np.all(q2 - q1 == expected)
    p = SADRRouter(0).fit(X, ones, c2, X, ones, c2).predict_probs(X)  # no rescue in training
    assert p[:, 2].max() < 0.01 and p[c2 == 0, 0].mean() > 0.9


# --------------------------------------------------------------------------- features and inputs
def test_lexical_features_flag_mismatches():
    f = extract_lexical_features("Apple reported revenue of 100 billion dollars in 2024.",
                                 "Microsoft did not report revenue of 250 billion dollars.")
    assert f["number_mismatch_rate"] == 1 and f["negation_mismatch"] == 1 and f["entity_mismatch_rate"] == 1


def test_feature_table_matches_its_columns():
    out = JudgeOutput(0.7, [1.0, -0.2, -1.0], 50, {"p_entail": 0.7})
    X = build_feature_table(["a b"], ["a"], [out], [50], ce_logits=[0.0], bi_cosines=[0.4])
    row = dict(zip(COLUMNS, X[0]))
    assert X.shape == (1, len(COLUMNS)) == (1, len(set(COLUMNS)))
    assert (row["p_entail"], row["ce_prob"], row["bi_cosine"]) == (0.7, 0.5, 0.4)


def test_short_answers_are_checked_with_their_question():
    assert build_eval_claim(_sample(0, "g")) == "Question: Why? Answer: Because."
    assert build_eval_claim(_sample(0, "g", task="summary")) == "Because."


# --------------------------------------------------------------------------- reproduction
def test_reproduction_check_sees_every_nested_number():
    assert dict(differences({"a": {"b": 1.0}, "c": 2.0}, {"a": {"b": 1.5}, "c": 2.0})) == {"/a/b": 0.5, "/c": 0.0}
    with pytest.raises(KeyError):
        dict(differences({"a": 1.0}, {}))
