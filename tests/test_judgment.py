"""What each judgment category means. Contradicting evidence must never come out as SUPPORTED."""

import itertools

import numpy as np
import pytest

from meta_judge.cascade import CascadeSettings, judge_sentences, needs_tier2, support_log_odds
from meta_judge.calibration import best_threshold
from meta_judge.judgment import Judgment, Reading, judge_answer, judge_sentence, nli_reading

ENT, NEU, CON = Reading.ENTAILMENT, Reading.NEUTRAL, Reading.CONTRADICTION
# Real Tier-1 logits [entailment, neutral, contradiction], rounded, from the pinned model
SUPPORTED = [4.0, -2.3, -2.1]
CONTRADICTED = [-0.9, -2.7, 2.6]  # 3% entailment, 97% contradiction
MISSING = [-2.6, 5.4, -3.6]
PERMISSIVE = CascadeSettings(tier1_threshold=-4.716, tier2_threshold=-3.2069, escalation_margin=1.7065)


def judge(logits, settings=PERMISSIVE, tier2=None):
    odds = support_log_odds(np.array([logits]), "nli")
    return judge_sentences(settings, odds, [nli_reading(logits)], None if tier2 is None else [tier2])[0]


def test_readings():
    assert [nli_reading(x) for x in (SUPPORTED, MISSING, CONTRADICTED)] == [ENT, NEU, CON]


def test_supported_claim():
    assert judge(SUPPORTED) is Judgment.SUPPORTED


def test_contradiction_above_the_threshold_is_not_supported():
    """The published defect: log-odds of -3.6 passed the accuracy-tuned cut-off of -4.7."""
    assert support_log_odds(np.array([CONTRADICTED]), "nli")[0] > PERMISSIVE.tier1_threshold
    assert judge(CONTRADICTED) is not Judgment.SUPPORTED
    assert judge(CONTRADICTED, tier2=-9.0) is Judgment.CONTRADICTED
    assert judge(CONTRADICTED, tier2=9.0) is Judgment.INDETERMINATE


def test_missing_and_unrelated_evidence_is_insufficient():
    assert judge(MISSING) is Judgment.INSUFFICIENT
    assert judge(MISSING, tier2=-9.0) is Judgment.INSUFFICIENT


def test_ambiguous_evidence_is_indeterminate_or_escalated():
    barely_neutral = [0.0, 0.5, -1.0]
    odds = support_log_odds(np.array([barely_neutral]), "nli")
    assert needs_tier2(odds, [nli_reading(barely_neutral)], PERMISSIVE)
    assert judge(barely_neutral) is Judgment.INDETERMINATE  # Tier 1 alone may not accept a neutral reading
    assert judge(barely_neutral, tier2=9.0) is Judgment.SUPPORTED
    assert judge(SUPPORTED, tier2=-9.0) is Judgment.INDETERMINATE  # the judges disagree


def test_no_combination_turns_a_contradiction_into_support():
    for one, two in itertools.product((True, False), (True, False, None)):
        assert judge_sentence(CON, one, two) is not Judgment.SUPPORTED
    for reading, one in itertools.product((NEU, CON), (True, False)):
        assert judge_sentence(reading, one, None) is not Judgment.SUPPORTED


def test_random_scores_and_settings_never_support_a_contradiction():
    rng = np.random.default_rng(0)
    for logits, t1, t2, two in zip(rng.normal(0, 4, (3000, 3)), rng.normal(-3, 3, 3000), rng.normal(-3, 3, 3000),
                                   rng.normal(0, 5, 3000)):
        settings = CascadeSettings(t1, t2, 1.0)
        for tier2 in (None, two):
            if judge(logits, settings, tier2) is Judgment.SUPPORTED:
                assert logits[2] < max(logits[0], logits[1])


def test_ties_never_resolve_to_entailment():
    assert nli_reading([1.0, 1.0, 0.0]) is NEU
    assert nli_reading([1.0, 0.0, 1.0]) is CON
    assert nli_reading([0.0, 0.0, 0.0]) is CON


@pytest.mark.parametrize("bad", ([np.nan, 0, 0], [np.inf, 0, 0], [1, 2], []))
def test_malformed_judge_output_is_an_error_not_a_verdict(bad):
    with pytest.raises(ValueError, match="finite logits"):
        nli_reading(bad)


def test_a_judge_without_categories_does_not_guess_a_reason():
    assert judge_sentence(None, None, False) is Judgment.NOT_SUPPORTED
    assert judge_sentence(None, None, True) is Judgment.SUPPORTED
    with pytest.raises(ValueError, match="no judge"):
        judge_sentence(None, None, None)


def test_the_most_serious_sentence_decides_the_answer():
    S, C, I, U = Judgment.SUPPORTED, Judgment.CONTRADICTED, Judgment.INSUFFICIENT, Judgment.INDETERMINATE
    assert judge_answer([S, S]) is S and judge_answer([S, U]) is U
    assert judge_answer([U, I, S]) is I and judge_answer([I, C, U]) is C
    with pytest.raises(ValueError):
        judge_answer([])


def test_balanced_threshold_does_not_reward_accepting_everything():
    p = np.array([0.1, 0.2, 0.6, 0.7] + [0.3, 0.8, 0.8, 0.8, 0.9, 0.9, 0.9, 0.9, 0.5, 0.55, 0.65, 0.66])
    y = np.array([0] * 4 + [1] * 12)
    false_positives = {o: ((p >= best_threshold(p, y, o)) & (y == 0)).sum() for o in ("accuracy", "balanced_accuracy")}
    assert false_positives == {"accuracy": 2, "balanced_accuracy": 0}
    with pytest.raises(ValueError, match="objective"):
        best_threshold(p, y, "f1")
    with pytest.raises(ValueError, match="both classes"):
        best_threshold(p, np.ones(16), "balanced_accuracy")
