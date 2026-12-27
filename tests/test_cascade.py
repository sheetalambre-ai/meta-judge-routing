import json

import numpy as np
import pytest

import meta_judge.__main__ as cli
import meta_judge.cascade as cascade_module
from meta_judge.cascade import Cascade, CascadeSettings, support_log_odds

SETTINGS = CascadeSettings(tier1_threshold=0.0, tier2_threshold=1.0, escalation_margin=2.0)


@pytest.fixture
def make(monkeypatch):
    """A cascade with scripted per-sentence scores and no models."""
    monkeypatch.setattr(cascade_module, "token_window_chunks", lambda document, sentence, tokenizer: [document])

    def build(tier1, tier2=None):
        cascade, calls = Cascade(SETTINGS), []
        monkeypatch.setattr(cascade, "_tokenizer", lambda: None)

        def score(name, pairs, n):
            calls.append(name)
            return np.array({"nli": tier1, "minicheck": tier2}[name], float)[:n]
        monkeypatch.setattr(cascade, "_score", score)
        return cascade, calls
    return build


def test_confident_answers_never_load_tier2(make):
    cascade, calls = make([5.0, 3.0])
    verdict = cascade.check("doc", "One fact. Two facts.")
    assert verdict.supported and verdict.decided_by == "tier1" and not verdict.escalated
    assert calls == ["nli"]


def test_uncertain_answers_are_decided_by_tier2(make):
    cascade, calls = make([5.0, 0.5], [4.0, 0.9])
    verdict = cascade.check("doc", "One fact. Two facts.")
    assert calls == ["nli", "minicheck"] and verdict.escalated and verdict.decided_by == "tier2"
    assert not verdict.supported  # 0.9 is below the tier-2 threshold although tier 1 said yes
    assert [s.supported for s in verdict.sentences] == [True, False]


def test_one_unsupported_sentence_fails_the_answer(make):
    cascade, _ = make([9.0, -9.0, 9.0])
    verdict = cascade.check("doc", "One fact. Two facts. Three facts.")
    assert not verdict.supported and [s.supported for s in verdict.sentences] == [True, False, True]


def test_single_judge_modes(make):
    cascade, calls = make([0.1], [9.0])
    assert cascade.check("doc", "One fact.", "tier1").decided_by == "tier1"
    verdict = cascade.check("doc", "One fact.", "tier2")
    assert verdict.tier1_log_odds is None and not verdict.escalated and calls == ["nli", "minicheck"]


def test_bad_input_is_rejected(make):
    cascade, _ = make([1.0])
    for args in (("", "x"), ("doc", "  "), ("doc", "x", "nope")):
        with pytest.raises(ValueError):
            cascade.check(*args)


def test_best_window_counts_for_each_sentence(monkeypatch):
    import meta_judge.scoring as scoring

    logits = np.array([[0.0, 1.0], [0.0, 4.0], [0.0, -2.0]])
    monkeypatch.setattr(scoring, "score_pairs", lambda *a: (logits, None, 0))
    cascade = Cascade(SETTINGS)
    cascade._judges["minicheck"] = (None, None)
    pairs = [(0, "sentence", 0, "w1", "s"), (0, "sentence", 0, "w2", "s"), (0, "sentence", 1, "w1", "t")]
    assert cascade._score("minicheck", pairs, 2).tolist() == [4.0, -2.0]


def test_log_odds_match_probabilities():
    x = np.array([[2.0, 0.5, -1.0]])
    p = np.exp(x[0]) / np.exp(x[0]).sum()
    assert support_log_odds(x, "nli")[0] == pytest.approx(np.log(p[0] / (1 - p[0])))
    assert support_log_odds(np.array([[1.0, 3.0]]), "minicheck")[0] == 2.0


def test_shipped_settings_load():
    settings = CascadeSettings.load()
    assert np.isfinite([settings.tier1_threshold, settings.tier2_threshold]).all()
    assert settings.escalation_margin > 0


def test_command_line_exit_codes_and_json(make, monkeypatch, tmp_path, capsys):
    source = tmp_path / "source.txt"
    source.write_text("doc", encoding="utf-8")
    argv = ["check", "--document", str(source), "--answer", "One fact."]
    for score, code in ((9.0, 0), (-9.0, 1)):
        fake, _ = make([score])
        monkeypatch.setattr(cli, "Cascade", lambda *a, _fake=fake, **k: _fake)
        assert cli.main(argv + ["--json"]) == code
        assert json.loads(capsys.readouterr().out)["supported"] is (code == 0)
    assert cli.main(["check", "--document", str(tmp_path / "missing.txt"), "--answer", "x"]) == 2
    assert "error:" in capsys.readouterr().err
