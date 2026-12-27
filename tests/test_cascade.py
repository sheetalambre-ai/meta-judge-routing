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

    def build(tier1, tier2=None, readings=None, windows=None):
        cascade, calls = Cascade(SETTINGS), []
        monkeypatch.setattr(cascade, "_tokenizer", lambda: None)

        def score(name, pairs, n):
            calls.append(name)
            odds = np.array({"nli": tier1, "minicheck": tier2}[name], float)[:n]
            # Tier-1 logits with these odds, read as neutral when below 0, unless the test gives its own
            logits = np.array(readings, float) if readings else np.c_[odds, np.zeros(n), np.full(n, -50.0)]
            return odds, logits, windows or [[row] for row in logits]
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
    assert [s.judgment for s in verdict.sentences] == ["supported", "indeterminate"]


def test_one_unsupported_sentence_fails_the_answer(make):
    cascade, _ = make([9.0, -9.0, 9.0])
    verdict = cascade.check("doc", "One fact. Two facts. Three facts.")
    assert not verdict.supported and [s.judgment for s in verdict.sentences] == ["supported", "insufficient", "supported"]


def test_single_judge_modes(make):
    cascade, calls = make([0.1], [9.0])
    assert cascade.check("doc", "One fact.", "tier1").decided_by == "tier1"
    verdict = cascade.check("doc", "One fact.", "tier2")
    assert verdict.tier1_log_odds is None and not verdict.escalated and calls == ["nli", "minicheck"]


def test_contradicted_sentence_is_escalated_and_never_supported(make):
    # Far above the threshold, so the old rule accepted it without asking Tier 2
    contradiction = [[0.0, -9.0, 1.0]]
    for tier2, expected in ((-9.0, "contradicted"), (9.0, "indeterminate")):
        cascade, calls = make([5.0], [tier2], contradiction)
        verdict = cascade.check("doc", "One fact.")
        assert verdict.judgment == expected and not verdict.supported and calls == ["nli", "minicheck"]


def test_conflicting_parts_of_the_source_are_reported(make):
    entailed, contradicted = [9.0, 0.0, 0.0], [0.0, 0.0, 9.0]
    cascade, _ = make([5.0], None, [entailed], [[entailed, contradicted]])
    verdict = cascade.check("doc", "One fact.")
    assert verdict.supported and verdict.sentences[0].conflicting_evidence


def test_tier2_alone_does_not_claim_a_reason(make):
    cascade, _ = make(None, [-9.0])
    assert cascade.check("doc", "One fact.", "tier2").judgment == "not_supported"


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
    cascade._judges["minicheck"] = None
    pairs = [(0, "sentence", 0, "w1", "s"), (0, "sentence", 0, "w2", "s"), (0, "sentence", 1, "w1", "t")]
    odds, best, windows = cascade._score("minicheck", pairs, 2)
    assert odds.tolist() == [4.0, -2.0] and best.tolist() == [[0.0, 4.0], [0.0, -2.0]]
    assert [len(w) for w in windows] == [2, 1]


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
    for score, tier2, code in ((9.0, None, 0), (-9.0, None, 1), (0.5, [0.9], 3)):
        fake, _ = make([score], tier2)
        monkeypatch.setattr(cli, "Cascade", lambda *a, _fake=fake, **k: _fake)
        assert cli.main(argv + ["--json"]) == code
        assert json.loads(capsys.readouterr().out)["judgment"] == {0: "supported", 1: "insufficient", 3: "indeterminate"}[code]
    assert cli.main(["check", "--document", str(tmp_path / "missing.txt"), "--answer", "x"]) == 2
    assert "error:" in capsys.readouterr().err


def test_a_failed_model_call_is_an_error_not_a_verdict(make, tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.txt"
    source.write_text("doc", encoding="utf-8")
    broken, _ = make([9.0])
    monkeypatch.setattr(broken, "_score", lambda *a: (_ for _ in ()).throw(RuntimeError("out of memory")))
    monkeypatch.setattr(cli, "Cascade", lambda *a, **k: broken)
    assert cli.main(["check", "--document", str(source), "--answer", "One fact."]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "out of memory" in out.err
