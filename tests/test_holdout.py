"""Tests for the label-blind hold-out sampler and the scoring lock."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from meta_judge.holdout import (
    approval_problems, business_key, encoder_problems, freeze_problems, holm, items_digest, link_groups, logit_problems, look_state,
    paired_cluster_test, select_holdout, verdict,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))


class _NoLabels(dict):
    def __getitem__(self, k):
        assert k != "label", "sampler read a label"
        return super().__getitem__(k)


def _biz(name, addr):
    return f"{{'name': '{name}', 'address': '{addr}', 'hours': {{'Monday': '9:0-17:0'}}}}"


def _rows():
    rows = []
    for split, n in (("train", 12), ("test", 5)):
        for task in ("qa", "summary", "data2txt"):
            for g in range(n):
                uid = f"{split}{task}{g}"
                doc = _biz(uid, f"{g} Main St") if task == "data2txt" else " ".join(f"{uid}w{i}" for i in range(40))
                rows += [_NoLabels(sample_id=f"{uid}_{r}", split=split, task_type=task, group_id="g_" + uid,
                                   document=doc, label=r % 2) for r in range(4)]
    return rows


DEV = ["g_testqa0", "g_testsummary0", "g_testdata2txt0"]


def test_sampler_is_label_blind_deterministic_and_disjoint_from_dev():
    items, _ = select_holdout(_rows(), DEV, n_train_groups=10, responses_per_train_group=2, seed=1)
    again, _ = select_holdout(_rows()[::-1], DEV, n_train_groups=10, responses_per_train_group=2, seed=1)
    other, _ = select_holdout(_rows(), DEV, n_train_groups=10, responses_per_train_group=2, seed=2)
    assert items == again and items_digest(items) != items_digest(other)
    assert not {i["group_id"] for i in items} & set(DEV)
    train = [i for i in items if i["split"] == "train"]
    assert len(train) == 20 and len({i["group_id"] for i in train}) == 10
    assert sum(i["split"] == "test" for i in items) == 4 * 3 * 4  # every unseen test response is kept
    assert all("label" not in i for i in items)


def test_groups_that_share_text_or_business_with_dev_are_excluded():
    rows = _rows()
    dev_text = next(r["document"] for r in rows if r["group_id"] == "g_testqa0")
    for r in rows:
        if r["group_id"] == "g_testsummary1":
            r["document"] = "new intro " + dev_text
        if r["group_id"] == "g_traindata2txt3":
            r["document"] = _biz("TESTdata2txt0", "0 main st") + " different review"
    items, info = select_holdout(rows, DEV, 10, 2, seed=1)
    got = {i["group_id"] for i in items}
    assert "g_testsummary1" not in got and "g_traindata2txt3" not in got
    assert info["excluded_linked_to_dev"] == {"train": ["g_traindata2txt3"], "test": ["g_testsummary1"]}


def test_linking_uses_business_identity_not_json_boilerplate():
    a, b = _biz("Cafe A", "1 Main St"), _biz("Cafe B", "2 Main St")
    c = link_groups({"a": ("data2txt", a), "b": ("data2txt", b), "c": ("data2txt", a + " more")})
    assert c["a"] == c["c"] != c["b"]
    assert business_key("no fields") != business_key("other text")


def test_sampler_refuses_short_pools_and_duplicate_ids():
    with pytest.raises(ValueError, match="eligible"):
        select_holdout(_rows(), DEV, 100, 2)
    with pytest.raises(ValueError, match="unique"):
        select_holdout(_rows() + _rows()[:1], DEV, 10, 2)


def test_lock_opens_only_when_everything_is_committed(tmp_path):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com",
                                     "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)
    git("init")
    (tmp_path / "configs").mkdir()
    p = tmp_path / "configs" / "p.json"
    p.write_text("{}")
    check = lambda: freeze_problems(str(tmp_path), ["configs"], ["configs/p.json"])
    assert check()  # untracked, no commit
    git("add", "."); git("commit", "-m", "x")
    assert check() == []
    p.write_text("{ }")
    assert check()  # edited after freezing
    p.write_text("{}"); (tmp_path / "configs" / "extra.json").write_text("{}")
    assert check()  # new file beside the frozen ones


def test_paired_cluster_test_holm_and_verdict():
    g = np.repeat(np.arange(200), 2)
    up = paired_cluster_test(np.random.default_rng(0).normal(0.1, 0.2, 400), g, 2000)
    assert up["ci_low"] > 0 and up["p"] < 0.01 and up["n_clusters"] == 200
    assert paired_cluster_test(np.zeros(400), g, 200)["p"] == 1.0
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert verdict(0.001, 0.03, 0.02).startswith("supported")
    assert verdict(-0.03, -0.001, 0.02).startswith("router is worse")
    assert verdict(-0.01, 0.019, 0.02).startswith("no gain")
    assert verdict(-0.01, 0.03, 0.02) == "inconclusive"


def test_transfer_folds_never_share_a_cluster():
    from run_holdout import transfer_folds
    split = np.array(["train"] * 80 + ["test"] * 20)
    groups = np.array([f"c{i // 2}" for i in range(100)])
    groups[80] = "c0"  # a cluster that spans both splits
    y = np.arange(100) % 2
    for f in transfer_folds(split, groups, y)(0):
        parts = [set(groups[f[k]]) for k in ("train", "cal", "test")]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        assert set(f["test"]) == set(range(80, 100))


def test_committed_manifest_matches_protocol_and_has_no_labels():
    with open(os.path.join(_ROOT, "configs", "holdout_manifest.json"), encoding="utf-8") as f:
        m = json.load(f)
    with open(os.path.join(_ROOT, "configs", "holdout_protocol.json"), encoding="utf-8") as f:
        assert m["sampling"] == json.load(f)["sampling"]
    assert m["n_items"] == sum(c["items"] for c in m["counts"].values()) == 2860
    assert "items" not in m and all(len(m[k]) == 64 for k in ("items_sha256", "text_sha256"))


def _json(*parts):
    with open(os.path.join(_ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


def test_commit_alone_does_not_unlock_and_later_changes_need_a_deviation(tmp_path):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com",
                                     "-c", "commit.gpgsign=false", *a], check=True, capture_output=True, text=True).stdout.strip()
    git("init"); (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "p.json").write_text("{}")
    git("add", "."); git("commit", "-m", "freeze")
    check = lambda *files: approval_problems(str(tmp_path), ["configs"], "configs/ok.json", [{"files": files}])
    assert "not approved" in check()[0]
    frozen = git("rev-parse", "HEAD")
    (tmp_path / "configs" / "ok.json").write_text(json.dumps({"frozen_commit": frozen}))
    git("add", "."); git("commit", "-m", "approve")
    assert check() == []
    (tmp_path / "configs" / "p.json").write_text("{ }")
    git("commit", "-am", "edit")
    assert "p.json" in check()[0] and check("configs/p.json") == []
    assert "p.json" in check("configs/other.json")[0]  # an unrelated deviation does not excuse it
    (tmp_path / "configs" / "ok.json").write_text(json.dumps({"frozen_commit": "HEAD"}))
    git("commit", "-am", "bad")
    assert "valid frozen commit" in check()[0]


def test_logit_checks_find_each_failure():
    good = dict(sample_ids=["a", "b"], pairs=[[0, "s", 0], [1, "s", 0]], logits=[[0., 1.], [1., 0.]], tokens=[5, 5],
                n_pairs=2, n_pairs_truncated=0, logit_order=["u", "s"], model_path="x/rev1")
    check = lambda **kw: logit_problems({**good, **kw}, ["a", "b"], "rev1", ["u", "s"], 0.001)
    assert check() == []
    for bad in (dict(sample_ids=["b", "a"]), dict(pairs=[[0, "s", 0], [0, "s", 1]]), dict(logits=[[0., float("nan")], [1., 0.]]),
                dict(n_pairs_truncated=1), dict(model_path="x/rev2"), dict(tokens=[5]), dict(logit_order=["s", "u"])):
        assert check(**bad), bad


def test_encoder_checks_find_each_failure():
    spec = {"revisions": {"ce_logits": "r1", "bi_cosines": "r2"}, "max_words": 320}
    good = dict(sample_ids=["a", "b"], ce_logits=[0.1, 0.2], bi_cosines=[0.3, 0.4], max_words=320,
                model_paths={"ce_logits": "x/r1", "bi_cosines": "x/r2"})
    check = lambda **kw: encoder_problems({**good, **kw}, ["a", "b"], spec)
    assert check() == []
    for bad in (dict(sample_ids=["b", "a"]), dict(ce_logits=[0.1]), dict(bi_cosines=[0.3, float("nan")]),
                dict(max_words=100), dict(model_paths={"ce_logits": "x/r9", "bi_cosines": "x/r2"})):
        assert check(**bad), bad


def test_encoders_are_required_before_the_look(runner, monkeypatch):
    monkeypatch.setattr(runner, "integrity_problems", lambda scorer, ids: ["not scored"] if scorer == "encoders" else [])
    monkeypatch.setattr(runner, "load_labels", lambda *a: pytest.fail("labels were loaded"))
    with pytest.raises(SystemExit, match="encoders: not scored"):
        runner.analyse("c", [])


def test_encoder_order_is_restored_and_documents_are_cut(monkeypatch):
    import extract_encoders as enc
    length = lambda docs, claims, **kw: np.array([len(d.split()) for d in docs], float)
    monkeypatch.setattr(enc, "compute_cross_encoder_logits", length)
    monkeypatch.setattr(enc, "compute_bi_encoder_cosines", length)
    out = enc.score_encoders(["w " * 500, "w", "w w"], ["c"] * 3, dict.fromkeys(enc.MODELS))
    assert out["ce_logits"] == out["bi_cosines"] == [320.0, 1.0, 2.0]


def test_look_states():
    ev = lambda *n: [{"event": e} for e in n]
    assert look_state(ev("scoring_started", "failed_scores_set_aside"), False) == "none"  # integrity failure is not a look
    assert look_state(ev("look_started"), False) == "crashed"
    assert look_state(ev("look_started", "look_completed"), False) == "done"
    assert look_state([], True) == "done"


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """run_holdout with every output redirected to a temporary folder."""
    import run_holdout
    monkeypatch.setattr(run_holdout, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(run_holdout.extract_symmetric, "SCORES_DIR", str(tmp_path))
    return run_holdout


def test_valid_scores_cannot_be_rescored_and_failed_ones_are_kept(runner, monkeypatch):
    path, problems = runner.scores_path("nli"), []

    def fake_scorer(scorer):
        with open(path, "w") as f:
            f.write("new")

    monkeypatch.setattr(runner, "run_scorer", fake_scorer)
    monkeypatch.setattr(runner, "integrity_problems", lambda judge, ids: problems)
    with open(path, "w") as f:
        f.write("old")
    with pytest.raises(SystemExit, match="not allowed"):
        runner.extract("nli", "c", [])
    problems.append("non-finite logits")
    runner.extract("nli", "c", [])
    with open(path.replace(".json", ".failed.2.json")) as f:
        assert f.read() == "old"
    assert [e["event"] for e in runner.events()] == ["failed_scores_set_aside", "scoring_started", "scoring_finished"]
    runner.log("look_started", "c")
    with pytest.raises(SystemExit, match="LOCKED"):
        runner.extract("nli", "c", [])


def test_scores_changed_or_planted_after_scoring_are_rejected(runner, monkeypatch):
    monkeypatch.setattr(runner, "logit_problems", lambda *a: [])
    path = runner.scores_path("nli")
    with open(path, "w") as f:
        f.write("{}")
    assert "digest" in runner.integrity_problems("nli", [])[0]  # a file this runner never wrote
    runner.log("scoring_finished", "c", scorer="nli", sha256=runner.file_digest(path))
    assert runner.integrity_problems("nli", []) == []
    with open(path, "w") as f:
        f.write("{ }")
    assert "digest" in runner.integrity_problems("nli", [])[0]


def test_edited_text_cache_is_ignored_and_a_manifest_mismatch_locks(runner, tmp_path, monkeypatch):
    b = runner.build_holdout
    monkeypatch.setattr(b, "TEXT_FILE", str(tmp_path / "text.json"))
    monkeypatch.setattr(b, "MANIFEST", str(tmp_path / "manifest.json"))
    monkeypatch.setattr(b, "build", lambda: ({"items": 1}, {"samples": ["from source"]}))
    (tmp_path / "manifest.json").write_text('{"items": 1}')
    (tmp_path / "text.json").write_text('{"samples": ["tampered"]}')
    runner.prepare_text()
    assert b.read_json(b.TEXT_FILE) == {"samples": ["from source"]}
    (tmp_path / "manifest.json").write_text('{"items": 2}')
    with pytest.raises(SystemExit, match="LOCKED"):
        runner.prepare_text()


def test_failed_integrity_stops_before_labels_or_a_look(runner, monkeypatch):
    monkeypatch.setattr(runner, "integrity_problems", lambda judge, ids: ["non-finite logits"])
    monkeypatch.setattr(runner, "load_labels", lambda *a: pytest.fail("labels were loaded"))
    with pytest.raises(SystemExit, match="not a look"):
        runner.analyse("c", [])
    assert runner.events() == []


def test_protocol_settings_match_the_implementation():
    import inspect
    import run_holdout
    from meta_judge.scoring import MODELS
    from meta_judge.validity import token_window_chunks
    v, h = _json("configs", "validity_protocol.json"), _json("configs", "holdout_protocol.json")
    ip, ev, sig = v["input_policy"], v["evaluation"], inspect.signature(token_window_chunks).parameters
    assert (sig["max_tokens"].default, sig["overlap"].default) == (ip["max_tokens"], ip["chunk_overlap_tokens"])
    for judge, tier in run_holdout.JUDGE_TIERS.items():
        assert MODELS[judge] == (h["judges"][tier], h["judges"][tier + "_revision"])
    assert h["judges"]["condition"] == ip["primary_condition"]["ragtruth_dev"]
    assert run_holdout.CONDITION == h["judges"]["condition"] and ev["threshold_objective"] == "accuracy"
    import extract_encoders
    for feature, (model, revision) in extract_encoders.MODELS.items():
        assert (h["encoders"][feature], h["encoders"]["revisions"][feature]) == (model, revision)
    assert h["encoders"]["max_words"] == extract_encoders.MAX_WORDS
    b = h["analysis"]["budget"]
    assert b == ev["primary_budget"] and b in ev["budgets"]
    assert h["analysis"]["primary"] == [f"{ev['primary_router']}@{b}", "static:tier2_tuned"]
    # The original rule needs both comparators for a harm claim: the beta=1 ranking and the plug-in
    fam = [x[1] for k, x in h["analysis"]["secondary_holm_family"].items() if k.startswith("harm_weight")]
    assert fam == ["beta:sadr_beta1_ranking_matched", "beta:cascade_beta_matched"]


def test_text_loader_never_requests_a_label_column():
    import ragtruth_source
    assert not [c for c in ragtruth_source.TEXT_COLUMNS if "label" in c]
