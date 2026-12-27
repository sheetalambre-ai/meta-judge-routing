"""Regression tests for every critical bug audited in the legacy root codebase.

Also verifies historical result files from commit 775e4fa remain intact and unmodified.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "legacy", "prototype_v1")
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cache_utils
import data as legacy_data
import judges as legacy_judges
import metrics as legacy_metrics
import models as legacy_models
import plot as legacy_plot
import significance_test as legacy_sig
from ablation import AblationRouter


def test_legacy_nli_label_mapping_never_swaps_contradiction():
    # Exact config.label2id for MoritzLaurer/deberta-v3-base-mnli-fever-anli
    idx = legacy_judges.resolve_nli_label_indices({"entailment": 0, "neutral": 1, "contradiction": 2})
    assert idx["entailment"] == 0
    assert idx["neutral"] == 1
    assert idx["contradiction"] == 2
    assert idx["entailment"] != idx["contradiction"]

    # Reversed ordering also resolves dynamically
    idx_rev = legacy_judges.resolve_nli_label_indices({"CONTRADICTION": 0, "NEUTRAL": 1, "ENTAILMENT": 2})
    assert idx_rev["entailment"] == 2
    assert idx_rev["contradiction"] == 0

    with pytest.raises(ValueError, match="Could not resolve"):
        legacy_judges.resolve_nli_label_indices({"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2})


def test_legacy_llm_judge_raises_and_never_poisons_cache():
    with tempfile.TemporaryDirectory() as tmp:
        cache_file = os.path.join(tmp, "llm_cache.json")
        j = legacy_judges.LLMJudge(cache_path=cache_file, url="http://127.0.0.1:9/api/generate", timeout=1)

        # 1. Network error raises RuntimeError and leaves cache empty
        with patch("judges.requests.post", side_effect=ConnectionError("refused")):
            with pytest.raises(RuntimeError, match="LLMJudge request failed"):
                j.judge_cached("Q?", ["ctx"], "A")
        assert j.cache == {}

        # 2. Timeout raises RuntimeError and leaves cache empty
        with patch("judges.requests.post", side_effect=TimeoutError("timed out")):
            with pytest.raises(RuntimeError, match="LLMJudge request failed"):
                j.judge_cached("Q?", ["ctx"], "A")
        assert j.cache == {}

        # 3. Unparseable output raises RuntimeError and leaves cache empty
        bad_resp = MagicMock()
        bad_resp.raise_for_status.return_value = None
        bad_resp.json.return_value = {"response": "Maybe, I am unsure."}
        with patch("judges.requests.post", return_value=bad_resp):
            with pytest.raises(RuntimeError, match="unparseable response"):
                j.judge_cached("Q?", ["ctx"], "A")
        assert j.cache == {}

        # 4. Valid YES response caches 1 cleanly
        ok_resp = MagicMock()
        ok_resp.raise_for_status.return_value = None
        ok_resp.json.return_value = {"response": "YES"}
        with patch("judges.requests.post", return_value=ok_resp):
            assert j.judge_cached("Q?", ["ctx"], "A") == 1
        assert len(j.cache) == 1
        j.save()
        assert os.path.exists(cache_file)


def test_legacy_router_flushes_final_partial_batch():
    # 20 samples with BATCH_SIZE=16 must score ALL 20 samples (old code dropped last 4!)
    items = [
        {"question": f"q{i}", "answer": "yes", "context": [f"ctx {i}"]}
        for i in range(20)
    ]

    class FakeRAG:
        def forward(self, q):
            return {"ctx": [f"ctx for {q}"], "sims": np.array([0.9]), "ans": "yes", "ans_len": 3}

    class FakeSLM:
        def __init__(self):
            self.scored_count = 0

        def score_batch(self, qs, ctxs, anss):
            self.scored_count += len(qs)
            n = len(qs)
            # Alternating high/low entailment so ternary classes appear
            ent = np.array([0.85 if i % 2 == 0 else 0.15 for i in range(n)])
            unc = np.array([0.15 if i % 2 == 0 else 0.45 for i in range(n)])
            return ent, unc

    class FakeLLM:
        def judge_cached(self, q, ctx, ans):
            idx = int(q[1:])
            return 1 if idx % 3 != 0 else 0

    slm = FakeSLM()
    router = legacy_judges.Router(mode="sadr", cost_penalty=0.0, random_state=0)
    router.fit(items, FakeRAG(), slm, FakeLLM(), {}, {})
    assert slm.scored_count == 20
    assert router.cost_penalty == 0.0


def test_legacy_router_sadr_avoids_harmful_routing():
    # Construct synthetic training data directly on Router.model
    router = legacy_judges.Router(mode="sadr", cost_penalty=0.0, random_state=42)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(180, 4))
    # X[:, 0] > 0.6 -> rescue (2), X[:, 0] < -0.6 -> harm (0), middle -> tie (1)
    y = np.ones(180, dtype=int)
    y[X[:, 0] > 0.6] = 2
    y[X[:, 0] < -0.6] = 0
    router.model.fit(X, y)

    harm_feat = np.array([-2.0, 0.1, 0.5, 5.0])
    rescue_feat = np.array([2.0, 0.1, 0.5, 5.0])
    assert router.routing_score(rescue_feat) > 0.3
    assert router.routing_score(harm_feat) < -0.3
    assert router.route(rescue_feat, lam=0.0) is True
    assert router.route(harm_feat, lam=0.0) is False


def test_ablation_router_genuinely_drops_uncertainty_column():
    r_with = AblationRouter({"use_router": True, "use_unc": True})
    r_without = AblationRouter({"use_router": True, "use_unc": False})
    f_with = r_with.feat([0.9], 12, 0.8, 0.2)
    f_without = r_without.feat([0.9], 12, 0.8, 0.2)
    assert f_with.shape == (4,)
    assert f_without.shape == (3,)
    # Ensure exact columns retained: [entail, abs(entail-0.5), ans_len]
    assert np.allclose(f_without, [0.8, 0.3, 12.0])


def test_legacy_metrics_canonical_squad_normalization():
    assert legacy_metrics.GT_F1_THRESHOLD == pytest.approx(0.5)
    assert legacy_metrics.normalize("The quick, brown FOX!") == "quick brown fox"
    assert legacy_metrics.exact_match("A cat.", "cat") == 1
    assert legacy_metrics.f1_score("", "") == pytest.approx(1.0)
    assert legacy_metrics.f1_score("dog", "") == pytest.approx(0.0)
    assert legacy_metrics.is_answer_correct("the Eiffel Tower", "Eiffel Tower") == 1
    assert legacy_metrics.is_answer_correct("London", "Paris") == 0


def test_legacy_data_group_split_and_full_corpus():
    samples = []
    for g in range(10):
        for q_i in range(2):
            samples.append(
                legacy_data.format_sample(
                    q=f"Q_{g}_{q_i}",
                    a=f"A_{g}_{q_i}",
                    ctx_list=[f"Passage for group {g}"],
                    source="squad_v2",
                    group_id=f"grp_{g}",
                )
            )
    train, val, test, corpus = legacy_data.group_split_data(samples, seed=42)
    tr_g = {x["group_id"] for x in train}
    va_g = {x["group_id"] for x in val}
    te_g = {x["group_id"] for x in test}
    assert len(tr_g & va_g) == 0
    assert len(tr_g & te_g) == 0
    assert len(va_g & te_g) == 0
    # Full corpus MUST include val and test passages (fixes train-only starvation!)
    for item in val + test:
        for p in item["context"]:
            assert p in corpus


def test_legacy_significance_large_n_and_symmetry():
    # Large n would overflow math.comb(n, i) * 0.5**n in the old implementation
    n = 5000
    gt = np.ones(n, dtype=int)
    a = np.ones(n, dtype=int)
    b = np.zeros(n, dtype=int)
    _, p = legacy_sig.mcnemar_test(a, b, gt)
    assert 0.0 <= p < 1e-100

    # Symmetric centered bootstrap p-value
    p_a = np.array([1, 1, 0, 1, 0, 1] * 10)
    p_b = np.array([0, 1, 0, 0, 1, 0] * 10)
    d1, ci1, pv1 = legacy_sig.paired_bootstrap(p_a, p_b, gt[:60], n_samples=2000, seed=7)
    d2, ci2, pv2 = legacy_sig.paired_bootstrap(p_b, p_a, gt[:60], n_samples=2000, seed=7)
    assert d1 == pytest.approx(-d2)
    assert ci1[0] == pytest.approx(-ci2[1])
    assert pv1 == pytest.approx(pv2)
    assert len(legacy_sig.holm_bonferroni([0.01, 0.04])) == 2


def test_cache_utils_atomic_and_plot_module_safe():
    with tempfile.TemporaryDirectory() as tmp:
        cpath = os.path.join(tmp, "sub", "cache.json")
        cache_utils.save_cache({"k": "v", "num": 42}, cpath)
        assert cache_utils.load_cache(cpath) == {"k": "v", "num": 42}
        assert not os.path.exists(cpath + ".tmp")

        # plot.generate_tables must work without NameError
        sample_res = [
            {"method": "best_final", "lambda": 0.1, "accuracy": 0.7, "cost": 0.2, "recall": 80.0, "precision": 75.0, "gap": 0.05},
            {"method": "best_config", "lambda": 0.1, "accuracy": 0.7, "cost": 0.2, "recall": 80.0, "precision": 75.0, "gap": 0.05},
            {"method": "slm", "lambda": None, "accuracy": 0.6, "cost": 0.0, "recall": 0.0, "precision": 0.0, "gap": 0.15},
        ]
        tdir = os.path.join(tmp, "tables")
        legacy_plot.generate_tables(sample_res, output_dir=tdir)
        assert os.path.exists(os.path.join(tdir, "table_comparison.csv"))
        assert os.path.exists(os.path.join(tdir, "table_summary_best.csv"))


def test_models_openrouter_requires_key_and_canonical_key():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            legacy_models.LLMJudge()


def test_historical_result_artifacts_preserved():
    required = [
        "full_results.json",
        "table_failure_analysis.csv",
        "table_hard_cases.csv",
        "multiseed_significance_results.csv",
        "real_significance_results.csv",
        "clean_qualitative_cases.csv",
        "paper_final_cases.csv",
    ]
    for rel in required:
        path = os.path.join(_ROOT, rel)
        assert os.path.exists(path), f"Historical artifact missing: {rel}"

    with open(os.path.join(_ROOT, "full_results.json"), "r", encoding="utf-8") as f:
        hist = json.load(f)
    # Confirm exact historical best_final preserved untouched
    best = [r for r in hist if r["method"] == "best_final"][0]
    assert best["accuracy"] == pytest.approx(0.6775)
    assert best["cost"] == pytest.approx(0.1775)
