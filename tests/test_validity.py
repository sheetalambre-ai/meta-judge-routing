"""Regression tests for the validity fixes introduced after the 2026-12-26 audit."""

import numpy as np
import pytest

from meta_judge.validity import (
    aggregate_support, cluster_bootstrap_ci, leakage_report, passage_components,
    plugin_signed_advantage, routing_outcomes, split_claim_sentences,
    threshold_centred_uncertainty, token_window_chunks, top_k_mask,
)


class _WordTokenizer:
    """One token per whitespace word, with character offsets."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        offs, pos = [], 0
        for w in text.split():
            s = text.index(w, pos)
            offs.append((s, s + len(w)))
            pos = s + len(w)
        out = {"input_ids": list(range(len(offs)))}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


def test_chunks_cover_whole_document_and_fit_budget():
    doc = " ".join(f"w{i}" for i in range(1500))
    claim = " ".join(["c"] * 100)
    chunks = token_window_chunks(doc, claim, _WordTokenizer(), max_tokens=512, overlap=64)
    assert set(" ".join(chunks).split()) == set(doc.split())  # nothing dropped (v2 dropped words 321+)
    assert chunks[-1].endswith("w1499")
    assert all(len(c.split()) + 100 + 3 <= 512 for c in chunks)


def test_short_and_empty_documents_give_one_chunk():
    assert token_window_chunks("a b c", "x", _WordTokenizer()) == ["a b c"]
    assert token_window_chunks("", "x", _WordTokenizer()) == [""]


def test_sentence_split_and_fallback():
    assert split_claim_sentences("Paris is in France. It has 2.1 million people.") == [
        "Paris is in France.", "It has 2.1 million people."]
    assert split_claim_sentences("- First item\n- Second item") == ["First item", "Second item"]
    assert split_claim_sentences("42") == ["42"]


def test_aggregate_is_min_over_sentences_of_max_over_chunks():
    p, k = aggregate_support([0.1, 0.9, 0.3, 0.2], [0, 0, 1, 1])
    assert p == pytest.approx(0.3) and k == 2
    with pytest.raises(ValueError):
        aggregate_support([], [])


def test_shared_passage_is_detected_across_disjoint_group_ids():
    shared = " ".join(f"s{i}" for i in range(30))
    docs = [shared + " alpha", "prefix words " + shared, " ".join(f"z{i}" for i in range(30))]
    comp = passage_components(docs)
    assert comp[0] == comp[1] != comp[2]
    rep = leakage_report(docs, ["g0", "g1", "g2"])  # group ids look disjoint
    assert rep["items_sharing_passage_across_groups_frac"] == pytest.approx(2 / 3)
    # Same passage under ONE declared group is not leakage
    assert leakage_report(docs, ["g", "g", "h"])["items_sharing_passage_across_groups_frac"] == 0


def test_harm_monotonicity_in_beta_holds_for_random_probabilities():
    """The v2 '9/9 monotone' result needs no data: it holds for meaningless predictions."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), size=500)
    c1, c2 = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    harms = [routing_outcomes(p[:, 2] - b * p[:, 0] > 0, c1, c2)["harm"] for b in (0.5, 1, 1.5, 2, 3)]
    assert harms == sorted(harms, reverse=True) and harms[0] > harms[-1]


def test_top_k_matches_coverage_exactly():
    s = np.array([0.2, 0.9, 0.9, 0.1])
    assert top_k_mask(s, 2).tolist() == [False, True, True, False]
    assert top_k_mask(s, 0).sum() == 0 and top_k_mask(s, 9).sum() == 4


def test_uncertainty_peaks_at_decision_threshold():
    u = threshold_centred_uncertainty(np.array([-2.0, -1.0, 0.0]), threshold_logit=-1.0)
    assert int(np.argmax(u)) == 1


def test_plugin_supports_harm_weight_without_joint_model():
    q1, q2 = np.array([0.9, 0.2]), np.array([0.6, 0.8])
    # beta=1 reduces to q2 - q1
    assert plugin_signed_advantage(q1, q2, 1.0) == pytest.approx(q2 - q1)
    assert (plugin_signed_advantage(q1, q2, 3.0) < plugin_signed_advantage(q1, q2, 1.0)).all()


def test_cluster_bootstrap_is_wider_when_items_are_duplicated():
    rng = np.random.default_rng(1)
    base = rng.normal(0.1, 1.0, 60)
    d = np.repeat(base, 5)
    clustered = cluster_bootstrap_ci(d, np.repeat(np.arange(60), 5), n_boot=2000)
    naive = cluster_bootstrap_ci(d, np.arange(300), n_boot=2000)
    assert clustered["n_groups"] == 60
    assert (clustered["ci_high"] - clustered["ci_low"]) > 1.8 * (naive["ci_high"] - naive["ci_low"])


def test_routing_outcomes_accounting():
    c1, c2 = np.array([1, 0, 1, 0]), np.array([0, 1, 1, 0])
    r = routing_outcomes([True, True, False, True], c1, c2)
    assert (r["rescue"], r["harm"], r["n_escalated"]) == (1, 1, 3)
    assert r["accuracy"] == pytest.approx(c1.mean() + (r["rescue"] - r["harm"]) / 4)
