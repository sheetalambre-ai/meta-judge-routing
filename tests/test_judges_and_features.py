import pytest
from unittest.mock import patch

from meta_judge.features import (
    FEATURE_GROUPS,
    build_feature_table,
    extract_lexical_features,
    select_feature_columns,
)
from meta_judge.judges import (
    JudgeOutput,
    OllamaJudge,
    chunk_document,
    make_versioned_key,
    resolve_nli_label_indices,
)


def test_resolve_nli_label_indices_prevents_swapped_polarity():
    # Exact label2id of MoritzLaurer/deberta-v3-base-mnli-fever-anli
    idx = resolve_nli_label_indices({"entailment": 0, "neutral": 1, "contradiction": 2})
    assert idx["entailment"] == 0
    assert idx["neutral"] == 1
    assert idx["contradiction"] == 2
    assert idx["entailment"] != idx["contradiction"]

    # Reverse ordering must also resolve correctly
    idx2 = resolve_nli_label_indices({"CONTRADICTION": 0, "NEUTRAL": 1, "ENTAILMENT": 2})
    assert idx2["entailment"] == 2
    assert idx2["contradiction"] == 0


def test_chunk_document_overlap():
    words = [f"w{i}" for i in range(600)]
    doc = " ".join(words)
    chunks = chunk_document(doc, max_words=280, stride=200)
    assert len(chunks) >= 3
    # Last word preserved
    assert "w599" in chunks[-1]
    # Overlap between chunk 0 and chunk 1
    assert "w250" in chunks[0] and "w250" in chunks[1]


def test_ollama_judge_raises_instead_of_silent_zero():
    j = OllamaJudge(url="http://127.0.0.1:9/api/generate", timeout=1)
    with patch("meta_judge.judges.requests.post", side_effect=ConnectionError("down")):
        with pytest.raises(RuntimeError, match="OllamaJudge request failed"):
            j.judge("doc", "claim")


def test_versioned_key_distinguishes_inputs():
    k1 = make_versioned_key("modelA", "doc", "claim", version="v2")
    k2 = make_versioned_key("modelB", "doc", "claim", version="v2")
    k3 = make_versioned_key("modelA", "doc", "claim", version="v3")
    assert len({k1, k2, k3}) == 3


def test_lexical_features_and_group_selection():
    doc = "Apple reported revenue of 100 billion dollars in 2024 in California."
    claim_bad = "Microsoft did not report revenue of 250 billion dollars in Texas."
    feats = extract_lexical_features(doc, claim_bad)
    assert feats["number_mismatch_rate"] == pytest.approx(1.0)
    assert feats["negation_in_claim"] == 1.0
    assert feats["negation_mismatch"] == 1.0
    assert feats["entity_mismatch_rate"] > 0.5

    out = JudgeOutput(
        prob_positive=0.7,
        logits=[1.0, -0.2, -1.0],
        pred=1,
        latency_ms=10.0,
        input_tokens=50,
        extra={"p_entail": 0.7, "p_neutral": 0.2, "p_contra": 0.1, "msp_unc": 0.3},
    )
    X, cols = build_feature_table([doc], [claim_bad], [out])
    assert X.shape == (1, len(cols))
    X_leg, cols_leg = select_feature_columns(X, cols, ["legacy_4"])
    assert len(cols_leg) == len(FEATURE_GROUPS["legacy_4"])
    assert X_leg.shape == (1, 4)
