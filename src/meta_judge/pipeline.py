"""End-to-end reproducible experiment suite for SADR and all baselines.

Strictly zero-leakage protocol:
- Uses `StratifiedGroupKFold` so identical source passages never cross train/cal/test.
- Calibrates Tier-1/Tier-2 temperature & decision thresholds strictly on `cal` (never `test`).
- Fits all routers strictly on `train` (+ `cal` for temperature/conformal calibration).
- Evaluates out-of-fold predictions across uniform, token-weighted, and latency-weighted budgets.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from meta_judge.calibration import OptimalThresholdCalibrator, TemperatureScaler
from meta_judge.data import VerificationSample, make_group_kfold_splits
from meta_judge.features import (
    ALL_FEATURE_GROUPS,
    build_feature_table,
    select_feature_columns,
)
from meta_judge.judges import JudgeOutput
from meta_judge.metrics import (
    accuracy,
    balanced_accuracy,
    brier_score,
    compute_auac,
    compute_harm_avoidance_auac,
    compute_normalized_auac,
    compute_oracle_curve,
    compute_signed_advantage_auroc,
    cost_at_target_accuracy,
    evaluate_routing_curve,
    expected_calibration_error,
    peak_hybrid_gain,
    select_top_budget,
    summarize_judge_predictions,
)
from meta_judge.routers import (
    BaseRouter,
    CalibratedConfidenceRouter,
    CascadeRoutingRouter,
    ConformalCascadeRouter,
    EntropyRouter,
    JitkrittumDiff01Router,
    JitkrittumDiffProbRouter,
    OneSidedGBDTRouter,
    OneSidedRFRouter,
    RandomRouter,
    RawConfidenceRouter,
    SADRGBDTRouter,
    SADRLinearRouter,
    SADRNeuralEnsembleRouter,
)
from meta_judge.stats import (
    compare_methods_paired,
    holm_bonferroni,
    paired_bootstrap_ci,
)


BUDGETS: List[float] = [
    0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0
]


@dataclass
class ExtractedDataset:
    """In-memory view of a cached extracted benchmark."""

    name: str
    samples: List[VerificationSample]
    y_true: np.ndarray
    X_full: np.ndarray
    feature_cols: List[str]
    nli_outs: List[JudgeOutput]
    tier2_outs: List[JudgeOutput]
    tier2_name: str
    cost_tokens: np.ndarray
    cost_latency_ms: np.ndarray
    tier1_latency_ms: np.ndarray


def _dict_to_out(d: Dict[str, Any]) -> JudgeOutput:
    return JudgeOutput(
        prob_positive=float(d["prob_positive"]),
        logits=[float(x) for x in d["logits"]],
        pred=int(d["pred"]),
        latency_ms=float(d["latency_ms"]),
        input_tokens=int(d["input_tokens"]),
        extra={k: float(v) for k, v in d.get("extra", {}).items()},
    )


def _binary_logits_from_out(out: JudgeOutput) -> float:
    """Extract binary log-odds scalar `logit_pos - logit_neg` from 2- or 3-class judge output."""
    if len(out.logits) == 3:
        # Canonical order [entail, neutral, contra] -> log(p_ent / (1 - p_ent))
        p = float(np.clip(out.prob_positive, 1e-6, 1.0 - 1e-6))
        return float(np.log(p / (1.0 - p)))
    if len(out.logits) == 2:
        return float(out.logits[1] - out.logits[0])
    p = float(np.clip(out.prob_positive, 1e-6, 1.0 - 1e-6))
    return float(np.log(p / (1.0 - p)))


def load_extracted_dataset(
    cache_path: str,
    tier1_key: str = "nli",
    tier2_key: str = "minicheck",
) -> ExtractedDataset:
    """Load cached extraction JSON for a given (tier1, tier2) cascade."""
    with open(cache_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    samples_raw = raw["samples"]
    eval_claims = raw["eval_claims"]
    stages = raw["stages"]
    if tier1_key not in stages or tier2_key not in stages:
        raise KeyError(f"{cache_path} missing stage '{tier1_key}' or '{tier2_key}'. Has: {list(stages)}")

    t1_list = stages[tier1_key]
    t2_list = stages[tier2_key]
    ce_all = stages.get("ce_logits")
    bi_all = stages.get("bi_cosines")

    keep = [i for i in range(len(samples_raw)) if t1_list[i] is not None and t2_list[i] is not None]
    samples = [VerificationSample(**samples_raw[i]) for i in keep]
    docs = [s.document for s in samples]
    claims = [eval_claims[i] for i in keep]
    y_true = np.array([s.label for s in samples], dtype=int)

    t1_outs = [_dict_to_out(t1_list[i]) for i in keep]
    t2_outs = [_dict_to_out(t2_list[i]) for i in keep]
    ce = np.array([ce_all[i] for i in keep], dtype=np.float64) if ce_all is not None else None
    bi = np.array([bi_all[i] for i in keep], dtype=np.float64) if bi_all is not None else None
    cost_toks = np.array([max(1.0, float(o.input_tokens)) for o in t2_outs], dtype=np.float64)
    cost_lat = np.array([max(1.0, float(o.latency_ms)) for o in t2_outs], dtype=np.float64)
    t1_lat = np.array([max(0.1, float(o.latency_ms)) for o in t1_outs], dtype=np.float64)

    # Always build NLI-anchored feature table (works for NLI->MiniCheck, NLI->Qwen, MiniCheck->Qwen)
    nli_for_feats = t1_outs
    if tier1_key != "nli" and "nli" in stages:
        nli_for_feats = [_dict_to_out(stages["nli"][i]) for i in keep]

    X_full, cols = build_feature_table(
        documents=docs,
        claims=claims,
        nli_outputs=nli_for_feats,
        ce_logits=ce,
        bi_cosines=bi,
        tier2_costs=cost_toks,
    )

    return ExtractedDataset(
        name=raw["dataset"],
        samples=samples,
        y_true=y_true,
        X_full=X_full,
        feature_cols=cols,
        nli_outs=t1_outs,
        tier2_outs=t2_outs,
        tier2_name=tier2_key,
        cost_tokens=cost_toks,
        cost_latency_ms=cost_lat,
        tier1_latency_ms=t1_lat,
    )


def _calibrate_judge_fold(
    logits: np.ndarray,
    probs_raw: np.ndarray,
    y_true: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit temperature scaling & balanced-accuracy threshold strictly on `cal_idx`."""
    ts = TemperatureScaler().fit(logits[cal_idx], y_true[cal_idx])
    p_cal_split = ts.transform(logits[cal_idx])
    p_test = ts.transform(logits[test_idx])
    thr_cal = OptimalThresholdCalibrator(objective="balanced_accuracy").fit(p_cal_split, y_true[cal_idx])
    pred_test = thr_cal.predict(p_test)
    return p_test, pred_test, (pred_test == y_true[test_idx]).astype(int), ts.temperature, thr_cal.threshold


def build_default_routers(seed: int = 42) -> List[Tuple[str, Tuple[str, ...], Callable[[], BaseRouter]]]:
    """Standard benchmark suite of 13 routing strategies (plus tier1/tier2/oracle)."""
    return [
        ("random", ALL_FEATURE_GROUPS, lambda: RandomRouter(seed=seed)),
        ("raw_confidence", ALL_FEATURE_GROUPS, lambda: RawConfidenceRouter()),
        ("entropy", ALL_FEATURE_GROUPS, lambda: EntropyRouter()),
        ("calibrated_confidence", ALL_FEATURE_GROUPS, lambda: CalibratedConfidenceRouter()),
        ("conformal_cascade", ALL_FEATURE_GROUPS, lambda: ConformalCascadeRouter(alpha=0.1)),
        ("legacy_rf_onesided", ("legacy_4",), lambda: OneSidedRFRouter(seed=seed)),
        ("onesided_gbdt", ALL_FEATURE_GROUPS, lambda: OneSidedGBDTRouter(cost_aware=True, seed=seed)),
        ("jitkrittum_diff01", ALL_FEATURE_GROUPS, lambda: JitkrittumDiff01Router(backbone="lgbm", cost_aware=True, seed=seed)),
        ("jitkrittum_diffprob", ALL_FEATURE_GROUPS, lambda: JitkrittumDiffProbRouter(cost_aware=True, seed=seed)),
        ("cascade_routing", ALL_FEATURE_GROUPS, lambda: CascadeRoutingRouter(cost_aware=True, seed=seed)),
        ("sadr_linear", ALL_FEATURE_GROUPS, lambda: SADRLinearRouter(c=0.5, cost_aware=True, seed=seed)),
        ("sadr_gbdt", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        (
            "sadr_neural_ens",
            ALL_FEATURE_GROUPS,
            lambda: SADRNeuralEnsembleRouter(
                n_members=5, hidden_dim=64, dropout=0.25, epochs=80, brier_weight=0.5,
                epistemic_gamma=0.0, cost_aware=True, seed=seed
            ),
        ),
    ]


def compute_single_judge_audit(
    datasets: Sequence[ExtractedDataset],
    n_splits: int = 5,
    cal_frac: float = 0.25,
    seed: int = 42,
    cascade_label: str = "nli->minicheck",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit raw/legacy-buggy/calibrated single judges + complementarity matrix."""
    rows: List[Dict[str, Any]] = []
    reliability_data: Dict[str, Any] = {}

    for ds in datasets:
        n = len(ds.y_true)
        y = ds.y_true
        t1_logits = np.array([_binary_logits_from_out(o) for o in ds.nli_outs])
        t1_raw = np.array([o.prob_positive for o in ds.nli_outs])
        t2_logits = np.array([_binary_logits_from_out(o) for o in ds.tier2_outs])
        t2_raw = np.array([o.prob_positive for o in ds.tier2_outs])

        # Out-of-fold calibrated Tier-1 and Tier-2 probabilities/predictions
        folds = make_group_kfold_splits(ds.samples, n_splits=n_splits, cal_frac=cal_frac, seed=seed)
        t1_cal_p = np.zeros(n)
        t1_cal_pred = np.zeros(n, dtype=int)
        t2_cal_p = np.zeros(n)
        t2_cal_pred = np.zeros(n, dtype=int)
        thrs1: List[float] = []
        thrs2: List[float] = []
        temps1: List[float] = []
        temps2: List[float] = []
        for f in folds:
            p1, pr1, _, tmp1, th1 = _calibrate_judge_fold(t1_logits, t1_raw, y, f["cal"], f["test"])
            p2, pr2, _, tmp2, th2 = _calibrate_judge_fold(t2_logits, t2_raw, y, f["cal"], f["test"])
            t1_cal_p[f["test"]] = p1
            t1_cal_pred[f["test"]] = pr1
            t2_cal_p[f["test"]] = p2
            t2_cal_pred[f["test"]] = pr2
            temps1.append(tmp1); thrs1.append(th1)
            temps2.append(tmp2); thrs2.append(th2)

        reliability_data[f"{cascade_label}:{ds.name}"] = {
            "y_true": y.tolist(),
            "t1_raw": t1_raw.tolist(),
            "t1_cal": t1_cal_p.tolist(),
            "t2_raw": t2_raw.tolist(),
            "t2_cal": t2_cal_p.tolist(),
        }

        # 1. Legacy buggy NLI (read p_contra as entailment!)
        if "p_contra" in ds.nli_outs[0].extra:
            p_buggy = np.array([o.extra["p_contra"] for o in ds.nli_outs])
            m_bug = summarize_judge_predictions(y, p_buggy, threshold=0.5)
            rows.append({
                "cascade": cascade_label, "dataset": ds.name, "n": n,
                "judge": "legacy_buggy_nli_pcontra", **m_bug,
                "mean_ms": float(np.mean(ds.tier1_latency_ms)),
            })

        # 2. Fixed Raw & Calibrated Tier-1
        m_t1r = summarize_judge_predictions(y, t1_raw, threshold=0.5)
        rows.append({
            "cascade": cascade_label, "dataset": ds.name, "n": n,
            "judge": "tier1_raw", **m_t1r,
            "mean_ms": float(np.mean(ds.tier1_latency_ms)),
        })
        m_t1c = summarize_judge_predictions(y, t1_cal_p, threshold=float(np.mean(thrs1)))
        m_t1c["accuracy"] = accuracy(y, t1_cal_pred)
        m_t1c["balanced_accuracy"] = balanced_accuracy(y, t1_cal_pred)
        from meta_judge.metrics import f1_binary
        m_t1c["f1"] = f1_binary(y, t1_cal_pred)
        m_t1c["pos_rate_pred"] = float(np.mean(t1_cal_pred))
        m_t1c["mean_temp"] = float(np.mean(temps1))
        rows.append({
            "cascade": cascade_label, "dataset": ds.name, "n": n,
            "judge": "tier1_calibrated", **m_t1c,
            "mean_ms": float(np.mean(ds.tier1_latency_ms)),
        })

        # 3. Raw & Calibrated Tier-2
        m_t2r = summarize_judge_predictions(y, t2_raw, threshold=0.5)
        rows.append({
            "cascade": cascade_label, "dataset": ds.name, "n": n,
            "judge": f"tier2_{ds.tier2_name}_raw", **m_t2r,
            "mean_ms": float(np.mean(ds.cost_latency_ms)),
        })
        m_t2c = summarize_judge_predictions(y, t2_cal_p, threshold=float(np.mean(thrs2)))
        m_t2c["accuracy"] = accuracy(y, t2_cal_pred)
        m_t2c["balanced_accuracy"] = balanced_accuracy(y, t2_cal_pred)
        m_t2c["f1"] = f1_binary(y, t2_cal_pred)
        m_t2c["pos_rate_pred"] = float(np.mean(t2_cal_pred))
        m_t2c["mean_temp"] = float(np.mean(temps2))
        rows.append({
            "cascade": cascade_label, "dataset": ds.name, "n": n,
            "judge": f"tier2_{ds.tier2_name}_calibrated", **m_t2c,
            "mean_ms": float(np.mean(ds.cost_latency_ms)),
        })

        # 4. Complementarity stats (using calibrated OOF Tier-1 and Tier-2 decisions)
        c1 = (t1_cal_pred == y).astype(int)
        c2 = (t2_cal_pred == y).astype(int)
        rows.append({
            "cascade": cascade_label, "dataset": ds.name, "n": n,
            "judge": "complementarity",
            "both_right": float(np.mean((c1 == 1) & (c2 == 1))),
            "both_wrong": float(np.mean((c1 == 0) & (c2 == 0))),
            "rescue_rate": float(np.mean((c1 == 0) & (c2 == 1))),
            "harm_rate": float(np.mean((c1 == 1) & (c2 == 0))),
            "joint_oracle_acc": float(np.mean(np.maximum(c1, c2))),
            "speedup_ratio": float(np.mean(ds.cost_latency_ms) / (np.mean(ds.tier1_latency_ms) + 1e-6)),
        })

    return pd.DataFrame(rows), reliability_data


def run_oof_benchmark(
    ds: ExtractedDataset,
    routers: Optional[List[Tuple[str, Tuple[str, ...], Callable[[], BaseRouter]]]] = None,
    n_splits: int = 5,
    cal_frac: float = 0.25,
    seed: int = 42,
    budgets: Sequence[float] = BUDGETS,
    cascade_label: str = "nli->minicheck",
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Run leak-free StratifiedGroupKFold OOF evaluation for all routers."""
    if routers is None:
        routers = build_default_routers(seed=seed)

    n = len(ds.y_true)
    y = ds.y_true
    t1_logits = np.array([_binary_logits_from_out(o) for o in ds.nli_outs])
    t1_raw = np.array([o.prob_positive for o in ds.nli_outs])
    t2_logits = np.array([_binary_logits_from_out(o) for o in ds.tier2_outs])
    t2_raw = np.array([o.prob_positive for o in ds.tier2_outs])

    folds = make_group_kfold_splits(ds.samples, n_splits=n_splits, cal_frac=cal_frac, seed=seed)

    # Precompute fold-calibrated Tier-1 and Tier-2 correctness (strictly leak-free!)
    oof_t1_p = np.zeros(n)
    oof_t1_pred = np.zeros(n, dtype=int)
    oof_t1_c = np.zeros(n, dtype=int)
    oof_t2_p = np.zeros(n)
    oof_t2_pred = np.zeros(n, dtype=int)
    oof_t2_c = np.zeros(n, dtype=int)

    fold_t1_c_all: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    fold_t2_c_all: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for f in folds:
        tr, ca, te = f["train"], f["cal"], f["test"]
        # Calibrate Tier-1 and Tier-2 strictly on cal split; apply frozen params to train/cal/test
        ts1 = TemperatureScaler().fit(t1_logits[ca], y[ca])
        th1 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts1.transform(t1_logits[ca]), y[ca])
        ts2 = TemperatureScaler().fit(t2_logits[ca], y[ca])
        th2 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts2.transform(t2_logits[ca]), y[ca])

        p1_tr, p1_ca, p1_te = ts1.transform(t1_logits[tr]), ts1.transform(t1_logits[ca]), ts1.transform(t1_logits[te])
        p2_tr, p2_ca, p2_te = ts2.transform(t2_logits[tr]), ts2.transform(t2_logits[ca]), ts2.transform(t2_logits[te])

        pr1_tr, pr1_ca, pr1_te = th1.predict(p1_tr), th1.predict(p1_ca), th1.predict(p1_te)
        pr2_tr, pr2_ca, pr2_te = th2.predict(p2_tr), th2.predict(p2_ca), th2.predict(p2_te)

        c1_tr, c1_ca, c1_te = (pr1_tr == y[tr]).astype(int), (pr1_ca == y[ca]).astype(int), (pr1_te == y[te]).astype(int)
        c2_tr, c2_ca, c2_te = (pr2_tr == y[tr]).astype(int), (pr2_ca == y[ca]).astype(int), (pr2_te == y[te]).astype(int)

        oof_t1_p[te] = p1_te
        oof_t1_pred[te] = pr1_te
        oof_t1_c[te] = c1_te
        oof_t2_p[te] = p2_te
        oof_t2_pred[te] = pr2_te
        oof_t2_c[te] = c2_te

        fold_t1_c_all.append((p1_tr, p1_ca, c1_tr, c1_ca))
        fold_t2_c_all.append((p2_tr, p2_ca, c2_tr, c2_ca))

    acc_j1 = float(np.mean(oof_t1_c))
    acc_j2 = float(np.mean(oof_t2_c))
    acc_oracle = float(np.mean(np.maximum(oof_t1_c, oof_t2_c)))

    oof_scores: Dict[str, np.ndarray] = {}
    for r_name, groups, factory in routers:
        if r_name == "random":
            continue
        X_sub, _ = select_feature_columns(ds.X_full, ds.feature_cols, groups)
        scores_all = np.zeros(n, dtype=np.float64)
        for fi, f in enumerate(folds):
            tr, ca, te = f["train"], f["cal"], f["test"]
            _, _, c1_tr, c1_ca = fold_t1_c_all[fi]
            _, _, c2_tr, c2_ca = fold_t2_c_all[fi]
            router = factory()
            # Pass raw uncalibrated Tier-1 probabilities so RawConfidence/Entropy vs
            # CalibratedConfidence/ConformalCascade is a true uncalibrated-vs-calibrated test.
            router.fit(
                X_sub[tr], c1_tr, c2_tr,
                j1_prob_train=t1_raw[tr], j2_prob_train=t2_raw[tr],
                y_true_train=y[tr], cost_train=ds.cost_tokens[tr],
                X_cal=X_sub[ca], j1_correct_cal=c1_ca, j2_correct_cal=c2_ca,
                j1_prob_cal=t1_raw[ca], j1_logits_cal=t1_logits[ca], y_true_cal=y[ca],
            )
            scores_all[te] = router.score(
                X_sub[te], j1_prob=t1_raw[te], j1_logits=t1_logits[te], cost_vec=ds.cost_tokens[te]
            )
        oof_scores[r_name] = scores_all

    # Evaluate curves on unified OOF arrays
    summary_rows: List[Dict[str, Any]] = []
    curves_out: Dict[str, Any] = {
        "cascade": cascade_label,
        "dataset": ds.name,
        "n": n,
        "acc_j1": acc_j1,
        "acc_j2": acc_j2,
        "acc_oracle": acc_oracle,
        "methods": {},
    }

    # Joint oracle curve
    oracle_rows = compute_oracle_curve(oof_t1_c, oof_t2_c, budgets, cost_vec=ds.cost_tokens)
    oracle_lat_rows = compute_oracle_curve(oof_t1_c, oof_t2_c, budgets, cost_vec=ds.cost_latency_ms)
    curves_out["methods"]["joint_oracle"] = oracle_rows
    summary_rows.append({
        "cascade": cascade_label, "dataset": ds.name, "method": "joint_oracle", "n": n,
        "auac_token": compute_auac([r["norm_cost"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows]),
        "auac_latency": compute_auac([r["norm_cost"] for r in oracle_lat_rows], [r["accuracy"] for r in oracle_lat_rows]),
        "norm_auac": 1.0,
        "auac_uniform": compute_auac([r["frac_routed"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows]),
        "acc_at_20": float(np.interp(0.20, [r["norm_cost"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows])),
        "acc_at_30": float(np.interp(0.30, [r["norm_cost"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows])),
        "acc_at_50": float(np.interp(0.50, [r["norm_cost"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows])),
        "peak_acc": acc_oracle,
        "peak_gain": acc_oracle - max(acc_j1, acc_j2),
        "rescue_rate_at_30": float(np.mean((oof_t1_c == 0) & (oof_t2_c == 1))),
        "harm_rate_at_30": 0.0,
        "disagreement_auroc": 1.0,
        "harm_avoidance_auac": compute_harm_avoidance_auac(
            (oof_t2_c - oof_t1_c) / np.maximum(ds.cost_tokens, 1e-6), oof_t1_c, oof_t2_c, budgets, ds.cost_tokens
        ),
        "cost_at_95pct_t2": cost_at_target_accuracy([r["norm_cost"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows], 0.95 * acc_j2),
        "cost_at_100pct_t2": cost_at_target_accuracy([r["norm_cost"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows], acc_j2),
        "avg_latency_ms_at_30": float(np.mean(ds.tier1_latency_ms)),
    })

    # Random averaged over 20 seeds
    rand_accs_tok = np.zeros(len(budgets))
    rand_costs_tok = np.zeros(len(budgets))
    rand_accs_lat = np.zeros(len(budgets))
    rand_costs_lat = np.zeros(len(budgets))
    rand_harm_30 = 0.0
    rand_rescue_30 = 0.0
    for rs in range(20):
        rng = np.random.default_rng(seed + 1000 + rs)
        r_scores = rng.random(n)
        rr = evaluate_routing_curve(r_scores, oof_t1_c, oof_t2_c, budgets, cost_vec=ds.cost_tokens)
        rl = evaluate_routing_curve(r_scores, oof_t1_c, oof_t2_c, budgets, cost_vec=ds.cost_latency_ms)
        rand_accs_tok += np.array([r["accuracy"] for r in rr]) / 20.0
        rand_costs_tok += np.array([r["norm_cost"] for r in rr]) / 20.0
        rand_accs_lat += np.array([r["accuracy"] for r in rl]) / 20.0
        rand_costs_lat += np.array([r["norm_cost"] for r in rl]) / 20.0
        u30 = select_top_budget(r_scores, ds.cost_tokens, 0.30)
        n_u30 = max(1, int(np.sum(u30)))
        rand_harm_30 += float(np.sum(u30 & (oof_t1_c == 1) & (oof_t2_c == 0)) / n_u30) / 20.0
        rand_rescue_30 += float(np.sum(u30 & (oof_t1_c == 0) & (oof_t2_c == 1)) / n_u30) / 20.0

    curves_out["methods"]["random"] = [
        {"budget": float(b), "norm_cost": float(c), "accuracy": float(a)}
        for b, c, a in zip(budgets, rand_costs_tok, rand_accs_tok)
    ]
    summary_rows.append({
        "cascade": cascade_label, "dataset": ds.name, "method": "random", "n": n,
        "auac_token": compute_auac(rand_costs_tok, rand_accs_tok),
        "auac_latency": compute_auac(rand_costs_lat, rand_accs_lat),
        "norm_auac": compute_normalized_auac(rand_costs_tok, rand_accs_tok, acc_j1, acc_oracle),
        "auac_uniform": compute_auac(budgets, rand_accs_tok),
        "acc_at_20": float(np.interp(0.20, rand_costs_tok, rand_accs_tok)),
        "acc_at_30": float(np.interp(0.30, rand_costs_tok, rand_accs_tok)),
        "acc_at_50": float(np.interp(0.50, rand_costs_tok, rand_accs_tok)),
        "peak_acc": float(np.max(rand_accs_tok)),
        "peak_gain": peak_hybrid_gain(rand_accs_tok, acc_j1, acc_j2),
        "rescue_rate_at_30": float(rand_rescue_30),
        "harm_rate_at_30": float(rand_harm_30),
        "disagreement_auroc": 0.5,
        "harm_avoidance_auac": float("nan"),
        "cost_at_95pct_t2": cost_at_target_accuracy(rand_costs_tok, rand_accs_tok, 0.95 * acc_j2),
        "cost_at_100pct_t2": cost_at_target_accuracy(rand_costs_tok, rand_accs_tok, acc_j2),
        "avg_latency_ms_at_30": float(np.mean(ds.tier1_latency_ms) + 0.30 * np.mean(ds.cost_latency_ms)),
    })

    for m_name, sc in oof_scores.items():
        tok_rows = evaluate_routing_curve(
            sc, oof_t1_c, oof_t2_c, budgets, cost_vec=ds.cost_tokens,
            y_true=y, j1_pred=oof_t1_pred, j2_pred=oof_t2_pred,
        )
        lat_rows = evaluate_routing_curve(
            sc, oof_t1_c, oof_t2_c, budgets, cost_vec=ds.cost_latency_ms,
        )
        uni_rows = evaluate_routing_curve(sc, oof_t1_c, oof_t2_c, budgets, cost_vec=None)
        xs = [r["norm_cost"] for r in tok_rows]
        ys = [r["accuracy"] for r in tok_rows]
        curves_out["methods"][m_name] = tok_rows

        u30 = select_top_budget(sc, ds.cost_tokens, 0.30)
        n_u30 = max(1, int(np.sum(u30)))
        harm_r30 = float(np.sum(u30 & (oof_t1_c == 1) & (oof_t2_c == 0)) / n_u30)
        rescue_r30 = float(np.sum(u30 & (oof_t1_c == 0) & (oof_t2_c == 1)) / n_u30)
        lat_30 = float(np.mean(ds.tier1_latency_ms + np.where(u30, ds.cost_latency_ms, 0.0)))

        summary_rows.append({
            "cascade": cascade_label, "dataset": ds.name, "method": m_name, "n": n,
            "auac_token": compute_auac(xs, ys),
            "auac_latency": compute_auac([r["norm_cost"] for r in lat_rows], [r["accuracy"] for r in lat_rows]),
            "norm_auac": compute_normalized_auac(xs, ys, acc_j1, acc_oracle),
            "auac_uniform": compute_auac([r["frac_routed"] for r in uni_rows], [r["accuracy"] for r in uni_rows]),
            "acc_at_20": float(np.interp(0.20, xs, ys)),
            "acc_at_30": float(np.interp(0.30, xs, ys)),
            "acc_at_50": float(np.interp(0.50, xs, ys)),
            "peak_acc": float(np.max(ys)),
            "peak_gain": peak_hybrid_gain(ys, acc_j1, acc_j2),
            "rescue_rate_at_30": rescue_r30,
            "harm_rate_at_30": harm_r30,
            "disagreement_auroc": compute_signed_advantage_auroc(sc, oof_t1_c, oof_t2_c),
            "harm_avoidance_auac": compute_harm_avoidance_auac(sc, oof_t1_c, oof_t2_c, budgets, ds.cost_tokens),
            "cost_at_95pct_t2": cost_at_target_accuracy(xs, ys, 0.95 * acc_j2),
            "cost_at_100pct_t2": cost_at_target_accuracy(xs, ys, acc_j2),
            "avg_latency_ms_at_30": lat_30,
        })

    # Static endpoints for reference
    for label, acc_v, cost_v, lat_v in [
        ("tier1_only", acc_j1, 0.0, float(np.mean(ds.tier1_latency_ms))),
        ("tier2_only", acc_j2, 1.0, float(np.mean(ds.cost_latency_ms))),
    ]:
        summary_rows.append({
            "cascade": cascade_label, "dataset": ds.name, "method": label, "n": n,
            "auac_token": acc_v, "auac_latency": acc_v, "norm_auac": 0.0 if label == "tier1_only" else compute_normalized_auac([0, 1], [acc_v, acc_v], acc_j1, acc_oracle),
            "auac_uniform": acc_v, "acc_at_20": acc_v, "acc_at_30": acc_v, "acc_at_50": acc_v,
            "peak_acc": acc_v, "peak_gain": acc_v - max(acc_j1, acc_j2),
            "rescue_rate_at_30": float(np.mean((oof_t1_c == 0) & (oof_t2_c == 1))) if label == "tier2_only" else 0.0,
            "harm_rate_at_30": float(np.mean((oof_t1_c == 1) & (oof_t2_c == 0))) if label == "tier2_only" else 0.0,
            "disagreement_auroc": float("nan"), "harm_avoidance_auac": float("nan"),
            "cost_at_95pct_t2": cost_v, "cost_at_100pct_t2": cost_v, "avg_latency_ms_at_30": lat_v,
        })

    oof_bundle = {
        "y_true": y,
        "t1_raw": t1_raw,
        "t2_raw": t2_raw,
        "oof_t1_pred": oof_t1_pred,
        "oof_t2_pred": oof_t2_pred,
        "oof_t1_c": oof_t1_c,
        "oof_t2_c": oof_t2_c,
        "oof_t1_p": oof_t1_p,
        "oof_t2_p": oof_t2_p,
        "oof_scores": oof_scores,
        "cost_tokens": ds.cost_tokens,
        "cost_latency_ms": ds.cost_latency_ms,
        "tier1_latency_ms": ds.tier1_latency_ms,
    }
    return pd.DataFrame(summary_rows), curves_out, oof_bundle


def run_significance_suite(
    summary_df: pd.DataFrame,
    oof_bundles: Dict[str, Dict[str, Any]],
    cascade_label: str = "nli->minicheck",
    budgets_eval: Sequence[float] = (0.20, 0.30, 0.50),
    n_boot: int = 10000,
    n_perm: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired McNemar, Bootstrap, Permutation + Holm-Bonferroni vs strongest SADR router."""
    rows: List[Dict[str, Any]] = []
    sadr_candidates = ["sadr_linear", "sadr_gbdt", "sadr_neural_ens"]
    baselines = [
        "tier1_only", "tier2_only", "calibrated_confidence", "conformal_cascade",
        "legacy_rf_onesided", "onesided_gbdt", "jitkrittum_diff01",
        "jitkrittum_diffprob", "cascade_routing",
    ]

    for key, bundle in oof_bundles.items():
        if not key.startswith(cascade_label + ":"):
            continue
        ds_name = key.split(":", 1)[1]
        sub = summary_df[(summary_df["cascade"] == cascade_label) & (summary_df["dataset"] == ds_name)]
        sadr_sub = sub[sub["method"].isin(sadr_candidates)]
        if len(sadr_sub) == 0:
            continue
        best_sadr = str(sadr_sub.sort_values("auac_token", ascending=False).iloc[0]["method"])

        c1 = bundle["oof_t1_c"]
        c2 = bundle["oof_t2_c"]
        cost = bundle["cost_tokens"]
        s_a = bundle["oof_scores"][best_sadr]

        for b in budgets_eval:
            u_a = select_top_budget(s_a, cost, b)
            corr_a = np.where(u_a, c2, c1)
            raw_ps = []
            temp_rows = []
            for bl in baselines:
                if bl == "tier1_only":
                    corr_b = c1
                elif bl == "tier2_only":
                    corr_b = c2
                else:
                    u_b = select_top_budget(bundle["oof_scores"][bl], cost, b)
                    corr_b = np.where(u_b, c2, c1)
                res = compare_methods_paired(corr_a, corr_b, n_boot=n_boot, n_perm=n_perm, seed=seed)
                raw_ps.append(res["mcnemar_p"])
                temp_rows.append({
                    "cascade": cascade_label,
                    "dataset": ds_name,
                    "budget": float(b),
                    "sadr_model": best_sadr,
                    "baseline": bl,
                    **res,
                })
            adj_ps = holm_bonferroni(raw_ps)
            for tr_row, ap in zip(temp_rows, adj_ps):
                tr_row["mcnemar_p_holm"] = ap
                rows.append(tr_row)
    return pd.DataFrame(rows)


def run_ablation_suite(
    datasets: Sequence[ExtractedDataset],
    n_splits: int = 5,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """4 targeted ablations: (A) Signed vs One-Sided, (B) Cost-aware, (C) Features, (D) Neural Ens."""
    rows: List[Dict[str, Any]] = []
    specs: List[Tuple[str, str, Tuple[str, ...], Callable[[], BaseRouter]]] = [
        # A. Signed vs One-Sided vs Faithful Prior-Art Deferral (identical feature groups)
        ("A_signed_vs_onesided", "onesided_gbdt", ALL_FEATURE_GROUPS, lambda: OneSidedGBDTRouter(cost_aware=True, seed=seed)),
        ("A_signed_vs_onesided", "jitkrittum_diff01_uni", ALL_FEATURE_GROUPS, lambda: JitkrittumDiff01Router(backbone="lgbm", cost_aware=False, seed=seed)),
        ("A_signed_vs_onesided", "jitkrittum_diff01_cost", ALL_FEATURE_GROUPS, lambda: JitkrittumDiff01Router(backbone="lgbm", cost_aware=True, seed=seed)),
        ("A_signed_vs_onesided", "jitkrittum_diffprob", ALL_FEATURE_GROUPS, lambda: JitkrittumDiffProbRouter(cost_aware=True, seed=seed)),
        ("A_signed_vs_onesided", "cascade_routing", ALL_FEATURE_GROUPS, lambda: CascadeRoutingRouter(cost_aware=True, seed=seed)),
        ("A_signed_vs_onesided", "sadr_gbdt", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("A_signed_vs_onesided", "onesided_rf", ALL_FEATURE_GROUPS, lambda: OneSidedRFRouter(seed=seed)),
        ("A_signed_vs_onesided", "sadr_linear", ALL_FEATURE_GROUPS, lambda: SADRLinearRouter(c=0.5, cost_aware=True, seed=seed)),
        ("A_signed_vs_onesided", "sadr_neural_ens", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, brier_weight=0.5, cost_aware=True, seed=seed)),
        # E. Asymmetric Harm Aversion beta (test-time knob on SADR without retraining)
        ("E_harm_aversion_beta", "sadr_gbdt_beta_0.5", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(harm_weight=0.5, cost_aware=True, seed=seed)),
        ("E_harm_aversion_beta", "sadr_gbdt_beta_1.0", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(harm_weight=1.0, cost_aware=True, seed=seed)),
        ("E_harm_aversion_beta", "sadr_gbdt_beta_1.5", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(harm_weight=1.5, cost_aware=True, seed=seed)),
        ("E_harm_aversion_beta", "sadr_gbdt_beta_2.0", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(harm_weight=2.0, cost_aware=True, seed=seed)),
        ("E_harm_aversion_beta", "sadr_gbdt_beta_3.0", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(harm_weight=3.0, cost_aware=True, seed=seed)),
        # B. Cost-aware vs uniform scoring
        ("B_cost_normalization", "sadr_gbdt_uniform", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(cost_aware=False, seed=seed)),
        ("B_cost_normalization", "sadr_gbdt_cost_norm", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("B_cost_normalization", "sadr_linear_uniform", ALL_FEATURE_GROUPS, lambda: SADRLinearRouter(c=0.5, cost_aware=False, seed=seed)),
        ("B_cost_normalization", "sadr_linear_cost_norm", ALL_FEATURE_GROUPS, lambda: SADRLinearRouter(c=0.5, cost_aware=True, seed=seed)),
        # C. Feature group ablation (fixed SADRGBDTRouter)
        ("C_feature_groups", "legacy_4", ("legacy_4",), lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("C_feature_groups", "nli_core", ("nli_core",), lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("C_feature_groups", "nli_core+lexical", ("nli_core", "lexical_structural"), lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("C_feature_groups", "nli_core+cross_family", ("nli_core", "cross_family"), lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("C_feature_groups", "all_features", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        # D. Neural Ensemble design choices
        ("D_neural_ensemble", "mlp_single_M1", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=1, brier_weight=0.5, cost_aware=True, seed=seed)),
        ("D_neural_ensemble", "mlp_ens_M5_ce_only", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, brier_weight=0.0, cost_aware=True, seed=seed)),
        ("D_neural_ensemble", "mlp_ens_M5_brier_g0", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, brier_weight=0.5, epistemic_gamma=0.0, cost_aware=True, seed=seed)),
        ("D_neural_ensemble", "mlp_ens_M5_brier_g+0.5", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, brier_weight=0.5, epistemic_gamma=0.5, cost_aware=True, seed=seed)),
        ("D_neural_ensemble", "mlp_ens_M5_brier_g-0.5", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, brier_weight=0.5, epistemic_gamma=-0.5, cost_aware=True, seed=seed)),
    ]

    for ds in datasets:
        r_list = [(f"{ab}::{vn}", grps, fac) for ab, vn, grps, fac in specs]
        df_ds, _, _ = run_oof_benchmark(ds, routers=r_list, n_splits=n_splits, cal_frac=cal_frac, seed=seed)
        for _, r in df_ds.iterrows():
            if "::" not in r["method"]:
                continue
            ab, vn = r["method"].split("::", 1)
            rows.append({
                "dataset": ds.name,
                "ablation": ab,
                "variant": vn,
                "auac_token": r["auac_token"],
                "norm_auac": r["norm_auac"],
                "auac_uniform": r["auac_uniform"],
                "acc_at_30": r["acc_at_30"],
                "harm_rate_at_30": r["harm_rate_at_30"],
                "disagreement_auroc": r["disagreement_auroc"],
                "peak_gain": r["peak_gain"],
            })
    return pd.DataFrame(rows)


def run_ood_transfer_matrix(
    datasets_by_name: Dict[str, ExtractedDataset],
    source_names: Sequence[str] = ("halueval_qa", "ragtruth", "halubench_ood"),
    seed: int = 42,
) -> pd.DataFrame:
    """Zero-shot cross-dataset AND HaluBench sub-domain OOD transfer evaluation."""
    rows: List[Dict[str, Any]] = []
    routers = [
        ("calibrated_confidence", ALL_FEATURE_GROUPS, lambda: CalibratedConfidenceRouter()),
        ("conformal_cascade", ALL_FEATURE_GROUPS, lambda: ConformalCascadeRouter(alpha=0.1)),
        ("legacy_rf_onesided", ("legacy_4",), lambda: OneSidedRFRouter(seed=seed)),
        ("onesided_gbdt", ALL_FEATURE_GROUPS, lambda: OneSidedGBDTRouter(cost_aware=True, seed=seed)),
        ("jitkrittum_diff01", ALL_FEATURE_GROUPS, lambda: JitkrittumDiff01Router(backbone="lgbm", cost_aware=True, seed=seed)),
        ("jitkrittum_diffprob", ALL_FEATURE_GROUPS, lambda: JitkrittumDiffProbRouter(cost_aware=True, seed=seed)),
        ("cascade_routing", ALL_FEATURE_GROUPS, lambda: CascadeRoutingRouter(cost_aware=True, seed=seed)),
        ("sadr_linear", ALL_FEATURE_GROUPS, lambda: SADRLinearRouter(c=0.5, cost_aware=True, seed=seed)),
        ("sadr_gbdt", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("sadr_neural_ens_g0", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, epistemic_gamma=0.0, cost_aware=True, seed=seed)),
        ("sadr_neural_ens_g+0.5", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, epistemic_gamma=0.5, cost_aware=True, seed=seed)),
    ]

    # Build target list: all datasets + individual HaluBench domains
    targets: List[Tuple[str, ExtractedDataset, np.ndarray]] = []
    for t_name, t_ds in datasets_by_name.items():
        targets.append((t_name, t_ds, np.arange(len(t_ds.y_true))))
    if "halubench_ood" in datasets_by_name:
        hb = datasets_by_name["halubench_ood"]
        for dom in ("drop", "pubmedqa", "financebench", "covidqa"):
            idx = np.array([i for i, s in enumerate(hb.samples) if s.task_type.lower() == dom])
            if len(idx) >= 20:
                targets.append((f"hb:{dom}", hb, idx))

    for src_name in source_names:
        if src_name not in datasets_by_name:
            continue
        src = datasets_by_name[src_name]
        # Single clean group-aware 75/25 train/cal split on source
        f0 = make_group_kfold_splits(src.samples, n_splits=4, cal_frac=0.25, seed=seed)[0]
        tr_idx = np.concatenate([f0["train"], f0["cal"]])
        cal_idx = f0["test"]

        t1_l_src = np.array([_binary_logits_from_out(o) for o in src.nli_outs])
        t1_raw_src = np.array([o.prob_positive for o in src.nli_outs])
        t2_raw_src = np.array([o.prob_positive for o in src.tier2_outs])
        t2_l_src = np.array([_binary_logits_from_out(o) for o in src.tier2_outs])
        ts1 = TemperatureScaler().fit(t1_l_src[cal_idx], src.y_true[cal_idx])
        th1 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts1.transform(t1_l_src[cal_idx]), src.y_true[cal_idx])
        ts2 = TemperatureScaler().fit(t2_l_src[cal_idx], src.y_true[cal_idx])
        th2 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts2.transform(t2_l_src[cal_idx]), src.y_true[cal_idx])

        p1_tr, p1_ca = ts1.transform(t1_l_src[tr_idx]), ts1.transform(t1_l_src[cal_idx])
        c1_tr = (th1.predict(p1_tr) == src.y_true[tr_idx]).astype(int)
        c1_ca = (th1.predict(p1_ca) == src.y_true[cal_idx]).astype(int)
        c2_tr = (th2.predict(ts2.transform(t2_l_src[tr_idx])) == src.y_true[tr_idx]).astype(int)
        c2_ca = (th2.predict(ts2.transform(t2_l_src[cal_idx])) == src.y_true[cal_idx]).astype(int)

        # Fit every router once on source (passing raw uncalibrated Tier-1 probs to baselines)
        fitted = []
        for r_name, groups, factory in routers:
            X_src, _ = select_feature_columns(src.X_full, src.feature_cols, groups)
            router = factory()
            router.fit(
                X_src[tr_idx], c1_tr, c2_tr,
                j1_prob_train=t1_raw_src[tr_idx], j2_prob_train=t2_raw_src[tr_idx],
                y_true_train=src.y_true[tr_idx], cost_train=src.cost_tokens[tr_idx],
                X_cal=X_src[cal_idx], j1_correct_cal=c1_ca, j2_correct_cal=c2_ca,
                j1_prob_cal=t1_raw_src[cal_idx], j1_logits_cal=t1_l_src[cal_idx],
                y_true_cal=src.y_true[cal_idx],
            )
            fitted.append((r_name, groups, router))

        # Evaluate zero-shot on every target (skip same dataset)
        for tgt_name, tgt_ds, tgt_idx in targets:
            if tgt_name == src_name or (src_name == "halubench_ood" and tgt_name.startswith("hb:")):
                continue
            t1_l_t = np.array([_binary_logits_from_out(tgt_ds.nli_outs[i]) for i in tgt_idx])
            t1_raw_t = np.array([tgt_ds.nli_outs[i].prob_positive for i in tgt_idx])
            t2_l_t = np.array([_binary_logits_from_out(tgt_ds.tier2_outs[i]) for i in tgt_idx])
            y_t = tgt_ds.y_true[tgt_idx]
            p1_t = ts1.transform(t1_l_t)
            c1_t = (th1.predict(p1_t) == y_t).astype(int)
            c2_t = (th2.predict(ts2.transform(t2_l_t)) == y_t).astype(int)
            cost_t = tgt_ds.cost_tokens[tgt_idx]
            acc_j1_t = float(np.mean(c1_t))
            acc_j2_t = float(np.mean(c2_t))
            acc_or_t = float(np.mean(np.maximum(c1_t, c2_t)))

            for r_name, groups, router in fitted:
                X_t, _ = select_feature_columns(tgt_ds.X_full[tgt_idx], tgt_ds.feature_cols, groups)
                sc_t = router.score(X_t, j1_prob=t1_raw_t, j1_logits=t1_l_t, cost_vec=cost_t)
                curve = evaluate_routing_curve(sc_t, c1_t, c2_t, BUDGETS, cost_vec=cost_t)
                xs = [r["norm_cost"] for r in curve]
                ys = [r["accuracy"] for r in curve]
                rows.append({
                    "source": src_name,
                    "target": tgt_name,
                    "method": r_name,
                    "n_target": int(len(tgt_idx)),
                    "acc_j1": acc_j1_t,
                    "acc_j2": acc_j2_t,
                    "acc_oracle": acc_or_t,
                    "auac_token": compute_auac(xs, ys),
                    "norm_auac": compute_normalized_auac(xs, ys, acc_j1_t, acc_or_t),
                    "acc_at_30": float(np.interp(0.30, xs, ys)),
                    "disagreement_auroc": compute_signed_advantage_auroc(sc_t, c1_t, c2_t),
                })
    return pd.DataFrame(rows)


def run_multiseed_stability(
    datasets: Sequence[ExtractedDataset],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    """Measure variance across 5 independent group-stratified CV seeds."""
    rows: List[Dict[str, Any]] = []
    subset_names = {"calibrated_confidence", "conformal_cascade", "legacy_rf_onesided", "onesided_gbdt", "sadr_linear", "sadr_gbdt", "sadr_neural_ens"}
    for ds in datasets:
        by_method: Dict[str, List[Dict[str, float]]] = {}
        for s in seeds:
            routers = [x for x in build_default_routers(seed=s) if x[0] in subset_names]
            df_s, _, _ = run_oof_benchmark(ds, routers=routers, n_splits=5, cal_frac=0.25, seed=s)
            for _, r in df_s.iterrows():
                if r["method"] in subset_names:
                    by_method.setdefault(r["method"], []).append({
                        "auac_token": float(r["auac_token"]),
                        "norm_auac": float(r["norm_auac"]),
                        "acc_at_30": float(r["acc_at_30"]),
                        "harm_rate_at_30": float(r["harm_rate_at_30"]),
                    })
        for m, vals in by_method.items():
            rows.append({
                "dataset": ds.name,
                "method": m,
                "n_seeds": len(seeds),
                "auac_mean": float(np.mean([v["auac_token"] for v in vals])),
                "auac_std": float(np.std([v["auac_token"] for v in vals])),
                "norm_auac_mean": float(np.mean([v["norm_auac"] for v in vals])),
                "norm_auac_std": float(np.std([v["norm_auac"] for v in vals])),
                "acc30_mean": float(np.mean([v["acc_at_30"] for v in vals])),
                "acc30_std": float(np.std([v["acc_at_30"] for v in vals])),
                "harm30_mean": float(np.mean([v["harm_rate_at_30"] for v in vals])),
            })
    return pd.DataFrame(rows)
