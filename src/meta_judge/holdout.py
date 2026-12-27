"""Label-blind construction and gating of the confirmatory RAGTruth hold-out.

Nothing here reads a label. Judge scores are checked for validity only, and their values are never
reported. See configs/holdout_protocol.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .validity import passage_components

TASKS = ("qa", "summary", "data2txt")


def _rank(seed: int, key: str) -> str:
    """Hash order: reproducible across Python and NumPy versions, unlike an RNG shuffle."""
    return hashlib.sha256(f"{seed}|{key}".encode("utf-8")).hexdigest()


def business_key(document: str) -> str:
    """Name and address of a data2txt record. Its JSON boilerplate defeats shingle matching."""
    parts = []
    for field in ("name", "address"):
        m = re.search(rf"['\"]{field}['\"]:\s*(['\"])(.*?)\1", str(document))
        parts.append(m.group(2).strip().lower() if m else "")
    return "|".join(parts) if any(parts) else "doc:" + _rank(0, str(document))


def link_groups(group_docs: Mapping[str, Tuple[str, str]], shingle_words: int = 20) -> Dict[str, str]:
    """Map group_id -> cluster id. Input values are (task_type, document).

    QA and summary sources are linked by any shared `shingle_words`-word passage (transitively);
    data2txt sources are linked by business name and address.
    """
    text = sorted(g for g, (t, _) in group_docs.items() if t != "data2txt")
    keys = {g: "data2txt|" + business_key(d) for g, (t, d) in group_docs.items() if t == "data2txt"}
    if text:
        comp = passage_components([group_docs[g][1] for g in text], shingle_words)
        keys.update({g: f"text|{c}" for g, c in zip(text, comp.tolist())})
    members = defaultdict(list)
    for g, k in keys.items():
        members[k].append(g)
    return {g: "cluster_" + min(members[k]) for g, k in keys.items()}


def select_holdout(rows: Iterable[Mapping], dev_groups: Iterable[str], n_train_groups: int = 1000,
                   responses_per_train_group: int = 2, seed: int = 20261227) -> Tuple[List[Dict], Dict]:
    """Choose hold-out items from rows with sample_id, split, task_type, group_id and document.

    Keeps every unseen test response, plus a task-balanced hash sample of train groups. Any group in
    the same cluster as a development group is excluded.
    """
    rows = [{k: r[k] for k in ("sample_id", "split", "task_type", "group_id", "document")} for r in rows]
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("sample_id values must be unique")
    dev = set(dev_groups)
    docs = {r["group_id"]: (r["task_type"], r["document"]) for r in rows}
    if dev - set(docs):
        raise ValueError("development groups are missing from the source data")
    cluster = link_groups(docs)
    dev_clusters = {cluster[g] for g in dev}
    by_group = defaultdict(list)
    for r in rows:
        by_group[(r["split"], r["group_id"])].append(r)
    linked = {s: sorted({g for sp, g in by_group if sp == s and g not in dev and cluster[g] in dev_clusters})
              for s in ("train", "test")}

    chosen = [r for (s, g), rs in by_group.items() if s == "test" and cluster[g] not in dev_clusters for r in rs]
    for i, task in enumerate(TASKS):
        quota = n_train_groups // len(TASKS) + (i < n_train_groups % len(TASKS))
        pool = [g for (s, g), rs in by_group.items() if s == "train" and docs[g][0] == task
                and cluster[g] not in dev_clusters and len(rs) >= responses_per_train_group]
        if len(pool) < quota:
            raise ValueError(f"only {len(pool)} eligible {task} train groups for a quota of {quota}")
        for g in sorted(pool, key=lambda g: _rank(seed, g))[:quota]:
            ranked = sorted(by_group[("train", g)], key=lambda r: _rank(seed, r["sample_id"]))
            chosen += ranked[:responses_per_train_group]
    items = sorted(({"sample_id": r["sample_id"], "split": r["split"], "task_type": r["task_type"],
                     "group_id": r["group_id"], "cluster_id": cluster[r["group_id"]]} for r in chosen),
                   key=lambda r: r["sample_id"])
    return items, {"excluded_linked_to_dev": linked}


def items_digest(items: Sequence[Mapping]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def text_digest(samples: Sequence[Mapping], eval_claims: Sequence[str]) -> str:
    """Digest of exactly the text the judges will see."""
    h = hashlib.sha256()
    for s, c in zip(samples, eval_claims):
        h.update(json.dumps([s["sample_id"], s["document"], c]).encode())
    return h.hexdigest()


def _git(root: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)


def freeze_problems(root: str, paths: Sequence[str], required: Sequence[str]) -> List[str]:
    """Reasons the protocol is not frozen in git. An empty list means everything is committed."""
    problems = [f"not committed: {p}" for p in required if _git(root, "cat-file", "-e", f"HEAD:{p}").returncode]
    status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *paths)
    if status.returncode:
        return problems + ["git status failed: " + status.stderr.strip()]
    return problems + [f"uncommitted change: {line}" for line in status.stdout.splitlines()]


def approval_problems(root: str, paths: Sequence[str], approval_path: str, deviations: Sequence[Mapping] = ()) -> List[str]:
    """Scoring needs a committed approval naming the frozen commit, and no undeclared change since then.

    A recorded deviation covers only the files it names.
    """
    approval = _git(root, "show", f"HEAD:{approval_path}")
    if approval.returncode:
        return [f"scoring not approved: {approval_path} is not committed"]
    frozen = str(json.loads(approval.stdout).get("frozen_commit", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", frozen):
        return ["approval does not name a valid frozen commit"]
    diff = _git(root, "diff", "--name-only", frozen, "HEAD", "--", *paths, f":(exclude){approval_path}")
    if diff.returncode:
        return ["approval does not name a valid frozen commit"]
    declared = {name for d in deviations for name in d.get("files", ())}
    undeclared = [name for name in diff.stdout.splitlines() if name not in declared]
    if undeclared:
        return ["changed since the frozen commit with no recorded deviation: " + ", ".join(undeclared)]
    return []


def logit_problems(d: Mapping, sample_ids: Sequence[str], revision: str, order: Sequence[str],
                   max_truncated: float) -> List[str]:
    """Label-free validity checks on one judge's saved logits. Reports no score values."""
    out, logits = [], np.array(d["logits"], dtype=np.float64)
    if list(d["sample_ids"]) != list(sample_ids):
        out.append("sample ids do not match the manifest")
    if not (len(d["pairs"]) == len(logits) == len(d["tokens"]) == d["n_pairs"]):
        out.append("pair, token and logit counts differ")
    if {p[0] for p in d["pairs"]} != set(range(len(sample_ids))):
        out.append("some items have no scored pair")
    if logits.ndim != 2 or logits.shape[1] != len(order) or list(d["logit_order"]) != list(order):
        out.append("unexpected logit columns")
    if not np.isfinite(logits).all():
        out.append("non-finite logits")
    if d["n_pairs_truncated"] >= max_truncated * d["n_pairs"]:
        out.append("too many truncated pairs")
    if revision not in d["model_path"]:
        out.append("scores come from a different model revision")
    return out


def encoder_problems(d: Mapping, sample_ids: Sequence[str], spec: Mapping) -> List[str]:
    """Label-free validity checks on the saved encoder features. Reports no values."""
    out = []
    if list(d["sample_ids"]) != list(sample_ids):
        out.append("sample ids do not match the manifest")
    for feature, revision in spec["revisions"].items():
        values = np.array(d[feature], dtype=np.float64)
        if values.shape != (len(sample_ids),) or not np.isfinite(values).all():
            out.append(f"{feature}: missing or non-finite values")
        if revision not in d["model_paths"][feature]:
            out.append(f"{feature}: computed with a different model revision")
    if d["max_words"] != spec["max_words"]:
        out.append("different document cut-off")
    return out


def look_state(events: Sequence[Mapping], result_exists: bool) -> str:
    """'none', 'crashed' (labels were joined but no result was written) or 'done'."""
    names = [e["event"] for e in events]
    if result_exists or "look_completed" in names:
        return "done"
    return "crashed" if "look_started" in names else "none"


def paired_cluster_test(diff: np.ndarray, clusters: Sequence, n_boot: int, seed: int = 0) -> Dict[str, float]:
    """Mean difference, 95% percentile interval and two-sided bootstrap p over clusters."""
    d = np.asarray(diff, dtype=np.float64)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    if len(inv) != len(d):
        raise ValueError("diff and clusters must be aligned")
    sums, counts = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(sums), len(sums))
        boot.append(sums[i].sum() / counts[i].sum())
    boot = np.array(boot)
    tail = min((boot <= 0).sum(), (boot >= 0).sum())
    return {"diff": float(d.mean()), "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)), "p": float(min(1.0, 2 * (tail + 1) / (n_boot + 1))),
            "n_clusters": int(len(sums))}


def holm(p: Mapping[str, float]) -> Dict[str, float]:
    """Holm-adjusted p-values."""
    out, running = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - i) * v))
        out[k] = running
    return out


def verdict(ci_low: float, ci_high: float, margin: float) -> str:
    """Pre-registered reading of the primary interval."""
    if ci_low > 0:
        return "supported: router beats Tier 2 alone"
    if ci_high < 0:
        return "router is worse than Tier 2 alone"
    if ci_high < margin:
        return "no gain as large as the smallest effect of interest"
    return "inconclusive"
