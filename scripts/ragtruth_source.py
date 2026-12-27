"""Read RAGTruth from the pinned dataset revision, keeping text access and label access apart.

Hold-out code must never load a label by accident, so nothing here returns a label except
`load_labels`, which first selects rows by id.
"""

from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from meta_judge.data import VerificationSample, short_hash

DATASET = "wandb/RAGTruth-processed"
TEXT_COLUMNS = ["id", "query", "context", "output", "task_type", "quality"]
# How the development sample was drawn
DEV_SEED, DEV_ITEMS_PER_TASK, DEV_TASKS = 42, 150, ("qa", "summary", "data2txt")


def sample_id(split, row_id):
    return f"ragtruth_{split}_{row_id}"


def _load_split(split, revision, columns):
    from datasets import load_dataset

    offline = os.environ["HF_DATASETS_OFFLINE"].upper() in ("1", "ON", "YES", "TRUE")
    ds = load_dataset(DATASET, split=split, **({} if offline else {"revision": revision}))
    if revision not in ds.cache_files[0]["filename"]:
        raise SystemExit(f"cached RAGTruth is not the pinned revision {revision}")
    return ds.select_columns(columns)


def load_text(split, revision):
    """All good-quality responses in dataset order, with `label=None`."""
    out = []
    for row in _load_split(split, revision, TEXT_COLUMNS):
        if row["quality"].lower() != "good":
            continue
        task = row["task_type"].lower()
        out.append(VerificationSample(
            sample_id=sample_id(split, row["id"]), dataset="ragtruth", task_type=task,
            question=row["query"], document=row["context"], claim=row["output"], label=None,
            group_id=f"ragtruth_{task}_{short_hash(row['context'])}", meta={"split": split}))
    return out


def development_ids(revision):
    """Recompute which test responses form the development sample, without reading its cache."""
    rows = list(_load_split("test", revision, ["id", "task_type", "quality"]))
    order = list(range(len(rows)))
    random.Random(DEV_SEED).shuffle(order)
    ids = []
    for task in DEV_TASKS:
        eligible = (rows[i]["id"] for i in order
                    if rows[i]["quality"].lower() == "good" and rows[i]["task_type"].lower() == task)
        ids += [sample_id("test", row_id) for row_id, _ in zip(eligible, range(DEV_ITEMS_PER_TASK))]
    return ids


def _load_label_counts(ids, revision):
    """{id: {"baseless_info": n, "evident_conflict": n}} for `ids` only, chosen by id before a label is read."""
    wanted, out = set(ids), {}
    column = "hallucination_labels_processed"
    for split in ("train", "test"):
        ds = _load_split(split, revision, ["id", column])
        rows = [(i, sample_id(split, row_id)) for i, row_id in enumerate(ds["id"])]
        rows = [(i, sid) for i, sid in rows if sid in wanted]
        out.update((sid, row[column]) for (_, sid), row in zip(rows, ds.select([i for i, _ in rows])))
    if set(out) != wanted:
        raise SystemExit("some requested items have no label")
    return out


def load_labels(ids, revision):
    """Labels for `ids` only (1 = supported: annotators marked no baseless and no conflicting span)."""
    return {sid: int(n["baseless_info"] == 0 and n["evident_conflict"] == 0)
            for sid, n in _load_label_counts(ids, revision).items()}


def development_error_types(revision):
    """{id: "supported" | "conflict" | "baseless"} for the development sample. Any conflict counts as conflict."""
    return {sid: "conflict" if n["evident_conflict"] else "baseless" if n["baseless_info"] else "supported"
            for sid, n in _load_label_counts(development_ids(revision), revision).items()}


def development_samples(revision):
    """The 450 labelled development samples."""
    ids = development_ids(revision)
    by_id = {s.sample_id: s for s in load_text("test", revision)}
    for i, label in load_labels(ids, revision).items():
        by_id[i].label = label
    return [by_id[i] for i in ids]
