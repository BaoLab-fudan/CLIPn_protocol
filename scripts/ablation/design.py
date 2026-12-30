"""Rebuild the fixed Figure 5 design from the public CSVs and two row lists."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from functions.datasets import check_alignment, ensure_examples, load_query

INPUTS = Path(__file__).resolve().parent / "inputs"
TRAIN_SEED = 42
SEEDS = (*range(48, 58), 274120, 352015, 355209, 583238, 641752,
         666369, 692945, 912061, 920070, 991419)
LEVELS = (20, 40, 60, 80)
ARMS = ("profile", "category", "matched")
BASELINE = "s42_baseline_00"
EPOCHS = 3000
BATCH_SIZE = 512


def compound_key(value):
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return re.sub(r"[^a-z0-9]+", "", text)


@dataclass
class Study:
    features: dict
    labels: np.ndarray
    ids: np.ndarray
    slices: dict
    eligible: np.ndarray
    support: np.ndarray
    queries: dict
    panel: pd.DataFrame

    def blocks(self):
        """Yield each eligible dataset/category block in a fixed, alphabetical order."""
        for ds, sl in self.slices.items():
            idx = np.flatnonzero(self.eligible[sl]) + sl.start
            for label in np.unique(self.ids[idx]):
                yield ds, int(label), idx[self.ids[idx] == label]


def load_inputs(data_dir):
    root = ensure_examples(data_dir) / "HCS13"
    features, slices, names, labels = {}, {}, [], []
    start = 0
    for ds in range(13):
        meta = pd.read_csv(root / f"{ds}_meta_final.csv")
        data = pd.read_csv(root / f"{ds}_feature_final.csv")
        check_alignment(meta, data)
        features[ds] = data.to_numpy(dtype=np.float32)
        labels.extend(meta.Compound_Category.str.strip())
        names.extend(meta.Compound.map(compound_key))
        slices[ds] = slice(start, start + len(meta))
        start += len(meta)
    labels = np.array(labels)
    _, ids = np.unique(labels, return_inverse=True)
    queries, meta = {}, []
    for source, key in [("NCI", 3), ("Prestwick_UTSW", 4)]:
        info, data = load_query(data_dir, source)
        queries[key] = data.to_numpy(dtype=np.float32)
        meta.append(info[["source_row", "Name"]].assign(source=source))
    hits = pd.concat(meta, ignore_index=True)
    truth = pd.read_csv(INPUTS / "validated_rows.csv")
    joined = hits.merge(truth, on=["source", "source_row"], how="left", validate="1:1", sort=False)
    panel = joined.dropna(subset=["ground_truth"])
    if (len(hits) != 562 or len(panel) != len(truth) or len(panel) != 140 or
            panel.Name.nunique() != 74 or not panel.groupby("Name").ground_truth.nunique().eq(1).all()):
        raise ValueError("Expected 140 validated hit wells from 74 distinct compounds.")
    # Exclude all profiles matching the validated compounds before either type of removal.
    eligible = ~np.isin(names, panel.Name.map(compound_key))
    support = np.zeros(len(labels), dtype=bool)
    idx = pd.read_csv(INPUTS / "library_rows.csv").reference_row.to_numpy()
    if len(idx) != 9481 or idx.min() < 0 or idx.max() >= len(labels) or np.any(np.diff(idx) <= 0):
        raise ValueError("Invalid zero-based library row list.")
    support[idx] = True
    if (len(labels), eligible.sum(), (eligible & support).sum()) != (14382, 13674, 8773):
        raise ValueError("The reference or exclusion set differs from the protocol.")
    return Study(features, labels, ids, slices, eligible, support, queries, panel)


def _matched(study, blocks, target, previous, seed):
    """Match pooled counts within and outside the library while retaining all eligible blocks."""
    rng = np.random.default_rng([seed, 271828])
    protected = np.zeros_like(study.eligible)
    for _, _, rows in blocks:
        pool = rows[study.support[rows]]
        protected[rng.choice(pool if len(pool) else rows)] = True
    keep = protected.copy()
    for stratum in (study.support, ~study.support):
        def counts(mask):
            return np.array([np.count_nonzero(mask[sl] & stratum[sl]) for sl in study.slices.values()])

        lower, upper, wanted = counts(protected), counts(previous), counts(target)
        n = np.clip(wanted, lower, upper)
        # Redistribute only when local coverage or nesting precludes an exact per-dataset match.
        while n.sum() != wanted.sum():
            step = 1 if n.sum() < wanted.sum() else -1
            room = upper - n if step == 1 else n - lower
            if room.max() <= 0:
                raise ValueError("Requested counts are incompatible with category coverage.")
            n[room.argmax()] += step
        for ds, sl in study.slices.items():
            pool = np.flatnonzero(study.eligible[sl] & stratum[sl] & ~protected[sl]) + sl.start
            keep[rng.permutation(pool)[:n[ds] - lower[ds]]] = True
    return keep


def _masks(study, blocks, seed):
    """One permutation per block and one threshold draw per block, shared across levels."""
    orders, scores = {}, {}
    for ds, label, rows in blocks:
        entropy = [seed, ds, label]
        orders[ds, label] = np.random.default_rng(entropy).permutation(rows)
        scores.setdefault(ds, {})[label] = np.random.default_rng(entropy).random()
    last = {arm: study.eligible for arm in ARMS}
    for p in LEVELS:
        profile = study.eligible.copy()
        category = study.eligible.copy()
        for (ds, label), order in orders.items():
            n_remove = min(len(order) * p // 100, len(order) - 1)
            profile[order[:n_remove]] = False
            # Retain the highest-scoring category if an entire dataset would be lost.
            if scores[ds][label] < p / 100 and label != max(scores[ds], key=scores[ds].get):
                category[order] = False
        matched = _matched(study, blocks, category, last["matched"], seed)
        for arm, keep in [("category", category), ("profile", profile), ("matched", matched)]:
            if np.any(keep & ~last[arm]):
                raise ValueError(f"Non-nested removal for {seed}, {arm}, {p}")
            yield seed, arm, p, keep
            last[arm] = keep


def plan(study):
    blocks = list(study.blocks())
    jobs, masks = [], {}

    def add(seed, arm, p, mask):
        key = f"s{seed}_{arm}_{p:02d}"
        sizes = [int(mask[sl].sum()) for sl in study.slices.values()]
        if min(sizes) == 0:
            raise ValueError(f"Empty training dataset in {key}")
        pool = mask & study.support
        nblocks = sum(mask[rows].any() for _, _, rows in blocks)
        library_blocks = sum(pool[rows].any() for _, _, rows in blocks)
        if arm != "category" and nblocks != 160:
            raise ValueError(f"Lost a training category block in {key}")
        if arm == "matched" and library_blocks != 154:
            raise ValueError(f"Lost a library block in {key}")
        masks[key] = mask
        jobs.append(dict(key=key, train_seed=TRAIN_SEED, remove_seed=seed if p else None,
                         arm=arm, p=p, n_train=sum(sizes), n_knn=int(pool.sum()),
                         train_blocks=nblocks, library_blocks=library_blocks,
                         train_categories=len(np.unique(study.ids[mask])),
                         steps_per_epoch=2 * (round(max(sizes) / BATCH_SIZE) + 1),
                         mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest()))

    add(TRAIN_SEED, "baseline", 0, study.eligible)
    for seed in SEEDS:
        for job in _masks(study, blocks, seed):
            add(*job)
    table = pd.DataFrame(jobs)
    validate_pairs(table)
    return table, masks


def validate_pairs(table):
    for field in ("n_train", "n_knn", "steps_per_epoch"):
        pairs = table[table.p > 0].pivot(index=["remove_seed", "p"], columns="arm", values=field)
        if len(pairs) != 80 or not pairs.category.eq(pairs.matched).all():
            raise ValueError(f"Mismatched {field} in paired controls.")
