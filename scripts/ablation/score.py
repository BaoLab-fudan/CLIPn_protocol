"""Evaluate all runs, including wells whose category disappeared from the library."""
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from .design import ARMS, BASELINE, EPOCHS, LEVELS, SEEDS, TRAIN_SEED, validate_pairs

UNITS = ("compound", "well")


def outcomes(panel, predictions, classes):
    wells = panel[["Name", "ground_truth"]].copy()
    wells["correct"] = wells.ground_truth.eq(np.asarray(predictions))
    wells["available"] = wells.ground_truth.isin(classes)
    compounds = wells.groupby("Name", sort=False).agg(correct=("correct", "any"),
                                                       available=("available", "first"))
    return {"compound": compounds, "well": wells}


def accuracy(panel, predictions, classes):
    stats = dict(n_library_categories=len(set(classes)),
                 missing_labels=" | ".join(sorted(set(panel.ground_truth) - set(classes))))
    for unit, data in outcomes(panel, predictions, classes).items():
        stats.update({
            unit + "_n": len(data), unit + "_correct": int(data.correct.sum()),
            unit + "_pct": 100 * data.correct.mean(),
            unit + "_missing": int((~data.available).sum()),
            unit + "_available_pct": 100 * data.available.mean(),
            unit + "_conditional_pct": 100 * data.loc[data.available, "correct"].mean(),
        })
    return stats


def predict(reference, labels, hits):
    knn = KNeighborsClassifier(n_neighbors=10, weights="uniform", metric="euclidean", n_jobs=1)
    return knn.fit(reference, labels).predict(hits)


def read_run(path, job, mask):
    with np.load(path, allow_pickle=False) as f:
        if str(f["key"]) != job.key or not np.array_equal(f["train"], mask):
            raise ValueError(f"Wrong removal mask in {path}")
        if job.p and (f["train_seed"] != TRAIN_SEED or f["remove_seed"] != job.remove_seed):
            raise ValueError(f"Wrong seed in {path}")
        if "train_seed" in f and f["train_seed"] != TRAIN_SEED:
            raise ValueError(f"Unexpected training seed in {path}")
        loss = f["epoch_loss"]
        if (f["epochs"] != EPOCHS or f["steps"] != EPOCHS * job.steps_per_epoch
                or len(loss) != EPOCHS or not np.isfinite(loss).all() or loss[-1] != f["final_loss"]):
            raise ValueError(f"Incomplete training in {path}")
        result = {}
        for name, n in (("retained", job.n_knn), ("full", 8773), ("hit", 562)):
            z = f[name]
            if z.shape != (n, 10) or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5):
                raise ValueError(f"Invalid {name} embeddings in {path}")
            result[name] = z
        return result


def _crossed(panel, calls, full_labels, reduced_labels):
    """A/B/C/D cross full or reduced training with full or reduced kNN support."""
    by_condition = {letter: outcomes(panel, calls[letter][panel.index],
                                     full_labels if letter in "AC" else reduced_labels)
                    for letter in "ABCD"}
    stats = {}
    for unit in UNITS:
        correct = {}
        for letter, result in by_condition.items():
            correct[letter] = result[unit].correct.astype(int)
            stats[f"{unit}_{letter}_pct"] = 100 * correct[letter].mean()
        a, b, c, d = (correct[letter] for letter in "ABCD")
        avail = by_condition["D"][unit].available
        stats[unit + "_missing_n"] = int((~avail).sum())
        stats[unit + "_unavailable_pp"] = 100 * (~avail).mean()
        stats[unit + "_conditional_pct"] = 100 * d[avail].mean()
        for name, diff in {
            "net": a - d, "training_full_library": a - c, "training_reduced_library": b - d,
            "library_baseline_model": a - b, "library_ablated_model": c - d,
            "missing_class": (c - d) * ~avail, "present_class": (c - d) * avail,
        }.items():
            stats[f"{unit}_{name}_pp"] = 100 * diff.mean()
    return stats


def evaluate(study, jobs, masks, run_dir, on_prediction=None):
    full = study.eligible & study.support
    full_labels = study.labels[full]
    rows, diagnostic = [], []
    for job in jobs.itertuples(index=False):
        mask = masks[job.key]
        fit = read_run(run_dir / (job.key + ".npz"), job, mask)
        labels = study.labels[mask & study.support]
        predicted = predict(fit["retained"], labels, fit["hit"])
        if on_prediction is not None:
            on_prediction(job.key, predicted)
        rows.append({**job._asdict(),
                     **accuracy(study.panel, predicted[study.panel.index], labels)})
        if job.key == BASELINE:
            baseline = fit
            a = predict(baseline["full"], full_labels, baseline["hit"])
            np.testing.assert_array_equal(a, predicted)
        if job.arm in ("baseline", "category"):
            reduced = mask[full]
            b = predict(baseline["full"][reduced], labels, baseline["hit"]) if job.p else a
            c = predict(fit["full"], full_labels, fit["hit"]) if job.p else a
            np.testing.assert_array_equal(predict(fit["full"][reduced], labels, fit["hit"]), predicted)
            effects = _crossed(study.panel, dict(A=a, B=b, C=c, D=predicted), full_labels, labels)
            diagnostic.append(dict(remove_seed=job.remove_seed, p=job.p, **effects))
    scores = pd.DataFrame(rows)
    crossed = pd.DataFrame(diagnostic)
    for arm in ("profile", "matched"):
        paired = scores[scores.arm.isin(["baseline", arm])]
        for unit in UNITS:
            column = f"{unit}_{arm}_vs_category_pp"
            diff = paired[["remove_seed", "p", unit + "_pct"]].rename(columns={unit + "_pct": column})
            crossed = crossed.merge(diff, on=["remove_seed", "p"], how="left", validate="1:1")
            crossed[column] -= crossed[unit + "_D_pct"]
    return scores, crossed


def summarize(scores):
    """Use a single baseline and sample SD, quartiles and extrema across all 20 seeds."""
    if len(scores) != 241 or not scores.train_seed.eq(TRAIN_SEED).all():
        raise ValueError("Expected one baseline and 240 runs with training seed 42.")
    validate_pairs(scores)
    for unit, n in [("compound", 74), ("well", 140)]:
        correct = scores[unit + "_correct"]
        if (not scores[unit + "_n"].eq(n).all() or not correct.between(0, n).all()
                or not np.allclose(scores[unit + "_pct"], correct * 100 / n)):
            raise ValueError(f"Inconsistent {unit} counts or percentages.")
    rows = []
    for p, arm in [(0, "baseline")] + [(p, a) for p in LEVELS for a in ARMS]:
        group = scores[(scores.arm == arm) & (scores.p == p)]
        if p:
            if len(group) != 20 or set(group.remove_seed) != set(SEEDS):
                raise ValueError(f"Missing or duplicated seeds at {p}% {arm}")
        elif len(group) != 1 or not group.remove_seed.isna().all():
            raise ValueError("Expected one common baseline with no removal seed.")
        row = dict(p=p, arm=arm, n_seeds=len(group))
        for name in ("compound_pct", "well_pct", "n_train", "n_knn", "train_blocks", "library_blocks",
                     "compound_available_pct", "well_available_pct",
                     "compound_conditional_pct", "well_conditional_pct"):
            s = group[name]
            for stat, value in (("mean", s.mean()), ("std", s.std(ddof=1)),
                                ("min", s.min()), ("max", s.max())):
                row[f"{name}_{stat}"] = value
            if name in ("compound_pct", "well_pct"):
                for q, stat in [(0.25, "q1"), (0.5, "median"), (0.75, "q3")]:
                    row[f"{name}_{stat}"] = s.quantile(q) if p else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
