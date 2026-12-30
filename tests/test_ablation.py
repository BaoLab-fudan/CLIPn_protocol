import hashlib
import os
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CLIPN_DATA_DIR", ROOT / "data"))


class AblationTests(unittest.TestCase):
    def test_zero_accuracy_includes_missing_labels(self):
        from scripts.ablation.score import accuracy
        panel = pd.DataFrame({"Name": ["a", "a", "b"], "ground_truth": ["X", "X", "Y"]})
        result = accuracy(panel, np.array(["Y", "Y", "Z"]), ["Y", "Z"])
        self.assertEqual(result["compound_pct"], 0)
        self.assertEqual(result["well_pct"], 0)
        self.assertEqual(result["compound_missing"], 1)
        self.assertEqual(result["well_missing"], 2)

    def test_any_well_scoring_and_available_denominators(self):
        from scripts.ablation.score import accuracy
        panel = pd.DataFrame({"Name": ["a", "a", "b"], "ground_truth": ["X", "X", "Y"]})
        result = accuracy(panel, np.array(["X", "Z", "Z"]), ["X", "Z"])
        self.assertEqual(result["compound_pct"], 50)
        self.assertAlmostEqual(result["well_pct"], 100 / 3)
        self.assertEqual(result["compound_conditional_pct"], 100)

    def test_summary_rejects_incomplete_design(self):
        from scripts.ablation.score import summarize
        with self.assertRaises(ValueError):
            summarize(pd.DataFrame([dict(arm="baseline", p=0, compound_pct=90, well_pct=85)]))

    @unittest.skipUnless((DATA / "CLIPn_zenodo/raw_profiles/HCS13").exists(), "public CSVs required")
    def test_recreate_frozen_removal_design(self):
        from scripts.ablation.design import load_inputs, plan
        inputs = load_inputs(DATA)
        jobs, masks = plan(inputs)
        self.assertEqual(len(jobs), 241)
        published = pd.read_csv(ROOT / "results/ablation/runs.csv")
        pd.testing.assert_frame_equal(jobs, published[jobs.columns], check_dtype=False)
        self.assertEqual(set(jobs.train_seed), {42})
        self.assertEqual(jobs.remove_seed.nunique(), 20)
        self.assertEqual(int(jobs.steps_per_epoch.sum() * 3000), 11664000)
        locked = {
            "s42_baseline_00": "bfb6e12bfdc3c7f715897032345c68f06688b838ee1ee25b2d8da83398bbfed4",
            "s48_profile_20": "f517c01134442d4292efd02614f7ce8432c3d4eb0a37f474b16f6dec30ed91a8",
            "s53_category_80": "6527c09b836cc7a2da76fc8454e205a3ccc6b3386c562940373c69710fa196e3",
            "s53_matched_80": "1aa3cce7d6d8e9dae29124db245643b2aaa1f7c022a205b9fb7add7e07d45062",
        }
        for key, expected in locked.items():
            self.assertEqual(hashlib.sha256(masks[key].tobytes()).hexdigest(), expected)
        for field in ("n_train", "n_knn", "steps_per_epoch"):
            pairs = jobs[jobs.p > 0].pivot(index=["remove_seed", "p"], columns="arm", values=field)
            self.assertEqual(len(pairs), 80)
            self.assertTrue(pairs.category.eq(pairs.matched).all())

    @unittest.skipUnless((DATA / "CLIPn_zenodo/raw_profiles/HCS13").exists(), "public CSVs required")
    def test_training_archives_all_required_projections(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts.ablation import train, score
        from scripts.ablation.design import load_inputs, plan
        import torch
        study = load_inputs(DATA)
        jobs, masks = plan(study)
        row = next(jobs[jobs.key == "s53_category_80"].itertuples(index=False))
        with TemporaryDirectory() as tmp, patch.object(train, "EPOCHS", 1), patch.object(score, "EPOCHS", 1):
            path = Path(tmp) / (row.key + ".npz")
            with torch.random.fork_rng(devices=[]):
                train.fit(study, row, masks[row.key], path, device="cpu")
            result = score.read_run(path, row, masks[row.key])
            self.assertEqual(result["full"].shape, (8773, 10))
            self.assertEqual(result["retained"].shape, (1223, 10))
            self.assertEqual(result["hit"].shape, (562, 10))
            with self.assertRaisesRegex(ValueError, "mask"):
                score.read_run(path, row, ~masks[row.key])
            with self.assertRaisesRegex(ValueError, "seed"):
                score.read_run(path, row._replace(remove_seed=999), masks[row.key])

    def test_invalid_endpoint_counts_cannot_be_plotted(self):
        from scripts.ablation.score import summarize
        results = pd.read_csv(ROOT / "results/ablation/runs.csv")
        results.loc[1, "compound_pct"] = np.nan
        with self.assertRaisesRegex(ValueError, "compound"):
            summarize(results)

    def test_invalid_count_matching_cannot_be_plotted(self):
        from scripts.ablation.score import summarize
        results = pd.read_csv(ROOT / "results/ablation/runs.csv")
        results.loc[1, "n_knn"] += 1
        with self.assertRaisesRegex(ValueError, "n_knn"):
            summarize(results)
