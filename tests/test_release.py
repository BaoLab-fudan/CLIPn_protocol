"""Offline checks for the distributed artifacts, plus an optional full reprojection."""
import json
import os
from pathlib import Path
import pickle
import unittest

import numpy as np
import pandas as pd
import torch

from clipn import CLIPn
from functions.datasets import sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = Path(os.environ.get("CLIPN_DATA_DIR", ROOT / "data"))


class ReleaseTests(unittest.TestCase):
    def test_distributed_state_and_embeddings(self):
        state = torch.load(RESULTS / "clipn.model", weights_only=True, map_location="cpu")
        self.assertEqual(len(state), 105, "Expected eight tensors per encoder and one logit scale")
        manifest = json.loads((RESULTS / "reference.json").read_text())
        self.assertEqual(manifest["seed"], 42)
        self.assertEqual(manifest["steps"], 84000)
        self.assertEqual(manifest["epochs"], 3000)
        for name in ("clipn.model", "z_clipn.pkl"):
            self.assertEqual(sha256(RESULTS / name), manifest["files"][name])
        shapes = manifest["reference_shapes"]
        self.assertEqual(len(shapes), 13)
        self.assertEqual(sum(n for n, _ in shapes), 14382)
        with (RESULTS / "z_clipn.pkl").open("rb") as handle:
            z = pickle.load(handle)["train"]
        x = {i: np.zeros((1, d), dtype=np.float32) for i, (_, d) in enumerate(shapes)}
        net = CLIPn(x, {}, gpu="cpu")
        net.model.load_state_dict(state, strict=True)
        self.assertEqual(sum(p.numel() for p in net.model.parameters()), 13075970)
        self.assertEqual(set(z), set(x))
        for i, (n, _) in enumerate(shapes):
            self.assertEqual(z[i].shape, (n, 10))
            np.testing.assert_allclose(np.linalg.norm(z[i], axis=1), 1, atol=1e-5)

    @unittest.skipUnless((DATA / "CLIPn_zenodo/raw_profiles/HCS13").exists(), "public CSVs required")
    def test_all_reference_rows_reproject_across_seeds(self):
        from scripts.verify_reference import verify
        report = verify(DATA, RESULTS)
        self.assertEqual(report["rows"], 14382)
        self.assertEqual(report["across_seeds_max_abs_diff"], 0.0)

    def test_figure_source_data(self):
        from scripts.ablation.score import summarize
        folder = RESULTS / "ablation"
        rows = pd.read_csv(folder / "runs.csv")
        pd.testing.assert_frame_equal(summarize(rows), pd.read_csv(folder / "summary.csv"),
                                      check_dtype=False, atol=1e-10, rtol=1e-10)
        baseline = rows.loc[rows.p == 0].iloc[0]
        self.assertEqual((baseline.compound_correct, baseline.well_correct), (70, 122))
        self.assertTrue(rows.compound_n.eq(74).all())
        self.assertTrue(rows.well_n.eq(140).all())
        effects = pd.read_csv(folder / "crossed.csv")
        self.assertEqual(len(effects), 81)
        for unit in ("compound", "well"):
            np.testing.assert_allclose(effects[unit + "_net_pp"],
                                       effects[unit + "_training_full_library_pp"] +
                                       effects[unit + "_missing_class_pp"] +
                                       effects[unit + "_present_class_pp"], atol=1e-10)
