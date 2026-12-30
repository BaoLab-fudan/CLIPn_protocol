import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from functions import helper
from functions.datasets import sha256


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.x = {0: np.eye(3), 1: np.eye(3, 4)}
        self.y = {0: np.arange(3), 1: np.arange(3)}
        self.mapping = {"A": 0, "B": 1, "C": 2}

    def test_shared_category_filter_keeps_feature_label_order(self):
        from functions.reference import training_data
        meta, features = {}, {}
        for i, cats in enumerate([["A", "B", "C"], ["C", "A", "D"]]):
            meta[i] = self.root / f"meta{i}.csv"
            features[i] = self.root / f"feature{i}.csv"
            pd.DataFrame({"Compound_Category": cats}).to_csv(meta[i], index=False)
            pd.DataFrame({"value": [0, 1, 2]}).to_csv(features[i], index=False)
        x, y, mapping = training_data(meta, features)
        np.testing.assert_array_equal(x[0].ravel(), [0, 2])
        np.testing.assert_array_equal(y[1], [mapping["C"], mapping["A"]])
        pd.DataFrame({"value": [0, 1]}).to_csv(features[0], index=False)
        with self.assertRaisesRegex(ValueError, "row"):
            training_data(meta, features)

    def test_saved_pair_rejects_mixed_inputs_and_empty_state(self):
        from functions.reference import train_reference, load_reference
        model, z, losses = train_reference(self.x, self.y, self.mapping, self.root,
                                            device="cpu", epochs=1, batch_size=3)
        self.assertEqual(len(losses), 4)
        torch.manual_seed(7)
        other, saved = load_reference(self.x, self.y, self.mapping, self.root)
        for ds in self.x:
            np.testing.assert_array_equal(other.predict(self.x)[ds], z[ds])
            np.testing.assert_array_equal(saved[ds], z[ds])
        different_labels = {**self.y, 1: self.y[1][::-1]}
        with self.assertRaisesRegex(ValueError, "input"):
            load_reference(self.x, different_labels, self.mapping, self.root)
        with self.assertRaisesRegex(ValueError, "input"):
            load_reference(self.x, self.y, {"B": 0, "A": 1, "C": 2}, self.root)
        z_path = self.root / "z_clipn.pkl"
        original = z_path.read_bytes()
        z[0] = -z[0]
        z_path.write_bytes(pickle.dumps({"train": z}))
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_reference(self.x, self.y, self.mapping, self.root)
        manifest = self.root / "reference.json"
        config = json.loads(manifest.read_text())
        config["files"][z_path.name] = sha256(z_path)
        manifest.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "projection"):
            load_reference(self.x, self.y, self.mapping, self.root)
        z_path.write_bytes(original)
        weights = self.root / "clipn.model"
        torch.save({}, weights)
        config["files"] = {p.name: sha256(p) for p in (weights, z_path)}
        manifest.write_text(json.dumps(config))
        with self.assertRaises(RuntimeError):
            load_reference(self.x, self.y, self.mapping, self.root)

    def test_default_projection_needs_no_excel_palette(self):
        z = np.zeros((4, 2))
        with patch("functions.helper.umap.UMAP") as u, patch("matplotlib.pyplot.show"):
            u.return_value.fit_transform.return_value = z
            helper.plot_moa_projection(z, [0, 0, 1, 1], {}, {0: "A", 1: "B"}, save_pdf_path=None)

    def test_normalized_vector_roundoff_bound(self):
        from functions.reference import check_projection
        reference = np.eye(2, dtype=np.float32)
        nearby = reference.copy()
        nearby[0, 1] = 0.00025
        nearby /= np.linalg.norm(nearby, axis=1, keepdims=True)
        check_projection(reference, nearby, 1)
        # Catch a single wrong profile even when every other row is exact.
        far = np.tile(reference, (500, 1))
        original = far.copy()
        far[-1, 0] += 0.0007
        with self.assertRaisesRegex(ValueError, "projection"):
            check_projection(original, far, 1)
        nearby[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "projection"):
            check_projection(reference, nearby, 1)
