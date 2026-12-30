import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from functions import helper
from functions.lib import knn_predict_comparison
from clipn import CLIPn
from clipn_extend import project_query_with_extension


class ExampleTests(unittest.TestCase):
    def test_readme_alone_does_not_skip_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "README.md").write_text("Empty checkout")
            with patch("urllib.request.urlopen", side_effect=OSError("download attempted")):
                with self.assertRaisesRegex(OSError, "download attempted"):
                    helper.load_datasets(tmp)

    def test_too_few_metadata_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "row"):
            helper.prep_query(pd.DataFrame({"id": [1]}), pd.DataFrame({"x": [0, 1]}))

    def test_misordered_identifiers_are_rejected(self):
        info = pd.DataFrame({"isHit": [0, 1]}, index=["a", "b"])
        data = pd.DataFrame({"x": [1, 2]}, index=["b", "a"])
        with self.assertRaisesRegex(ValueError, "index"):
            helper.prep_query(info, data)

    def test_dimension_is_not_encoder_identity(self):
        data = pd.DataFrame([[1, 2]])
        self.assertIsNone(helper.match_encoder_key(data, {0: 2, 1: 2}))
        self.assertEqual(helper.match_encoder_key(data, {0: 2}, preset=0), 0)
        with self.assertRaises(ValueError):
            helper.match_encoder_key(data, {0: 2, 1: 3}, preset=1)

    def test_raw_comparison_requires_explicit_reference(self):
        x = np.eye(2)
        out = knn_predict_comparison(x, [0, 1], {3: x}, {0: x}, {0: [0, 1]},
                                     [dict(source="Q", clipn_key=3, query_data=x,
                                           query_meta=pd.DataFrame({"name": ["a", "b"]}))],
                                     output_path=None, k=1)
        self.assertTrue(out.raw_label.isna().all())
        self.assertTrue(out.raw_reference_key.isna().all())

    def test_extension_trains_on_anchors_but_projects_all_rows(self):
        x = {0: np.eye(2), 1: np.eye(2)}
        y = {0: np.array([0, 1]), 1: np.array([0, 1])}
        model = CLIPn(x, y, gpu="cpu")
        query = pd.DataFrame(np.eye(4))
        meta = pd.DataFrame({"Compound_Category": [None, "A", "unknown", "B"]})
        key, info, data, z = project_query_with_extension(
            model, x, y, model.predict(x), {"A": 0, "B": 1},
            meta, query, epochs=1, batch_size=2,
        )
        self.assertEqual(key, 2)
        pd.testing.assert_frame_equal(info, meta)
        pd.testing.assert_frame_equal(data, query)
        self.assertEqual(z.shape, (4, 10))
        self.assertTrue(np.isfinite(z).all())

    def test_unlabeled_query_needs_verified_encoder_or_anchors(self):
        x = {0: np.eye(2)}
        y = {0: np.array([0, 1])}
        net = CLIPn(x, y, gpu="cpu")
        info = pd.DataFrame({"Name": ["a", "b"]})
        args = (net, x, y, net.predict(x), {}, info, pd.DataFrame(x[0]))
        with self.assertRaisesRegex(ValueError, "Compound_Category"):
            project_query_with_extension(*args)
        np.testing.assert_array_equal(project_query_with_extension(*args, query_key=0)[3],
                                      net.predict(x)[0])

    def test_modified_deposited_csv_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "CLIPn_zenodo/raw_profiles/HCS13/0_meta_final.csv"
            p.parent.mkdir(parents=True)
            p.write_text("local data")
            with self.assertRaisesRegex(ValueError, "differs from Zenodo"):
                helper.load_datasets(tmp)
            self.assertEqual(p.read_text(), "local data")

    def test_holdout_is_per_dataset_and_no_deprecated_classifier(self):
        import warnings
        x = {0: np.eye(3), 1: np.eye(3), 2: np.eye(3)}
        y = {i: np.arange(3) for i in x}
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            mean, per_dataset = helper.evaluate_f1_dataset_holdout(x, y)
        self.assertEqual(mean, 1)
        np.testing.assert_array_equal(per_dataset, np.ones(3))

    def test_default_loader_location_is_independent_of_working_directory(self):
        expected = Path(helper.__file__).resolve().parents[1] / "data"
        with patch("functions.helper.ensure_examples", return_value=expected) as ensure, \
                patch("functions.helper.prepare_references", return_value=None):
            helper.load_datasets()
        self.assertEqual(Path(ensure.call_args.args[0]).resolve(), expected)

    def test_query_pipeline_respects_custom_indices(self):
        info = pd.DataFrame({"isHit": [1, 0, 1]}, index=["c", "d", "a"])
        data = pd.DataFrame({"x": [3, 4, 1]}, index=info.index)
        kept, inputs = helper.prep_query(info, data)
        self.assertEqual(len(kept), 2)
        self.assertEqual(inputs["x"].tolist(), [3, 1])
