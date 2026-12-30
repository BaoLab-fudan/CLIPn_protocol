import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NotebookTests(unittest.TestCase):
    def source(self, number):
        path = ROOT / "scripts" / f"scenario{number}.ipynb"
        cells = json.loads(path.read_text())["cells"]
        return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")

    def test_shared_reference_inputs(self):
        for number in (1, 2, 3):
            code = self.source(number)
            compile(code, f"scenario{number}", "exec")
            self.assertIn("helper.load_datasets(", code)
            self.assertIn("training_data(", code)
            self.assertNotIn("../../data", code)

    def test_extension_predicts_unlabeled_queries(self):
        code = self.source(3)
        for step in ("load_reference(", "project_query_with_extension(", "knn_predict(",
                     "plot_moa_projection(", "source_row"):
            self.assertIn(step, code)
        self.assertNotIn("strict=False", code)
        self.assertNotIn("min(len(", code)
