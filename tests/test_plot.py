from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import pandas as pd


class PlotTests(unittest.TestCase):
    def test_vector_text_and_shared_baseline(self):
        from scripts.ablation.plot import render
        source = Path(__file__).resolve().parents[1] / "results/ablation"
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "runs.csv").write_bytes((source / "runs.csv").read_bytes())
            render(folder)
            svg = ElementTree.parse(folder / "figure5.svg")
            words = [node.text for node in svg.findall(".//{*}text")]
            for text in ("Profile removal", "Category removal", "Matched profile removal",
                         "Compound-level accuracy (%)", "Removal level, p (%)"):
                self.assertIn(text, words)
            self.assertEqual(words.count("Original"), 2)
            self.assertFalse(svg.findall(".//{*}image"))
            self.assertFalse(any(line.rstrip() != line
                                 for line in (folder / "figure5.svg").read_text().splitlines()))
            self.assertTrue((folder / "figure5.pdf").read_bytes().startswith(b"%PDF"))
            runs = pd.read_csv(folder / "runs.csv")
            runs.iloc[:-1].to_csv(folder / "runs.csv", index=False)
            with self.assertRaises(ValueError):
                render(folder)
