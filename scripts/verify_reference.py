"""Reproject the complete reference on CPU after two independent initializations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from functions.datasets import ensure_examples
from functions.reference import check_projection, load_reference, training_data

ROOT = Path(__file__).resolve().parents[1]


def verify(data_dir, reference_dir):
    root = ensure_examples(data_dir) / "HCS13"
    meta = {i: root / f"{i}_meta_final.csv" for i in range(13)}
    features = {i: root / f"{i}_feature_final.csv" for i in range(13)}
    x, y, mapping = training_data(meta, features)
    restored = []
    errors, row_distances = [], []
    for seed in (42, 43):
        torch.manual_seed(seed)
        model, z = load_reference(x, y, mapping, reference_dir, device="cpu")
        projections = model.predict(x)
        restored.append(np.vstack([projections[i] for i in sorted(x)]))
        row_distances.extend(check_projection(z[i], projections[i], i) for i in x)
        errors.append(max(float(np.abs(projections[i] - z[i]).max()) for i in x))
    np.testing.assert_array_equal(restored[0], restored[1])
    return {
        "datasets": len(x), "rows": len(restored[0]), "latent_dim": model.latent_dim,
        "categories": len(mapping), "state_tensors": len(model.model.state_dict()),
        "encoder_parameters": sum(p.numel() for p in model.model.encoders.parameters()),
        "cpu_vs_saved_max_abs_diff": max(errors),
        "cpu_vs_saved_max_row_l2": max(row_distances),
        "across_seeds_max_abs_diff": float(np.abs(restored[0] - restored[1]).max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--reference", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.reference), indent=2))
