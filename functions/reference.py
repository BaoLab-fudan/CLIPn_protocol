"""Shared training inputs and paired CLIPn checkpoint/embedding I/O."""
import hashlib
import json
from pathlib import Path
import pickle
import random
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from clipn import CLIPn
from .datasets import check_alignment, sha256


def training_data(meta_paths, feature_paths):
    """Keep categories seen in at least two datasets and apply the same mask to X and y."""
    ids = list(range(len(meta_paths)))
    if sorted(meta_paths) != ids or sorted(feature_paths) != ids:
        raise ValueError("Reference keys must be consecutive integers starting at 0.")
    labels = {i: pd.read_csv(meta_paths[i])["Compound_Category"] for i in ids}
    counts = pd.Series([v for s in labels.values() for v in s.dropna().unique()]).value_counts()
    category_map = {v: i for i, v in enumerate(counts[counts > 1].index)}
    x, y = {}, {}
    for i in ids:
        data = pd.read_csv(feature_paths[i])
        check_alignment(labels[i], data)
        keep = labels[i].isin(category_map)
        x[i] = data.loc[keep].to_numpy(dtype=np.float32)
        y[i] = labels[i].loc[keep].map(category_map).to_numpy(dtype=np.int64)
        if not len(y[i]) or not np.isfinite(x[i]).all():
            raise ValueError(f"Dataset {i} needs shared labels and finite feature values.")
    return x, y, category_map


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def input_digest(x, y, category_map):
    """Bind row order, float32 values, feature order and class assignments."""
    h = hashlib.sha256(json.dumps(category_map, sort_keys=True).encode())
    for i in sorted(x):
        h.update(str((i, x[i].shape, y[i].shape)).encode())
        h.update(np.asarray(x[i], dtype="<f4").tobytes())
        h.update(np.asarray(y[i], dtype="<i8").tobytes())
    return h.hexdigest()


def train_reference(x, y, category_map, directory, device=None, *, seed=42,
                    latent_dim=10, epochs=3000, lr=1e-6, batch_size=512):
    """Train once and write a matched model, reference projection and manifest."""
    set_seed(seed)
    model = CLIPn(x, y, latent_dim=latent_dim, gpu=device)
    losses = model.fit(x, y, epochs=epochs, lr=lr, batch_size=batch_size)
    model.model.eval()
    z = model.predict(x)
    if not losses or not np.isfinite(losses).all() or not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("Training failed or produced non-finite results.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp)
        weights = staged / "clipn.model"
        embeddings = staged / "z_clipn.pkl"
        torch.save({k: v.cpu() for k, v in model.model.state_dict().items()}, weights)
        with embeddings.open("wb") as out:
            pickle.dump({"train": z}, out, protocol=4)
        config = {
            "seed": seed, "latent_dim": latent_dim, "epochs": epochs, "lr": lr,
            "batch_size": batch_size, "steps": len(losses), "final_loss": losses[-1],
            "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__,
            "input_sha256": input_digest(x, y, category_map),
            "reference_shapes": [list(x[i].shape) for i in sorted(x)],
            "files": {p.name: sha256(p) for p in (weights, embeddings)},
        }
        manifest = staged / "reference.json"
        manifest.write_text(json.dumps(config, indent=2) + "\n")
        for path in (weights, embeddings, manifest):
            path.replace(directory / path.name)
    return model, z, losses


def check_projection(expected, actual, dataset):
    """Compare unit vectors individually across float32 CPU and CUDA matrix kernels."""
    if expected.shape != actual.shape or actual.ndim != 2:
        raise ValueError(f"Reference projection shape differs for dataset {dataset}.")
    # Use a per-profile L2 bound, including near-zero coordinates. A distance
    # of 5e-4 between unit vectors corresponds to a cosine of 0.999999875.
    error = np.linalg.norm(expected.astype(np.float64) - actual, axis=1)
    if not np.isfinite(error).all() or np.any(error > 5e-4):
        raise ValueError(f"Reference projection differs for dataset {dataset} (max L2 {error.max():.6g}).")
    return float(error.max())


def load_reference(x, y, category_map, directory, device="cpu"):
    """Strictly restore a trusted reference and reproject every row to verify the pair."""
    directory = Path(directory)
    config = json.loads((directory / "reference.json").read_text())
    if input_digest(x, y, category_map) != config["input_sha256"]:
        raise ValueError("Reference input order, labels or features differ from training.")
    for name in ("clipn.model", "z_clipn.pkl"):
        if sha256(directory / name) != config["files"][name]:
            raise ValueError(f"Reference checksum mismatch for {name}. Restore all three files together.")
    model = CLIPn(x, y, latent_dim=config["latent_dim"], gpu=device)
    state = torch.load(directory / "clipn.model", map_location=device, weights_only=True)
    model.model.load_state_dict(state, strict=True)
    model.model.eval()
    # Load pickles only from trusted sources. A local manifest checks pair consistency.
    with (directory / "z_clipn.pkl").open("rb") as handle:
        z = pickle.load(handle)["train"]
    if set(z) != set(x):
        raise ValueError("Reference projection has unexpected dataset keys.")
    for i, result in model.predict(x).items():
        check_projection(z[i], result, i)
    return model, z
