"""Train each Figure 5 model independently. No weights are reused across arms."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from clipn import CLIPn
from functions.reference import set_seed
from .design import TRAIN_SEED, EPOCHS, BATCH_SIZE


def fit(study, job, mask, path, device="cuda:0"):
    """Save pooled projections in original reference order for both library conditions."""
    if job.train_seed != TRAIN_SEED or hashlib.sha256(mask.tobytes()).hexdigest() != job.mask_sha256:
        raise ValueError(f"Unexpected training seed or removal mask for {job.key}")
    if path.exists():
        raise FileExistsError(path)
    x, y = {}, {}
    for i, sl in study.slices.items():
        x[i] = study.features[i][mask[sl]]
        y[i] = study.ids[sl][mask[sl]]
    set_seed(TRAIN_SEED)
    model = CLIPn(x, y, latent_dim=10, gpu=device)
    init = hashlib.sha256()
    for param in model.model.encoders.parameters():
        init.update(param.detach().cpu().numpy().tobytes())
    losses = model.fit(x, y, lr=1e-6, epochs=EPOCHS, batch_size=BATCH_SIZE)
    if len(losses) != job.steps_per_epoch * EPOCHS or not np.isfinite(losses).all():
        raise ValueError(f"Incomplete or non-finite training loss for {job.key}")
    model.model.eval()

    def project(pool):
        return np.vstack([model.predict({i: study.features[i][pool[sl]]})[i]
                          for i, sl in study.slices.items() if pool[sl].any()])

    retained = project(mask & study.support)
    hits = np.vstack([model.predict({i: data})[i] for i, data in study.queries.items()])
    full = project(study.eligible & study.support)
    if not all(np.isfinite(z).all() for z in (retained, hits, full)):
        raise ValueError(f"Non-finite embeddings for {job.key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez_compressed(tmp, key=job.key, train=mask, hit=hits, retained=retained, full=full,
                            train_seed=TRAIN_SEED, remove_seed=int(job.remove_seed) if job.p else -1,
                            init_sha256=init.hexdigest(), torch_version=str(torch.__version__),
                            epochs=EPOCHS, steps=len(losses), final_loss=losses[-1],
                            epoch_loss=np.asarray(losses)[job.steps_per_epoch - 1::job.steps_per_epoch])
    Path(tmp.name).replace(path)
