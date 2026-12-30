# Protocol for CLIP<sup>n</sup>

CLIP<sup>n</sup> integrates high-content screening (HCS) datasets in a shared latent space. In **transitive prediction**, an encoder maps a query profile into that space. A k-nearest neighbors (kNN) classifier then predicts its functional category using annotated reference profiles across datasets. This extends within-dataset prediction to screens with different feature spaces.

## Choose a workflow

| Notebook | Use case | Public example |
|---|---|---|
| [Scenario 1](scripts/scenario1.ipynb) | Train from scratch on several in-house screens | Treat 13 published screens as a collection, evaluate the latent space, and predict NCI and Prestwick/UTSW hit wells |
| [Scenario 2](scripts/scenario2.ipynb) | Combine in-house screens with public references and retrain | Combine datasets 0–9 with 10–12 as examples of in-house screens, then verify the saved model |
| [Scenario 3](scripts/scenario3.ipynb) | Predict with an existing reference, including on CPU | Fit an extension for RxRx3 and reuse encoder 4 for unlabeled Prestwick/UTSW hits |
| [Figure 5](scripts/ablation/README.md) | Test the effect of removing profiles or categories | Reproduce the 20-seed comparison and count-matched control |

For Scenario 2, we recommend at least five shared compound categories. Scenarios 1 and 2 use the same 13 public datasets in the supplied examples. Their full training runs each use 3,000 epochs. Scenario 3 only fits the new extension.

<details>
<summary>Choose a projection route for a new screen in Scenario 3</summary>

```mermaid
flowchart TD
    A["Verify the reference and align query rows"] --> B{"Do feature definitions, order and preprocessing match a trained encoder?"}
    B -->|Yes| C["Select that encoder explicitly"]
    B -->|No| D{"Are there labeled anchors with shared categories?"}
    D -->|Yes| E["Fit an extension on those anchors"]
    D -->|No| F["Obtain compatible reference features or shared labeled anchors"]
    C --> G["Project all query rows, including unlabeled wells"]
    E --> G
    G --> H["Predict categories by kNN in the shared space"]
```

</details>

## Set up the environment

Start in the repository root. The examples were tested with Python 3.9.24 and PyTorch 2.7.1+cu118. The first pip command below selects the CUDA 11.8 wheel. For CPU use, replace `cu118` with `cpu`. Install a compatible PyTorch build for other systems.

```bash
conda create -n clipn_env python=3.9 -y
conda activate clipn_env
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m ipykernel install --user --name clipn_env --display-name "CLIPn Protocol"
jupyter lab
```

Open a notebook in `scripts/` and select the **CLIPn Protocol** kernel. Run the cells in order from a fresh kernel. The notebooks accept either the root or `scripts/` as their working directory and use this checkout's `clipn/` and `clipn_extend/` packages. A separate installation of `clipn` is unnecessary.

The first run downloads the public examples from [Zenodo](https://doi.org/10.5281/zenodo.13773117). See [data preparation](data/README.md) for offline use and [query files](query_datasets/README.md) for the file layout. You can regenerate the [Figure 5 plot](results/ablation/figure5.pdf) directly from the bundled aggregate scores without downloading the data or training a model.

## Use the pretrained reference

Keep the following three files from the same revision together in [results](results/).

| File | Contents |
|---|---|
| [clipn.model](results/clipn.model) | PyTorch state dictionary with 13 registered encoders and the fixed logit scale |
| [z_clipn.pkl](results/z_clipn.pkl) | Ten-dimensional reference coordinates for 14,382 profiles in the `train` dictionary |
| [reference.json](results/reference.json) | Training settings, input fingerprint, shapes and file checksums |

Use only trusted checkpoints and pickles. A matching manifest detects accidental file mixing. The original 1,313-byte checkpoint in older revisions contained no encoder weights. Replace the old model and embeddings together and use the current local code. Reusing one file from a previous fit can mix coordinate systems.

To check a download, run the following commands from the repository root. The verification command loads the checkpoint strictly on CPU from two different initializations and reprojects all reference rows. File hashes and model keys must match exactly. The maximum allowed Euclidean distance per unit-normalized profile is 0.0005 to accommodate float32 rounding across CPU and CUDA. The verifier also requires identical CPU projections after the two initializations.

```bash
python -m scripts.verify_reference
python -m pytest -q
```

The test suite can run offline. Tests requiring the deposited CSV files are skipped until the examples are installed. Set `CLIPN_DATA_DIR` to the directory containing `CLIPn_zenodo/` for tests using another data location. To run the verifier with a different location, use `--data` and `--reference`.

## Prepare your own profiles

- Supply a numeric well-by-feature matrix and matched metadata for each screen. Align on a unique identifier such as a plate–well pair before dropping identifier columns from the feature matrix. Verify row order even when both files have the same length. Never truncate one table to match the other.
- Use harmonized `Compound_Category` labels for training. The examples keep categories present in at least two reference datasets and apply the same row mask to features and labels. Use consecutive integer dataset keys starting at 0.
- Reuse an encoder only after verifying the feature definitions, column order, units and preprocessing, including any fitted transformations. Passing `query_key` explicitly confirms this check. Equal dimensionality alone does not establish compatibility.
- For a different feature space, supply labeled anchors with categories shared with the reference. Set `query_key=None` to train the extension on those anchors, then project every query row in that feature space. An entirely unlabeled dataset requires a compatible trained encoder.
- kNN uses the majority vote of ten neighbors. The confidence score is the fraction of those neighbors voting for the predicted category. It is not a calibrated probability of correctness. Predictions are limited to categories represented in the reference library.

## Outputs and evaluation

Fresh notebook outputs go to `results/scenario1/`, `results/scenario2/` and `results/scenario3/` to protect the distributed pair. To reuse a new fit in Scenario 3, point `REFERENCE` to the corresponding directory and provide the same reference inputs in the same order.

Scenario 1 reports total variation distance (TVD) and dataset-holdout macro F1. With encoders already fitted, the classifier is trained on 12 datasets and evaluated on the remaining one. The 13 macro F1 values receive equal weight. Scenario 3 saves all predictions and a separate CSV for unlabeled query wells.

Figure 5 uses a separate training pool that excludes profiles matching the 74 validated compounds. Its accuracy measures retrospective performance on that selected panel. See the [experiment and score definitions](scripts/ablation/README.md), [per-run results](results/ablation/runs.csv) and [summary](results/ablation/summary.csv).

## Code and outputs

| Task | Implementation |
|---|---|
| Load example data and check row alignment | [Dataset loader](functions/datasets.py) |
| Train and restore encoders | [CLIPn model](clipn/model.py) and [reference file handling](functions/reference.py) |
| Project new screens and predict categories | [Extension encoder](clipn_extend/cell_clip.py) and [kNN functions](functions/lib.py) |
| Evaluate and visualize the integration | [Evaluation and plotting functions](functions/helper.py) |
| Inspect or reproduce the outputs | [Reference metrics and files](results/README.md) and [Figure 5 scripts](scripts/ablation/) |

## Citation

For the CLIP<sup>n</sup> method, see [Bao et al., Nature Biotechnology (2025)](https://doi.org/10.1038/s41587-025-02729-2). Please also cite the associated protocol when published.

## License

MIT License — Copyright (c) 2026 Bao Lab, Fudan University. See [LICENSE](LICENSE) for details.
