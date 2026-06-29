# Protocol for $CLIP^n$

This repository provides a protocol for applying $CLIP^n$ to high-content screening (HCS) datasets, including data preparation, scenario selection, model training, latent-space projection, and downstream evaluation.

It is designed to help users choose among three practical usage scenarios based on dataset scale, overlap with reference data, and computational resources.

## Overview

```mermaid
flowchart LR
    A["Prepare input datasets"] --> B["Choose application scenario"]
    B --> C["Run the corresponding notebook"]
    C --> D["Generate embeddings / predictions / plots"]
```

## Applications of the Method

![image-20260629114813778](assets/image-20260629114813778.png)

| Scenario | Best suited for | Key decision point | Recommended script |
|---|---|---|---|
| **Scenario 1**<br>In-house multi-dataset integration | Users with large-scale in-house HCS datasets | No public reference data are required; $CLIP^n$ is trained entirely on in-house datasets | `scripts/scenario1.ipynb` |
| **Scenario 2**<br>Retraining with public reference data | Users with limited in-house data who want to improve training using public datasets | At least **5 overlapping compound categories** with public datasets are recommended; GPU resources should be available | `scripts/scenario2.ipynb` |
| **Scenario 3**<br>Incremental integration without full retraining | Users who want to map a new dataset into an existing $CLIP^n$ reference space | Sufficient category overlap with the reference datasets is needed; suitable when only CPU resources are available | `scripts/scenario3.ipynb` |

## Before You Start

### Setting up the protocol environment

Create and activate the `clipn_env` conda environment, then install the required dependencies.

| Step | Command |
|---|---|
| Create environment | `conda create -n clipn_env python=3.9 cudatoolkit=11.8 -c pytorch -c nvidia -y` |
| Activate environment | `conda activate clipn_env` |
| Install dependencies | `pip install clipn jupyter scanpy anndata umap-learn matplotlib scikit-learn ipywidgets ipykernel openpyxl` |

`CRITICAL STEP`  
Replace `cudatoolkit=11.8` with a CUDA version compatible with your system if needed.

## Expected Inputs

Each dataset is expected to contain **two matched files** stored in the same folder:

| File | Description |
|---|---|
| `datasetX_feature.csv` | A numerical **Well × Feature** matrix, where rows correspond to wells and columns correspond to morphological feature dimensions |
| `datasetX_meta.csv` | A metadata table aligned **row-wise** with the feature matrix and containing the biological annotation for each sample |

### Feature matrix requirements

The feature matrix may contain:

- explainable hand-crafted features
- principal components
- deep-learning-derived feature representations

### Metadata requirements

The metadata table must include:

- `Compound_Category` — the anchor label used for contrastive learning, such as **Mechanism of Action (MoA)**, pathway, or another biologically meaningful functional category

The metadata table is also recommended to include:

- a unique identifier column, such as `Compound_Name` or `Well_ID`, to support traceability and downstream analysis

## Protocol Workflows

### Scenario 1. In-house multi-dataset integration

**Recommended script**  
`scripts/scenario1.ipynb`

```mermaid
flowchart LR
    A["Load multiple in-house datasets"] --> B["Organize features and labels into dictionary format"]
    B --> C["Train $CLIP^n$ from scratch"]
    C --> D["Generate latent embeddings"]
    D --> E["Visualize and evaluate the integrated latent space"]
    E --> F["Save model and embeddings"]
```

**Expected outputs**

- a trained $CLIP^n$ model
- latent embeddings for each in-house dataset
- downstream visualizations such as UMAP plots
- evaluation results such as TVD, F1, or KNN-based predictions
- saved outputs in `results/`

### Scenario 2. Retraining with public reference data

**Recommended script**  
`scripts/scenario2.ipynb`

```mermaid
flowchart LR
    A["In-house data"] --> C["Label harmonization"]
    B["Public reference data"] --> C
    C --> D["Merged $CLIP^n$ training set"]
    D --> E["$CLIP^n$ retraining"]
    E --> F["Performance evaluation"]
```

**Expected outputs**

- a retrained $CLIP^n$ model built from both in-house and public datasets
- latent embeddings for all included datasets
- an updated integrated reference space
- saved model weights and embeddings for future reuse

### Scenario 3. Incremental integration without full retraining

**Recommended script**  
`scripts/scenario3.ipynb`

```mermaid
flowchart LR
    A["Load pretrained $CLIP^n$ model"] --> B["Load new query dataset"]
    B --> C["Check feature dimension compatibility"]
    C -->|Matched| D["Directly project query data"]
    C -->|Mismatched| E["Use CLIPn_extend"]
    D --> F["Project onto reference latent space"]
    E --> F
    F --> G["Annotation / visualization"]
```

**Expected outputs**

- latent embeddings for the new query dataset projected into the pretrained $CLIP^n$ reference space
- direct projection results when feature dimensions are matched
- `CLIPn_extend`-based projection results when feature dimensions are mismatched
- query-to-reference comparison and annotation outputs
- visualization outputs for query placement in latent space

## Repository Structure

```text
code/
|- clipn/          # Core CLIPn model implementation
|- clipn_extend/   # Extension model for new query datasets
|- functions/      # Utilities for evaluation, plotting, KNN prediction, and latent-space analysis
|- results/        # Saved model weights, embeddings, and downstream analysis outputs
|- scripts/        # Jupyter notebooks for experiments, result generation
```

## Main Code Modules

| Module | Description |
|---|---|
| `clipn/model.py` | Main CLIPn model for training, latent-space alignment, and embedding inference |
| `clipn_extend/cell_clip.py` | Extension module for projecting new datasets with unmatched feature dimensions |
| `functions/helper.py` | Utilities for evaluation, UMAP visualization, and query projection analysis |
| `functions/lib.py` | Utilities for KNN prediction, confidence estimation, and prediction comparison |

## Visual Project Page

## Citation

If you use this repository, please cite the associated manuscript and supplementary materials included here.
