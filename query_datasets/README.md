# Query Datasets

This directory holds the query compound datasets used in the protocol notebooks.

## Expected Files

Each query dataset consists of two matched files:

| File | Description |
|---|---|
| `{name}_cpnInfo.csv` | Metadata table with at least `Compound_Name`, `Compound_Category`, and optionally `isHit` columns |
| `{name}_cpnData.csv` | Numerical **Well × Feature** matrix aligned row-wise with the metadata |

## Datasets Used in the Notebooks

### Scenario 1 (`scripts/scenario1.ipynb`)

| File | Source |
|---|---|
| `NCI_cpnInfo.csv` | NCI compound metadata |
| `NCI_cpnData.csv` | NCI HCS feature profiles |
| `Prestwick_UTSW_cpnInfo.csv` | Prestwick UTSW compound metadata |
| `Prestwick_UTSW_cpnData.csv` | Prestwick UTSW HCS feature profiles |

### Scenario 3 (`scripts/scenario3.ipynb`)

| File | Source |
|---|---|
| `RxRx3_cpnInfo.csv` | RxRx3 compound metadata |
| `RxRx3_cpnData.csv` | RxRx3 HCS feature profiles |
| `Prestwick_UTSW_cpnInfo.csv` | Prestwick UTSW compound metadata |
| `Prestwick_UTSW_cpnData.csv` | Prestwick UTSW HCS feature profiles |

## Obtaining the Data

These query datasets are available via the Zenodo repository associated with the original CLIPn publication:

> Bao, F. et al. Transitive prediction of small-molecule function through alignment of high-content screening resources. *Nat. Biotechnol.* (2025). https://doi.org/10.1038/s41587-025-02729-2

Download link: https://zenodo.org/records/13773117

After downloading and extracting, place the relevant `*_cpnInfo.csv` and `*_cpnData.csv` files into this directory before running the notebooks.

## Using Your Own Query Data

You may substitute your own datasets. Update the file paths in the notebook cells accordingly, and ensure:
- `Compound_Category` column is present in the metadata for extension encoder training (Scenario 3)
- Feature dimensions are documented (needed to match encoder branches)
