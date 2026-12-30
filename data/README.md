# Reference and query data

The examples use a fixed public deposit, [Zenodo 13773117](https://doi.org/10.5281/zenodo.13773117). Corresponding CSVs are also available on [Figshare v2](https://doi.org/10.6084/m9.figshare.29061038.v2). All three notebooks use the same `data/` directory. The first call to the loader checks the requested CSV files even if this README is already present.

From the repository root, run the following code to prepare the inputs.

```python
from functions import helper
meta_paths, feature_paths, dataset_ids, overlap_categories = helper.load_datasets(dest_dir="data")
```

The loader streams the [archive](https://zenodo.org/records/13773117/files/CLIPn_zenodo.zip?download=1) (176,277,291 bytes), extracts only the 32 required CSVs, and checks the [SHA-256 manifest](../functions/example_files.json). An incomplete set is repaired without replacing existing files. A changed requested file raises an error. Move the changed file aside or supply custom paths explicitly.

For offline use, place the unmodified `CLIPn_zenodo.zip` in this directory or provide the extracted layout below. The archive MD5 published by Zenodo is `d4507fdcdee44129860286c162338471`.

```text
data/CLIPn_zenodo/raw_profiles/
├── HCS13/
│   ├── 0_feature_final.csv
│   ├── 0_meta_final.csv
│   ├── …
│   ├── 12_feature_final.csv
│   └── 12_meta_final.csv
├── RxRx3/
│   ├── RxRx3_feature_final.csv
│   └── RxRx3_meta_final.csv
└── Uncharacterized_compounds/
    ├── NCI_cpnData.csv
    ├── NCI_cpnInfo.csv
    ├── Prestwick_UTSW_cpnData.csv
    └── Prestwick_UTSW_cpnInfo.csv
```

Use dataset IDs 0–9 as public references and 10–12 as the in-house examples in Scenario 2. Replace the in-house paths with your own in `helper.prepare_references` when adapting the workflow. Keep a unique well key during alignment. Matching lengths or automatically generated integer indices cannot detect reordered rows.
