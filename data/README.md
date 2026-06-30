# Data Directory

Reference datasets are auto-downloaded here by the `helper.load_datasets()` function in Scenario 2, or by running:

```python
from functions import helper
meta_paths, feature_paths, dataset_ids, overlap_categories = helper.load_datasets(dest_dir="./data")
```

This downloads the CLIPn Zenodo archive (~several GB) from:
https://zenodo.org/records/13773117

The extracted structure will be:

```
data/
└── CLIPn_zenodo/
    └── raw_profiles/
        └── HCS13/
            ├── 0_feature_final.csv
            ├── 0_meta_final.csv
            ├── 1_feature_final.csv
            ├── 1_meta_final.csv
            ...
            └── 12_meta_final.csv
```

Datasets 0–9 are public reference datasets; datasets 10–12 are the in-house example datasets used in Scenario 1.
