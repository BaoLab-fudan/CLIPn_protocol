# Query inputs

The supplied notebooks read [public files](../data/README.md) directly under `data/CLIPn_zenodo/raw_profiles/`. No files need to be renamed or copied here. This directory is available for your own data.

| Source | Feature table | Metadata | Mapping |
|---|---|---|---|
| NCI | `Uncharacterized_compounds/NCI_cpnData.csv` | `NCI_cpnInfo.csv` in the same folder | Encoder 3, 460 features |
| Prestwick/UTSW | `Uncharacterized_compounds/Prestwick_UTSW_cpnData.csv` | `Prestwick_UTSW_cpnInfo.csv` in the same folder | Encoder 4, 452 features |
| RxRx3 | `RxRx3/RxRx3_feature_final.csv` | `RxRx3/RxRx3_meta_final.csv` | New extension, 128 features |

The two `cpnData` tables have no header. The example filters metadata and features together on `isHit == 1`, retaining 398 NCI and 164 Prestwick/UTSW wells. The RxRx3 feature file has a header and no index column. Preserve `feature_0` through `feature_127`. Each output `source_row` is the original zero-based row number before filtering.

Scenario 1 compares raw and latent predictions for the two mapped screens. Scenario 3 demonstrates one new feature space and one compatible screen. Its extension uses 1,447 overlapping RxRx3 rows for fitting and projects all 1,494 rows. The 47 remaining rows have labels absent from the reference. Their predictions can only use reference categories. The 164 Prestwick/UTSW hit wells have no category labels and are also saved in `uncharacterized_predictions.csv`.

For custom files, align features and metadata by unique sample IDs before filtering. Pass an explicit encoder key only if feature definitions, ordering and preprocessing are compatible. Otherwise, train an extension on shared labeled anchors. Include missing labels for the uncharacterized wells in the same feature space. The extension will project those wells after fitting.
