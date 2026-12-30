# Figure 5. Reference size and category coverage

The experiment tests how removing labeled reference profiles changes transitive prediction for uncharacterized compounds. It evaluates a **selected, experimentally validated panel** from the NCI and Prestwick/UTSW screens. These retrospective estimates depend on this panel, the reference library and a fixed training seed. They do not measure prospective performance or variation across training seeds.

## Reproduce the result

Run the commands in the [repository environment](../../README.md) from the repository root.

**Draw from the included scores.** This reads [runs.csv](../../results/ablation/runs.csv), checks the complete design and calculates the mean and distribution at each level. No checkpoint, manuscript file or raw dataset is needed.

```bash
python -m scripts.ablation plot
```

The command writes [figure5.pdf](../../results/ablation/figure5.pdf) and [figure5.svg](../../results/ablation/figure5.svg) with vector shapes and editable text. It uses 6 pt Arial when available, then Liberation Sans or DejaVu Sans. The line markers are means at the original x-coordinates. Adjacent boxes span the first and third quartiles with a median line and minimum-to-maximum whiskers. The dot at 0% is a single shared baseline. Nonzero levels use all 20 removal seeds. Sample SDs use the denominator 19 and are expressed in percentage points.

**Rebuild the design or retrain.** Keep new outputs separate from the supplied results. The full experiment requires 241 fits and 11,664,000 optimizer updates. It can take several GPU days. Planning alone loads the examples and constructs the masks without training.

```bash
python -m scripts.ablation plan --out results/ablation-reproduction
CUDA_VISIBLE_DEVICES=0 python -m scripts.ablation train --out results/ablation-reproduction
python -m scripts.ablation score --out results/ablation-reproduction
python -m scripts.ablation plot --out results/ablation-reproduction
```

For a targeted check, pass one or more keys from `design.csv` to `train`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.ablation train --out results/ablation-reproduction \
    --keys s42_baseline_00 s53_category_80 s53_profile_80 s53_matched_80
```

The training command checks existing archives and skips completed fits. Use disjoint keys if running several processes. Scoring requires every fit and rejects incomplete results. Each compressed file in `fits/` contains the sampled training mask, projections, seeds and loss history. Use `--data` for a different data directory and `--runs` for an alternate directory of fit archives. Numerical training results can depend on hardware and library versions.

## Inputs and selection

- The 13 HCS13 references, NCI queries and Prestwick/UTSW queries come from the [published data](../../data/README.md). The row lists below apply only to this exact CSV order, which is checked against SHA-256 hashes.
- [library_rows.csv](inputs/library_rows.csv) lists 9,481 zero-based reference indices in the original kNN support used for [Bao et al., Figure 4f](https://doi.org/10.1038/s41587-025-02729-2). Indices run across the concatenated HCS13 screens in order 0–12.
- [validated_rows.csv](inputs/validated_rows.csv) records the public query source, original zero-based row before hit filtering, and assigned validation category. It contains no model predictions. The panel has 140 wells from 74 compounds, drawn from 562 hit wells. It follows the original validation subset with 40 tubulin polymerization inhibitors, 27 DNA inhibitors, three proteasome inhibitors, three mTOR inhibitors and one compound labeled as an HSP inhibitor in the primary screen. That compound passed the mTOR pS6 assay, which did not independently establish HSP inhibition.
- Matching normalized compound names are excluded from all training and reference sets before sampling. This removes 708 reference profiles, leaving 13,674 training profiles and 8,773 eligible kNN profiles at baseline. The standard Scenario 1–3 model was trained on all 14,382 profiles and is never used for Figure 5 scoring.

## Sampling and fitting

The removal seeds are 48 through 57 plus 274120, 352015, 355209, 583238, 641752, 666369, 692945, 912061, 920070 and 991419. Within each seed and strategy the retained sets are nested across 20%, 40%, 60% and 80%. The percentage is a nominal removal level. The realized number of retained profiles can differ between strategies.

| Strategy | Removal rule |
|---|---|
| Profile removal | Within each dataset–category block of size n, permute the wells and remove the first floor(n × p/100), leaving at least one profile. |
| Category removal | Draw one uniform random score per dataset–category block. Remove the whole block when its score is below p/100. If a dataset would become empty, keep its highest-scoring block. A category can disappear from all datasets. |
| Matched profile removal | Keep at least one profile per eligible block and preserve the eligible library blocks. Sample individual profiles to match both the pooled training count and the pooled kNN count for category removal at that seed and level. Local counts may differ when coverage or nesting requires redistribution. |

Each fit starts from training seed 42 with a 10-dimensional latent space, 3,000 epochs, batch size 512, and learning rate 1e-6. The observed optimizer step counts match within each of the 80 category/control pairs. The shared 0% fit has no removal seed.

## Evaluation

For each hit well, ten-neighbor Euclidean kNN votes over retained reference labels. A compound is correct if at least one of its validated wells receives its assigned category. Of the 74 compounds, 37 contributed one well, 14 contributed two, 21 contributed three and two contributed six. A compound with more wells has more opportunities to meet this criterion. Well accuracy counts each of the 140 validated wells individually. A missing true category counts as a failure in both primary denominators. Conditional accuracy uses only wells or compounds with a category still represented in the library.

- [runs.csv](../../results/ablation/runs.csv) contains the per-run counts, seed assignments, mask digests, coverage and accuracy for both endpoints.
- [summary.csv](../../results/ablation/summary.csv) gives means, sample SDs, extrema and accuracy quartiles. A missing baseline SD denotes a single fit.
- [crossed.csv](../../results/ablation/crossed.csv) crosses full or reduced training with full or reduced kNN support. A uses full training and full support, B uses full training and reduced support, C uses reduced training and full support, and D uses reduced training and reduced support. Full means after compound exclusion. Removed reference profiles are reprojected with the reduced-training model for C. Comparing A with C holds support fixed, while comparing C with D holds the fitted model fixed. This diagnostic separates changes associated with fitting and library availability without treating either difference as a direct measure of alignment quality.
