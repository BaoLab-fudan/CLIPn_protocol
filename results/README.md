# CLIPn reference files and results

Download [the encoder weights](clipn.model), [the reference embeddings](z_clipn.pkl) and [the manifest](reference.json) from the **same revision**. Keep the filenames and run `python -m scripts.verify_reference` from the repository root. The verifier needs the [public reference profiles](../data/README.md). Use only trusted model files.

| Workflow | Reference | Evaluation |
|---|---|---|
| [Scenarios 1–3](../README.md) | 13 encoders, 36 shared categories, 14,382 profiles, 10 latent dimensions | Mean dataset-holdout macro F1 0.6617 and mean TVD 0.3887 |
| [Figure 5](../scripts/ablation/README.md) | 13,674 training profiles and 8,773 kNN reference profiles before removal | At 0% removal, 70/74 selected compounds and 122/140 validated wells were correctly classified |

## Reference diagnostics

The distributed model was retrained with seed 42 for 3,000 epochs and 84,000 optimizer updates. The checkpoint contains 13,075,970 encoder parameters, stored in 104 weight and bias tensors, plus the fixed logit scale. Replacing the old empty checkpoint requires its matching embeddings and manifest too.

[Per-dataset metrics](reference_metrics.csv) use the fixed embeddings from this fit. Macro F1 gives equal weight to each of the 13 classifier holdouts. For TVD, each profile contributes equally. The local distribution of datasets among 100 nearest neighbors is compared with the dataset frequencies for that profile's category. The following cell reproduces the table after the evaluation step in [Scenario 1](../scripts/scenario1.ipynb).

```python
sizes = [len(y[i]) for i in dataset_ids]
per_dataset = np.split(tvd_per_sample, np.cumsum(sizes)[:-1])
pd.DataFrame({
    "dataset": dataset_ids,
    "n_reference": sizes,
    "macro_f1": f1_each,
    "mean_tvd": [values.mean() for values in per_dataset],
}).to_csv(OUT / "reference_metrics.csv", index=False)
```

## Figure 5

The ablation excludes profiles matching the validated compounds before any model is fitted. The supplied [aggregate scores](ablation/runs.csv) cover one shared baseline and 240 nonzero conditions. The [summary](ablation/summary.csv) reports compound and well accuracy across all 20 removal seeds at each nonzero level. The [crossed analysis](ablation/crossed.csv) changes the training and kNN pools separately. Run `python -m scripts.ablation plot` to regenerate the [PDF](ablation/figure5.pdf) and [SVG](ablation/figure5.svg) without retraining.
