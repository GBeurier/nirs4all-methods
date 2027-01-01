# Missing-aware NIPALS imputation comparison

The 4 December 2026 study of Methods 1.6.0 compared two ways to fill
missing calibration predictors before SIMPLS. It does not test the current
missing-aware loading calculation.

One chain estimated column means on calibration samples using
`SimpleImputer(strategy="mean")`. The other used rank-two matrix completion
with `softImpute` and `lambda=0`. Both used the same response imputation,
held-out inputs and centred, unscaled `pls::plsr` fit. The table divides the RMS difference of the predictions by the RMS
of the predictions from the mean-imputation chain. The ratio has no
acceptance threshold.

| Seed | Calibration samples × features | Held-out samples | Components | Relative RMSE between external chains |
| --- | ---: | ---: | ---: | ---: |
| `5513` | 73 × 9 | 16 | 1 | 0.107244 |
| `6041` | 58 × 15 | 16 | 3 | 0.094974 |

See the [comparison driver](https://github.com/GBeurier/nirs4all-methods/blob/a05aa3738/benchmarks/cross_binding/qualify_model_observations.py)
at the study revision for the data generation and missing-value sampling.
The current driver compares against mixOmics and records matrix completion
as a separate calculation. In the current
[missing-aware NIPALS](../methods/missing_aware_nipals.md) calculation,
only observed cells enter the final loadings. The `mixomics` preset
retains the package convention.
