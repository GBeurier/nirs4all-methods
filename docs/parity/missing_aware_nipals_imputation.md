# Missing-aware NIPALS imputation comparison

The independent reference runs scikit-learn 1.4.2 `SimpleImputer(strategy="mean")` followed by R `pls::plsr` 2.8-5 (centered, unscaled SIMPLS). The imputer learns predictor means on calibration samples and applies them to held-out predictors. The measured native comparison passes on both scenarios, with maximum relative RMSE of `1.70e-14` and tolerance `1e-8`.

**External warning.** The secondary reference chain uses R `softImpute` 1.4-3 rank-two matrix completion (`lambda=0`) for the calibration predictors and the same R SIMPLS fit. Both chains use the same response imputation and held-out inputs. The following differences illustrate the sensitivity to the calibration imputation policy. They are informational and carry no pass/fail threshold.

| Seed | Calibration samples × features | Held-out samples | Components | Relative RMSE between external chains |
| --- | ---: | ---: | ---: | ---: |
| `5513` | 73 × 9 | 16 | 1 | 0.107244 |
| `6041` | 58 × 15 | 16 | 3 | 0.094974 |

The [live comparison driver](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/qualify_model_observations.py) gives the input generation, missing-value sampling, parameters and library versions. The comparison table on the [method page](../methods/missing_aware_nipals.md) links the measured runs in qualified documentation builds.
