# `missing_aware_nipals` — Missing-aware NIPALS

_Group_: **Missing data**

## Description

Latent regression with column-mean imputation learned on the calibration partition and a centered, unscaled SIMPLS fit.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components requested |

## Explanations

### Bibliographic source

Walczak, B. & Massart, D. L. (2001). *Dealing with missing data: Part I and Part II*. Chemometrics and Intelligent Laboratory Systems 58(1), 15--27 and 29--42. DOIs [10.1016/S0169-7439(01)00131-9](https://doi.org/10.1016/S0169-7439(01)00131-9) and [10.1016/S0169-7439(01)00132-0](https://doi.org/10.1016/S0169-7439(01)00132-0).

### Mathematical principle

The implementation estimates each predictor and response mean using finite calibration values, with zero used for a column with no finite observations. A missing entry contributes zero after centering. The centered matrices enter SIMPLS. At prediction, missing predictors use the stored calibration means.

### Appropriate uses

Latent regression when predictor matrices contain scattered missing entries and complete-case deletion is undesirable.

### Limits and validation

Column means capture the location of each predictor. Matrix completion uses the joint low-rank structure of the calibration predictors, so the two policies can give different predictions on the same held-out spectra.

### Implementation

`n4m_estimators_missing_aware_nipals_fit` and the generic regressor role `models.specialized.missing_aware_nipals` use the same calibration and prediction implementation.

### Sources and provenance

Current implementation in [extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_missing_aware_nipals_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L326). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`missing_aware_nipals(formula, data, ncomp = 2L, na.action = stats::na.pass)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`missing_aware_nipals(X, Y, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/missing_aware_nipals.m).

The source signature has additional required inputs, so no example call is fabricated.

### Native comparison protocol

The independent reference runs scikit-learn 1.4.2 `SimpleImputer(strategy="mean")` followed by R `pls::plsr` 2.8-5 (centered, unscaled SIMPLS). The imputer learns predictor means on calibration samples and applies them to held-out predictors. The measured native comparison passes on both scenarios, with maximum relative RMSE of `1.70e-14` and tolerance `1e-8`.

**External warning.** The third-party chain uses R `softImpute` 1.4-3 rank-two matrix completion (`lambda=0`) for the calibration predictors and the same R SIMPLS fit. Both chains use the same response imputation and held-out inputs. The following differences illustrate the sensitivity to the calibration imputation policy. They are informational and carry no pass/fail threshold.

| Seed | Calibration samples × features | Held-out samples | Components | Relative RMSE between external chains |
| --- | ---: | ---: | ---: | ---: |
| `5513` | 73 × 9 | 16 | 1 | 0.107244 |
| `6041` | 58 × 15 | 16 | 3 | 0.094974 |

The [live comparison driver](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/qualify_model_observations.py) gives the input generation, missing-value sampling, parameters and library versions. The comparison table below links the measured runs in qualified documentation builds.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
