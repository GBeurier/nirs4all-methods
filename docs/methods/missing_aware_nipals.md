# `missing_aware_nipals` — Missing-aware NIPALS

_Group_: **Missing data** · _Registry tolerance_: `1e-08`

## Description

Missing-aware NIPALS PLS (§13)

> **Registry note** — Centered, unscaled R `pls::plsr` on complete inputs. The held-out model-observation profile exercises missing data and compares two imputation policies.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |

## Explanations

### Bibliographic source

Walczak, B. & Massart, D. L. (2001). *Dealing with missing data: Part I and Part II*. Chemometrics and Intelligent Laboratory Systems 58(1), 15--27 and 29--42. DOIs [10.1016/S0169-7439(01)00131-9](https://doi.org/10.1016/S0169-7439(01)00131-9) and [10.1016/S0169-7439(01)00132-0](https://doi.org/10.1016/S0169-7439(01)00132-0).

### Mathematical principle

The finite calibration values define a mean for each predictor and response. An empty column uses zero. Missing entries contribute zero to the centered matrices used by SIMPLS. At prediction, missing predictors use the stored calibration means.

### Appropriate uses

Latent regression when predictor matrices contain scattered missing entries and complete-case deletion is undesirable.

### Limits and validation

Column-mean imputation captures predictor location. Matrix completion uses low-rank joint structure, and the two policies can give different held-out predictions.

### Implementation

`n4m_estimators_missing_aware_nipals_fit` and the generic regressor role use the same kernel. The generic role defaults to two components. The held-out reference uses scikit-learn `SimpleImputer` and R `pls::plsr`. The [imputation comparison](../parity/missing_aware_nipals_imputation.md) gives the protocol and the measured effect of replacing calibration means with rank-two `softImpute` matrix completion.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_missing_aware_nipals_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L326). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`missing_aware_nipals(formula, data, ncomp = 2L, na.action = stats::na.pass)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`missing_aware_nipals(X, Y, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/missing_aware_nipals.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — Centered, unscaled SIMPLS on complete inputs. The separate held-out profile qualifies mean imputation and records the external softImpute discrepancy.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)