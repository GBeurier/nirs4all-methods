# `boosting_pls` — Boosting PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`

## Description

Boosting PLS (§20)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_estimators` | `int` | `10` | registry benchmark cell value |
| `learning_rate` | `float` | `0.1` | registry benchmark cell value |

## Explanations

### Bibliographic source

Friedman, J. H. (2001). *Greedy function approximation: a gradient boosting machine*. Annals of Statistics 29(5), 1189–1232. — adapted for PLS as a base learner. Verified primary link: [https://doi.org/10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451).

### Mathematical principle

Each round fits a linear PLS model to the current residual and adds its coefficient matrix, scaled by the learning rate, to the ensemble coefficient matrix. Algebraically, a sum of these base predictors is still one linear map from X to Y. Boosting can regularize the stagewise fit but does not introduce nonlinear features.

### Appropriate uses

Stagewise fitting of linear PLS base learners to residuals when shrinkage across rounds improves stability.

### Limits and validation

The summed coefficient vectors still define a linear predictor; this implementation cannot recover general nonlinear X--Y relations.

### Implementation

The implementation stores the accumulated coefficients and intercept. Use kernel or explicitly nonlinear features when nonlinear response structure is required.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_boosting_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L129). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`boosting_pls(formula, data, ncomp = 2L, n_estimators = 50L, learning_rate = 0.1, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`boosting_pls(X, Y, n_components, n_estimators, learning_rate)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/boosting_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_mboost`** (R · mboost) — `mboost` 2.9-11 · diagnostic comparison — R `mboost::glmboost(family=Gaussian())` uses univariate linear weak learners. Methods fits PLS weak learners.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-10) — R pls::simpls.fit fits each centered residual before the shrinkage update.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)