# `bagging_pls` — Bagging PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-06` · [Qualification](#qualification)

## Description

Bagging PLS (§20)

> **Registry note** — Strict comparisons use the same portable draws and global centering. Stock scikit-learn BaggingRegressor uses different draws and remains a diagnostic.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_estimators` | `int` | `10` | registry benchmark cell value |
| `seed` | `int` | `42` | registry benchmark cell value |

## Explanations

### Bibliographic source

Breiman, L. (1996). *Bagging predictors*. Machine Learning 24(2), 123–140. https://doi.org/10.1007/BF00058655.

### Mathematical principle

Each member fits an unscaled, centered SIMPLS model on a full-size bootstrap sample. The ensemble predicts the arithmetic mean of the member predictions, including the intercepts.

### Appropriate uses

Reducing variance by averaging PLS models fitted to bootstrap samples.

### Limits and validation

Each SIMPLS member estimates the X and Y means on its bootstrap sample. Predictions average the fitted intercepts and slopes. Single-response scikit-learn NIPALS predictions agreed within 2.7e-15 absolute on two designs with recorded bootstrap rows. R pls SIMPLS agreed within 5.4e-15. Multi-response SIMPLS can differ from scikit-learn multi-response NIPALS.

### Implementation

`n4m_ensemble_bagging_pls_fit` averages the member slopes and predictions at the training X mean into one affine model. The draws fit input takes one record of bootstrap row indices per member.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_bagging_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L116). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`bagging_pls(formula, data, ncomp = 2L, n_estimators = 50L, seed = 0L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`bagging_pls(X, Y, n_components, n_estimators, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/bagging_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

## Qualification

Primary reference: scikit-learn BaggingRegressor(PLSRegression(scale=False)) 1.9.1.
Single-response SIMPLS and unscaled NIPALS with matched component counts and rows or columns.

- Secondary: R pls::simpls.fit with per-member centering 2.8-5 (`equivalent-on-domain`). SIMPLS members fit to the same bootstrap rows with per-member centering and matched component counts.

atol 1e-12 + rtol 1e-10 elementwise.
`benchmarks/cross_binding/tests/test_qualify_draws_published.py:test_pls_ensemble_replays_sklearn`

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)