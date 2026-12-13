# `bagging_pls` — Bagging PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Bagging PLS (§20)

> **Registry note** — Stock scikit-learn BaggingRegressor with unscaled PLS1 and replayed member draws.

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

Each SIMPLS member estimates the X and Y means on its bootstrap sample. Predictions average the fitted intercepts and slopes. Single-response scikit-learn NIPALS predictions agreed within 2.7e-15 absolute on two designs with replayed bootstrap rows. Multi-response SIMPLS can differ from scikit-learn multi-response NIPALS.

### Implementation

`n4m_ensemble_bagging_pls_fit` averages the member slopes and predictions at the training X mean into one affine model. The draws fit input takes one record of bootstrap row indices per member.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: BaggingRegressor(PLSRegression(scale=False), bootstrap=True) 1.9.1.
Unscaled single-response PLS with per-member centering, identical component count and replayed stock bootstrap rows.

[Package source or manual](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.BaggingRegressor.html)

Unscaled single-response PLS with per-member centering, identical component count and replayed stock bootstrap rows.
Held-out predictions.

Two cases pass, maximum absolute 2.66e-15 and relative 1.10e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_qualify_draws_published.py:test_pls_ensemble_replays_sklearn`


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

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)