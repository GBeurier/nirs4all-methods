# `missing_aware_nipals` — Missing-aware NIPALS

_Group_: **Missing data** · _Registry tolerance_: `1e-08`

## Description

Missing-aware NIPALS PLS (§13)

> **Registry note** — NIPALS that skips missing X cells (mixOmics pls, regression mode, unscaled); rows with a missing response are not used as targets. On complete inputs it is centred, unscaled PLS, so R pls::plsr is the reference here; the missing-value scenarios use mixOmics::pls 6.26.0.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |

## Explanations

### Bibliographic source

Walczak, B. & Massart, D. L. (2001). *Dealing with missing data: Part I and Part II*. Chemometrics and Intelligent Laboratory Systems 58(1), 15--27 and 29--42. DOIs [10.1016/S0169-7439(01)00131-9](https://doi.org/10.1016/S0169-7439(01)00131-9) and [10.1016/S0169-7439(01)00132-0](https://doi.org/10.1016/S0169-7439(01)00132-0).

### Mathematical principle

MixOmics-style regression NIPALS skips missing predictor entries when computing weights and scores. Calibration uses complete-case responses and centres each predictor using its observed entries on the retained rows.

### Appropriate uses

Latent regression when predictor matrices contain scattered missing entries and complete-case deletion is undesirable.

### Limits and validation

Calibration needs at least two rows with complete responses. A component that reaches the iteration bound without convergence returns a convergence error.

### Implementation

The latent fit updates the observed predictor residuals component by component. Prediction uses the fitted affine coefficients and replaces a missing query value with its calibration column mean. Primary: R `mixOmics::pls` 6.26.0, regression mode, unscaled, with matched iteration tolerance and cap. Across sixteen converged cases with one to three responses and components, max absolute 3.6e-15. Mean-imputed SIMPLS is a separate variant comparison.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_missing_aware_nipals_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L327). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`missing_aware_nipals(formula, data, ncomp = 2L, na.action = stats::na.pass)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`missing_aware_nipals(X, Y, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/missing_aware_nipals.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — NIPALS that skips missing X cells (mixOmics pls, regression mode, unscaled); rows with a missing response are not used as targets. On complete inputs it is centred, unscaled PLS, so R pls::plsr is the reference here; the missing-value scenarios use mixOmics::pls 6.26.0.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)