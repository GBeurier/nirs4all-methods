# `fused_sparse_pls` — Fused-sparse PLS

_Group_: **Sparse** · _Registry tolerance_: `1e-10`
 · **Original Methods operation**

## Description

Fused sparse PLS (§7)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `l1_lambda` | `float` | `0.05` | registry benchmark cell value |
| `fusion_lambda` | `float` | `0.1` | registry benchmark cell value |

## Explanations

### Bibliographic source

Original n4m post-fit heuristic built on Sijmen de Jong (1993), *SIMPLS: An alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263. https://doi.org/10.1016/0169-7439(93)85002-X.

### Mathematical principle

After SIMPLS and whole-matrix coefficient shrinkage, four fixed passes smooth adjacent coefficient rows. Each pass updates all interior coefficients from the preceding pass and fixes the endpoints. The qualification witness applies the fourth power of the smoothing matrix to the coefficients of R pls::simpls.fit 2.8-5.

### Appropriate uses

Exploratory smoothing of adjacent regression coefficients for ordered spectral variables.

### Limits and validation

This is four fixed neighbour-averaging passes, not a fused-lasso/total-variation optimizer; l1_lambda uses post-SIMPLS group shrinkage.

### Implementation

`l1_lambda` shrinks the full predictive coefficient matrix as one group before four neighbour-averaging passes. `fusion_lambda` controls the strength of the n4m smoothing heuristic.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

original (no external reference). The native post-fit heuristic shrinks SIMPLS coefficients and applies four simultaneous neighbor-averaging passes. The closed-form three-feature and zero-coefficient limits are checked in bindings/python/tests/test_catalog_analytic_profiles.py::test_fused_sparse_pls_three_feature_fusion_has_closed_form.

Three features with closed-form affine coefficients and four smoothing passes.
Closed-form fused coefficients and predictions.

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_catalog_analytic_profiles.py:test_fused_sparse_pls_three_feature_fusion_has_closed_form`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_fused_sparse_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L271). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`fused_sparse_pls_fit(X, Y, n_components, l1_lambda = 0.05, fusion_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`fused_sparse_pls(X, Y, n_components, l1_lambda, fusion_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/fused_sparse_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)