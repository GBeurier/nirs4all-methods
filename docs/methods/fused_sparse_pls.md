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

Implementation-specific heuristic inspired by fused sparsity; no canonical fused-lasso solver is implemented.

### Mathematical principle

The routine delegates to the current group-sparse path with all variables in one group and then applies four fixed passes of neighbour averaging to adjacent coefficient rows. It neither minimizes an L1 plus total-variation objective nor calls the Condat fused-lasso algorithm described in the historical text.

### Appropriate uses

Exploratory smoothing of adjacent regression coefficients for ordered spectral variables.

### Limits and validation

This is four fixed neighbour-averaging passes, not a fused-lasso/total-variation optimizer; l1_lambda uses post-SIMPLS group shrinkage.

### Implementation

`l1_lambda` shrinks the full predictive coefficient matrix as one group before four neighbour-averaging passes. `fusion_lambda` controls a smoothing heuristic, not a converged fused-lasso solution.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_fused_sparse_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L223). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`fused_sparse_pls_fit(X, Y, n_components, l1_lambda = 0.05, fusion_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`fused_sparse_pls(X, Y, n_components, l1_lambda, fusion_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/fused_sparse_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-10) — R pls::simpls.fit, one whole-matrix soft-threshold, and the fourth power of the linear smoothing operator with fixed endpoints.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)