# `random_subspace_pls` — Random-subspace PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Random-subspace PLS (§20)

> **Registry note** — Stock scikit-learn BaggingRegressor with unscaled PLS1 and replayed member draws.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_estimators` | `int` | `10` | registry benchmark cell value |
| `features_per_subspace` | `int` | `20` | registry benchmark cell value |
| `seed` | `int` | `42` | registry benchmark cell value |

## Explanations

### Bibliographic source

Ho, T. K. (1998). *The random subspace method for constructing decision forests*. IEEE Transactions on Pattern Analysis and Machine Intelligence 20(8), 832–844. https://doi.org/10.1109/34.709601.

### Mathematical principle

Each member fits SIMPLS on all training rows and a random subset of columns drawn without replacement. X and Y are centered over the same rows for every member, and the full-width slopes are averaged.

### Appropriate uses

Ensembling PLS fits across random wavelength subsets to reduce dependence on any one correlated region.

### Limits and validation

Members use all training rows, so training means can be computed once. With the sampled columns recorded from scikit-learn, single-response predictions agreed within 1.8e-15 absolute. Multi-response SIMPLS and NIPALS can differ.

### Implementation

`n4m_ensemble_random_subspace_pls_fit` stores the combined affine predictor. The draws fit input takes one ordered subset per member.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: BaggingRegressor(PLSRegression(scale=False), bootstrap=False) 1.9.1.
Unscaled single-response PLS with per-member centering, identical component count and replayed stock sampled feature columns.

[Package source or manual](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.BaggingRegressor.html)

Unscaled single-response PLS with per-member centering, identical component count and replayed stock sampled feature columns.
Held-out predictions.

Two cases pass, maximum absolute 1.72e-15 and relative 1.59e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_qualify_draws_published.py:test_pls_ensemble_replays_sklearn`


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_random_subspace_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L144). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`random_subspace_pls(formula, data, ncomp = 2L, n_estimators = 50L, features_per_subspace = 10L, seed = 0L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`random_subspace_pls(X, Y, n_components, n_estimators, ... features_per_subspace, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/random_subspace_pls.m).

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