# `gpr_pls` — Gaussian Process on PLS scores

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

GPR-on-PLS — RBF Gaussian Process on PLS scores (§47)

> **Registry note** — Independent sklearn PLS1 scores with unit-L2 columns, then RBF GP.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `3` | registry benchmark cell value |
| `length_scale` | `float` | `1.0` | registry benchmark cell value |
| `noise_level` | `float` | `0.001` | registry benchmark cell value |
| `seed` | `int` | `0` | registry benchmark cell value |

## Explanations

### Bibliographic source

Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §6.4 (Gaussian Processes). — combined with a preliminary PLS dimensionality reduction for spectroscopy. Verified primary link: [https://link.springer.com/book/9780387310732](https://link.springer.com/book/9780387310732).

### Mathematical principle

The method first obtains PLS scores and performs Gaussian-process regression in that reduced space with a unit-amplitude kernel, caller-supplied length scale, and caller-supplied diagonal noise level. Posterior means follow the usual kernel solve for those fixed hyperparameters.

### Appropriate uses

Gaussian-process regression on a low-dimensional PLS representation when smooth nonlinear residual structure is expected.

### Limits and validation

length_scale and noise_level are fixed inputs, amplitude is one, and no marginal-likelihood optimizer is run; seed is currently unused.

### Implementation

No marginal-likelihood search or L-BFGS hyperparameter optimization is run. The seed is currently unused, so the documented fit is deterministic for fixed inputs and parameters.

### Sources and provenance

Current implementation: [cpp/src/core/gpr_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/gpr_pls.cpp).

## Qualification

No published implementation verified. Searched scikit-learn GaussianProcessRegressor and KF-PLS. A fit of centered SIMPLS before a fixed RBF Gaussian process with white noise is required.

Antisymmetric centered targets on symmetric rank-one predictors give the target mean at the origin.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_gpr_pls_origin_predicts_the_response_mean_for_odd_targets`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_gpr_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L262). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`gpr_pls_fit(X, Y, n_components, length_scale = 1.0, noise_level = 1e-4, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`gpr_pls(X, Y, n_components, length_scale, noise_level, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/gpr_pls.m).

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