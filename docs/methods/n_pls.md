# `n_pls` — N-way PLS (Trilinear PLS, Bro 1996)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`

## Description

N-PLS — supervised 3-way tensor partial least squares

> **Qualification reference** — `npls` and `npred` from the authors’ [N-way Toolbox 3.5](https://ucphchemometrics.com/nway/), executed in GNU Octave 10.3.0, provide the independent reference in both execution modes.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `mode_j` | `int` | `8` | registry benchmark cell value |
| `mode_k` | `int` | `6` | registry benchmark cell value |

## Explanations

### Bibliographic source

Bro, R. (1996). *Multiway calibration. Multilinear PLS*. Journal of Chemometrics 10(1), 47–61. Verified primary link: [https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C).

### Mathematical principle

When the predictor is naturally a tensor $\mathcal{X} \in \mathbb{R}^{n \times J \times K}$ — e.g. excitation × emission fluorescence spectra, or wavelength × time chromatographic data — N-way PLS decomposes $\mathcal{X}$ into a sum of rank-one tensor components: $\mathcal{X} \approx \sum_{a=1}^{k} \mathbf{t}_a \circ \mathbf{w}_a^{J} \circ \mathbf{w}_a^{K}$, where $\circ$ is the outer product. The score vectors $\mathbf{t}_a$ are computed to maximise covariance with $\mathbf{y}$, the loading vectors $\mathbf{w}_a^{J}, \mathbf{w}_a^{K}$ live in the respective tensor modes.

Compared to unfolding the tensor and running standard PLS, N-PLS respects the multilinear structure of the data and produces interpretable per-mode loadings. The computational cost is comparable to standard PLS — matrix-vector products in each mode rather than one large matrix-vector product.

n4m takes the tensor as a flattened matrix plus `mode_j` and `mode_k` shape parameters. The kernel reshapes it internally.

### Appropriate uses

Regression of multiway arrays while preserving tensor modes instead of unfolding all variables into one matrix.

### Limits and validation

Mode ranks and scaling must be chosen carefully; separable tensor components can underfit nonseparable structure.

The qualification fits and compares held-out predictions on the same tall Gaussian and wide Student-t fixtures with one or two components. Both modes use centering estimated from calibration rows and restore the target mean after prediction. TensorLy 0.9.0 fits PARAFAC factors without the response, then a separate OLS model regresses the target on those factors. Its standalone predictions differ from N-way Toolbox by a relative RMSE of 0.58–0.99 across the four fixtures. The catalog records this difference under TensorLy. The supervised C++ implementation agrees with the authors' N-PLS reference on these fixtures.

### Implementation

`n4m_estimators_n_pls_fit` extracts two dominant singular directions for each supervised tensor component. The NumPy analytical control computes predictions by sequential deflation.

### Sources and provenance

Current implementation: [cpp/src/core/tensor_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/tensor_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_n_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L175). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`n_pls_fit(X_flat, Y, n_components, mode_j, mode_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`n_pls(X_flat, Y, n_components, mode_j, mode_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/n_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Qualification and development controls** 📐

:::{card}
:class-card: external-refs

- 📐 **`npls` + `npred`** (Octave) — N-way Toolbox 3.5 · independent reference for the supervised held-out prediction profile.

- 📐 **`ref.python_numpy`** (Python) — NumPy 1.26.4 · analytical control (relative RMSE ≤ 1e-06). The calculation uses two singular decompositions per supervised component and direct sequential score deflation.

- 📐 **`ref.python_tensorly`** (python · tensorly) — `tensorly` 0.9.0 · diagnostic comparison — Related Python tensorly PARAFAC + OLS on sample loadings. The native N-PLS projection is supervised.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
