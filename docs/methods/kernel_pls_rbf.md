# `kernel_pls_rbf` — Kernel PLS (Rosipal & Trejo 2001)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`

## Description

Non-linear kernel PLS (RBF kernel)

> **Registry note** — R `kernlab::kernelMatrix` (RBF/poly/sigmoid) + `pls::plsr` on the centered kernel matrix. The scalar response fit stops after one component when the RBF Gram matrix is exactly the identity.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `kernel_type` | `int` | `1` | registry benchmark cell value |
| `gamma` | `float` | `0.02` | registry benchmark cell value |
| `coef0` | `float` | `1.0` | registry benchmark cell value |
| `degree` | `int` | `3` | registry benchmark cell value |

## Explanations

### Bibliographic source

Rosipal, R. & Trejo, L. J. (2001). *Kernel partial least squares regression in reproducing kernel Hilbert space*. Journal of Machine Learning Research 2, 97–123. Verified primary link: [https://www.jmlr.org/papers/v2/rosipal01a.html](https://www.jmlr.org/papers/v2/rosipal01a.html).

### Mathematical principle

Kernel PLS extracts response-oriented components from a centred training Gram matrix. For new rows the implementation evaluates their kernel against every stored training row, centres that cross-kernel with the saved training row and grand means, and applies the learned dual coefficients. RBF, polynomial, and sigmoid kernels are available through the kernel configuration.

### Appropriate uses

Nonlinear calibration when similarity in a chosen kernel space is scientifically plausible.

### Limits and validation

Prediction needs all training rows, costs O(n_train*n_new), and training stores an O(n_train^2) Gram matrix; kernel parameters require nested validation.

### Implementation

Out-of-sample prediction is implemented and requires the stored training predictors. Its memory is $O(n_{train}^2)$ for the Gram matrix and prediction kernel work is $O(n_{train}n_{new})$.

### Sources and provenance

Current implementation: [cpp/src/core/kernel_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_kernel_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L193). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`kernel_pls_fit(X, Y, n_components, kernel_type = 1L, gamma = 0.0, coef0 = 1.0, degree = 3L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`kernel_pls(X, Y, n_components, kernel_type, gamma, coef0, degree)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/kernel_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_kernlab_pls`** (R · r) — `kernlab+pls` 0.9.33+2.8.5 · strict (rmse_rel ≤ 1e-08) — R `kernlab::kernelMatrix` (RBF/poly/sigmoid) + `pls::plsr` on the centered kernel matrix. A saturated identity Gram matrix has a single response Krylov direction for scalar Y.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)