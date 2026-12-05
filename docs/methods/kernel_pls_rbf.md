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

Kernel PLS here is ordinary partial least squares fitted on the centred Gram matrix. With training rows $x_1, \dots, x_n$, $K_{ij} = k(x_i, x_j)$ and $J$ the all-ones matrix, the centred matrix $K_c = (I - J/n) K (I - J/n)$ is the $n \times n$ design matrix of a SIMPLS regression of the centred response: the cross-covariance is $K_c^T Y_c$, each score is $t = K_c r$, and the dual coefficients $\alpha$ are the regression coefficients on that design. For new rows the implementation evaluates their kernel against every stored training row, centres that cross-kernel with the saved training row and grand means, and applies the learned dual coefficients. RBF, polynomial, and sigmoid kernels are available through the kernel configuration.

This is the estimator that R `kernlab::kernelMatrix` followed by `pls::plsr` on the centred Gram matrix computes. It is not the algorithm of Rosipal & Trejo (2001), cited above as related scientific context. That algorithm scores with $t = K_c u$ and deflates the Gram matrix on both sides, $K \leftarrow (I - t t^T) K (I - t t^T)$, which is ordinary linear PLS on the predictors for a linear kernel. The two estimators coincide only when $K_c$ is a projector, as for a saturated RBF Gram matrix; otherwise they predict differently, including with the linear kernel.

### Appropriate uses

Nonlinear calibration when similarity in a chosen kernel space is scientifically plausible.

### Limits and validation

Prediction needs all training rows, costs O(n_train*n_new), and training stores an O(n_train^2) Gram matrix; kernel parameters require nested validation.

The estimator is PLS on the Gram design, not the algorithm of Rosipal & Trejo (2001), so a result obtained with the latter (for example `bigPLSR::pls_fit(algorithm = "rkhs")` 0.7.2) is not a reference for this method. Scoped observation, kept apart from the SDK comparison table: on the four archived kernel scopes (72 × 12 and 48 × 64 calibration rows; RBF with 1 component, polynomial with 2 components) the predictions of the portable C++ operation and of `bigPLSR` differ by a relative RMSE of 0.136, 0.230, 2.2e-7 and 0.402. The 2.2e-7 case is a saturated RBF Gram matrix, where the two estimators coincide. A NumPy transcription of the Rosipal & Trejo algorithm reproduces `bigPLSR` to 3e-15, and one of ordinary PLS on the centred Gram design reproduces the C++ operation to 1.2e-15. These are standalone witnesses on fixed archived inputs, not SDK archives, and an agreement or a difference on those scenarios is not an algorithm-level claim. The scope, versions and controls are in [parity/SCIENTIFIC_QUALIFICATION.md](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md) (*MIR-PLS, fused sparse PLS and kernel PLS references*) and `benchmarks/cross_binding/kernel_pls_controls.py`.

### Implementation

The fit is the SIMPLS recursion of `pls::plsr(method = "simpls")` applied to the centred Gram matrix as the design (`cpp/src/core/kernel_pls.cpp`). Out-of-sample prediction is implemented and requires the stored training predictors. Its memory is $O(n_{train}^2)$ for the Gram matrix and prediction kernel work is $O(n_{train}n_{new})$.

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