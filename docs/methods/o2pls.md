# `o2pls` — O2-PLS (two-way orthogonal)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`

## Description

O2PLS — bi-directional OPLS (Trygg & Wold 2003)

> **Registry note** — `OmicsPLS::o2m` (OmicsPLS 2.1.0, R 4.3.3) is the independent qualification reference for the joint-SVD prediction profile in both execution modes. The NumPy calculation listed under registry parity references serves as an analytical control.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_targets` | `int` | `4` | registry benchmark cell value |
| `n_predictive` | `int` | `2` | registry benchmark cell value |
| `n_x_orthogonal` | `int` | `1` | registry benchmark cell value |
| `n_y_orthogonal` | `int` | `1` | registry benchmark cell value |

## Explanations

### Bibliographic source

Trygg, J. & Wold, S. (2003). *O2-PLS, a two-block (X–Y) latent variable regression method with an integral OSC filter*. Journal of Chemometrics 17(1), 53–64. Verified primary link: [https://doi.org/10.1002/cem.775](https://doi.org/10.1002/cem.775).

### Mathematical principle

O2-PLS extends OPLS symmetrically to both $\mathbf{X}$ and $\mathbf{Y}$: it decomposes each block into a joint predictive component plus block-orthogonal components. Unlike OPLS, which is asymmetric ($\mathbf{Y}$ drives the decomposition of $\mathbf{X}$), O2-PLS treats both matrices as observation blocks of equal status.

Required hyperparameters: $n_{\mathrm{pred}}$ (joint components), $n_{\mathrm{X,ortho}}$ (X-unique orthogonal), $n_{\mathrm{Y,ortho}}$ (Y-unique orthogonal). Choosing all three by cross-validation is a 3-D grid which can be expensive; a common compromise fixes the orthogonal counts at 1 and tunes only $n_{\mathrm{pred}}$.

O2-PLS is dominant in metabolomics ↔ transcriptomics integration where the analyst wants to disentangle platform-specific orthogonal variation from biology that is consistent across platforms.

### Appropriate uses

Two-block integration that separates joint predictive covariance from block-specific structured variation.

### Limits and validation

Choose joint and orthogonal ranks within the resolved singular subspaces. The joint-SVD profile checks the requested dimensions and uses a relative singular-value cutoff of machine epsilon times the matrix dimension and largest singular value.

Qualification compares held-out predictions on identical tall Gaussian and wide Student-t fixtures with one or two joint components. The NumPy full-basis calculation provides an analytical control. OmicsPLS forms its orthogonal residual by subtraction, which can lose precision near the predictive subspace. [OmicsPLS citation and source](https://cloud.r-project.org/web/packages/OmicsPLS/index.html).

The R SDK controller passes the full calibration response matrix to `OmicsPLS::o2m`. Each archive records the R and SDK versions, the joint and orthogonal component counts, the ordered calibration and evaluation inputs, and the per-sample predictions. The standalone call and the R SDK produce identical predictions for the four configurations. The [R qualification driver](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/qualification_drivers/omicspls_reference.R) runs either path on the recorded calibration and evaluation arrays.

### Implementation

`n4m_estimators_o2pls_fit`. The joint-SVD profile uses orthogonal complement coordinates and solves score regressions directly. New generic estimator fits use this profile, with enough columns in both blocks for the requested dimensions. Existing serialized affine estimators replay their saved coefficients. The direct C API accepts `N4M_SOLVER_NIPALS` for the older centered peel-and-fit algorithm.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_o2pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L30). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`o2pls(formula, data, n_predictive = 2L, n_x_orthogonal = 1L, n_y_orthogonal = 1L, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`o2pls(X, Y, n_predictive, n_x_orthogonal, n_y_orthogonal)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/o2pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · python) — `numpy` 1.26.4 · strict (rmse_rel ≤ 1e-10) — Complete singular bases define the orthogonal complements. The reference uses NumPy SVD and least squares on uncentered blocks.

- 📐 **`ref.r_omicspls`** (R · r) — `OmicsPLS` 2.1.0 · diagnostic comparison — R `OmicsPLS::o2m` (Bouhaddani 2018), joint-SVD O2PLS. Explicit residual subtraction can lose precision when a block lies close to its predictive subspace.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)