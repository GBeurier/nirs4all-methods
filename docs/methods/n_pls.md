# `n_pls` — N-way PLS (trilinear PLS, Bro 1996)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference, recorded draws** (N-way Toolbox 3.5 npls + npred)

## Description

N-PLS — supervised 3-way tensor partial least squares

> **Registry note** — `npls` and `npred` from the authors’ [N-way Toolbox 3.5](https://ucphchemometrics.com/nway/) (GPL), executed in GNU Octave 10.3.0, are the independent reference for one response. The NumPy calculation listed under registry parity references is an analytical control.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `mode_j` | `int` | `8` | registry benchmark cell value |
| `mode_k` | `int` | `6` | registry benchmark cell value |

## Explanations

### Bibliographic source

Bro, R. (1996). Multiway calibration. Multilinear PLS. Journal of Chemometrics 10(1), 47-61.
[DOI](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C).

Andersson, C. A. & Bro, R. (2000). The N-way Toolbox for MATLAB. Chemometrics and Intelligent
Laboratory Systems 52(1), 1-4. [DOI](https://doi.org/10.1016/S0169-7439(00)00071-X).

Kossaifi, J., Panagakis, Y., Anandkumar, A. & Pantic, M. (2019). TensorLy: tensor learning in
Python. Journal of Machine Learning Research 20(26), 1-6.
[Publication](https://jmlr.org/papers/v20/18-277.html).

### Mathematical principle

Flatten each $J\times K$ spectrum in column order $jK+k$. Centre X and Y across calibration
samples. For each component, take the dominant left singular vector of the current $X^\top
Y$, reshape it and obtain the two mode weights from its leading singular pair. Regress the
predictor and response residuals on the resulting score and deflate both. For several
responses the native two-SVD extraction differs from the score iteration used by the N-way
Toolbox.

For sample $i$ with matrix slice $X_i$ and mode weights $u,v$, a trilinear score is $u^\top X_i v$. The mode weights describe separate experimental axes in the spectral tensor.

### Appropriate uses

Predict responses from multiway spectra while retaining their experimental mode structure.

Use for three-way spectra when preserving each measurement mode is important for calibration. Validate the separable component rank inside training folds. A flattened linear calibration may be preferable when the modes do not have a meaningful joint structure.

### Limits and validation

On two 40 × 6 × 5 tensors with one response, one to three components and 12 held-out rows,
all six comparisons passed with the N-way Toolbox (maximum absolute 1.8e-15) and TensorLy
CP-PLSR (2.67e-15 absolute, 2.97e-14 relative).

### Implementation

The generic NPLS regressor stores the affine prediction coefficients in flattened
channel coordinates. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/tensor_pls.cpp).

For the primary N-way Toolbox 3.5 `npls` and `npred` in GNU Octave 10.3.0, use the standard
n4m fit with matching `mode_j`, `mode_k` and `n_components`, and one response. Centre the
toolbox calibration and query inputs using calibration means and restore the response mean to
its predictions. The toolbox archive has SHA-256
`ea55dfe017c94eabcaccb82256dac60b085a28209ae977be5953a8885bace2a7` and is obtained from the
[authors'
N-way Toolbox page](https://ucphchemometrics.com/n-way-toolbox/).

The same n4m settings reproduce supervised TensorLy 0.10.0 `regression.CP_PLSR`
on the single-response domain.

### Sources and provenance

Current implementation: [cpp/src/core/tensor_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/tensor_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_n_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L195). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`n_pls_fit(X_flat, Y, n_components, mode_j, mode_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`n_pls(X_flat, Y, n_components, mode_j, mode_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/n_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — N-way Toolbox 3.5 npls + npred (Octave, authors-code): Bro and Andersson, N-way Toolbox 3.5 (University of Copenhagen, GPL), run in GNU Octave 10.3.0; archive fetched from ucphchemometrics.com and pinned by SHA-256. The native and published calls use the same calibration matrix.

- **Secondary** — TensorLy CP_PLSR (supervised) (Python) · `equivalent-on-domain` · registered comparison: Centered three-way predictors and a single response, one to three components, using stock CP_PLSR defaults on the two recorded tensors.

- **Parity evidence** — Per-element absolute 1e-12 plus relative 1e-10 of the reference. Largest measured difference 1.8e-15 absolute and 3.0e-14 relative; every cell is inside the budget. Several responses are not compared: the toolbox deflates only Y and extracts jointly, the native extracts with two successive SVDs. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)