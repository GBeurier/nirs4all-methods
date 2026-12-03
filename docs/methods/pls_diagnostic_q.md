# `pls_diagnostic_q` — Q residual (squared prediction error)

_Group_: **Diagnostic** · _Registry tolerance_: `1e-08`

## Description

PLS Q residuals / SPE (§9)

> **Registry note** — R `mdatools::pls$xdecomp$Q`. SIMPLS-vs-NIPALS deflation ordering differences inflate the RMS divergence; both are valid Q computations on different latent bases.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |

## Explanations

### Bibliographic source

Jackson, J. E. & Mudholkar, G. S. (1979). *Control procedures for residuals associated with principal component analysis*. Technometrics 21(3), 341–349. Verified primary link: [https://doi.org/10.1080/00401706.1979.10489779](https://doi.org/10.1080/00401706.1979.10489779).

### Mathematical principle

Q (also called SPE — Squared Prediction Error) is the sum of squared residuals between $\mathbf{x}$ and its PLS reconstruction $\hat{\mathbf{x}} = \mathbf{T}\mathbf{P}^{\top}$: $Q_i = \|\mathbf{x}_i - \mathbf{t}_i \mathbf{P}^{\top}\|_2^2 = \sum_j (x_{ij} - \hat{x}_{ij})^2$. It measures the part of $\mathbf{x}$ that lies **orthogonal** to the latent space — variation in the predictor that the model could not capture.

Under the assumption of Gaussian residuals, Jackson & Mudholkar (1979) derived a parametric upper control limit. High Q with low T² typically signals a sample with a fundamentally different spectral fingerprint from the calibration set (e.g. contamination, instrument failure); low Q with high T² signals an extreme combination of otherwise normal features.

Reported per-sample as a 1-D vector aligned with the rows of the input.

### Appropriate uses

Flagging spectra poorly reconstructed by the retained latent X subspace.

### Limits and validation

Q residuals do not detect all high-leverage points and are sensitive to preprocessing and component count.

### Implementation

`n4m_metrics_pls_diagnostics_compute` with stat='q'. Reference: R `mdatools 0.15.0`.

### Sources and provenance

Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_metrics_pls_diagnostics_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L923). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_mdatools`** (R · r) — `mdatools` 0.15.0 · strict (rmse_rel ≤ 1e-08) — R `mdatools::pls` with `predict()$xdecomp$T2 / $Q`. DModX is derived locally from $Q + DOF. mdatools uses different SIMPLS deflation / normalization conventions than pls4all, so cross-implementation parity is qualitative.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)