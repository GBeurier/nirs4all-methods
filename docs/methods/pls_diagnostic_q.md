# `pls_diagnostic_q` — Q residual (squared prediction error)

_Group_: **Diagnostic**

## Description

PLS Q residuals / SPE (§9)

### Parameters

This value is one output of the [PLS diagnostics](diagnostics_pls_diagnostics.md), which lists the parameters.

## Explanations

### Bibliographic source

Jackson, J. E. & Mudholkar, G. S. (1979). *Control procedures for residuals associated with principal component analysis*. Technometrics 21(3), 341–349. Verified primary link: [https://doi.org/10.1080/00401706.1979.10489779](https://doi.org/10.1080/00401706.1979.10489779).

### Mathematical principle

Q, or squared prediction error, measures what the model fails to reconstruct. For a row in model coordinates, $Q_i=\lVert x_i-t_iP^\top\rVert^2$. The PLS reconstruction need not be an orthogonal projection onto the loading space. A large Q can accompany ordinary scores. This procedure returns no limit. For a Jackson–Mudholkar limit use [PLS monitoring](pls_monitoring.md) with `limit_type=jm`.

### Appropriate uses

Flagging spectra poorly reconstructed by the retained latent X subspace.

### Limits and validation

Q residuals do not detect all high-leverage points and are sensitive to preprocessing and component count.

### Implementation

Read `q` from the PLS diagnostics result, one value per input spectrum.

### Sources and provenance

Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).


### API and bindings

**C ABI:** no standalone exported symbol is declared for this method.

[See the PLS diagnostics examples](diagnostics_pls_diagnostics.md#api-surface).

:::{card} Reference calculation
R mdatools 0.15.0 provides T² and Q. It has no DModX output. An analytic calibration example checks DModX.
:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)