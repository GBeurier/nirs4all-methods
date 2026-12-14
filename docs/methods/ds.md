# `ds` — Direct Standardisation

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (chemotools.adaptation.DirectStandardization)

## Description

DS — Direct Standardization (§13)

> **Registry note** — Base R augmented QR on all centered bands with the native benchmark's fixed 1e-6 ridge penalty, then restore target means.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `fit_intercept` | `bool` | `False` |  |
| `n_components` | `int` | `0` | Number of latent components extracted (k). |
| `tol` | `double` | `0.0` | Convergence tolerance for iterative solvers (NIPALS / power-iteration). |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `specproc` | specProc DS, centered truncated SVD | `fit_intercept=true` | `tol=1e-8` |

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). *Multivariate instrument standardisation*. Analytical Chemistry 63(23), 2750–2756. Verified primary link: [https://doi.org/10.1021/ac00023a016](https://doi.org/10.1021/ac00023a016).

### Mathematical principle

Direct Standardisation (DS) learns a **single global transfer matrix** $\mathbf{F}$ that maps secondary-instrument spectra back onto the primary instrument: $\hat{\mathbf{X}}_{\mathrm{primary}} = \mathbf{X}_{\mathrm{secondary}} \mathbf{F}$. The matrix is fit by least squares on a small set of transfer-standard samples measured on both instruments, typically with a Tikhonov ridge for stability.

DS is the simplest member of the calibration-transfer family and works well when the inter-instrument response is approximately linear and stationary — i.e. when instrument differences amount to a constant linear transformation that is invariant across the spectrum. When the transformation varies across wavelength bands (common in dispersive vs FT spectrometers) the global transfer matrix produces band-mixing artefacts and PDS should be used instead.

A canonical workflow: fit DS on $\le 30$ transfer standards, apply $\mathbf{F}$ to all subsequent secondary-instrument spectra, then use a single PLS model fit only on primary data.

### Appropriate uses

Transferring spectra from a secondary instrument to a reference instrument using paired standards.

### Limits and validation

Requires representative paired transfer samples and a stable linear relation between instruments.

### Implementation

`n4m_domain_adaptation_ds_fit` (TransformerMixin in tier 2). Reference: R `chemometrics::stdize`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: chemotools.adaptation.DirectStandardization c7a53094c3b4ec789e3e4985c5bea95870426298.
Paired finite standards with an uncentered minimum-norm transfer map and the NumPy SVD rank cutoff. The measured designs are full-rank paired standards at widths 4 and 9, with binary32 rounding before native and reference fits.

[Package source or manual](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/adaptation/_direct_standardization.py)

fit_intercept=false (default), tol=0. The secondary-instrument fit rows are X; primary references are X_source. 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14.

- Secondary: specProc::ds 0.9.0 (`equivalent-on-domain`). Centered paired standards with a resolved truncated singular subspace.
  2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.42109e-14 and relative 1.00836e-14.

Campaign paired affine calibration with 32 standards at widths 4 and 9.
Full held-out spectra transferred to the primary instrument.

2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_ds_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L218). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`ds_fit(X_source, X_target)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- ds_fit(X_source, X_target)
```

**MATLAB / Octave (source-verified):** [`ds(X_source, X_target)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/ds.m).

```matlab
addpath('bindings/matlab')
result = n4m.ds(X_source, X_target);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — chemotools.adaptation.DirectStandardization (Python, established-package): fit_intercept=false (default), tol=0. The secondary-instrument fit rows are X; primary references are X_source. 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14.. The native and published calls use the same calibration matrix.

- **Secondary** — specProc::ds (R) · `equivalent-on-domain` with `preset=specproc`. Centered paired standards with a resolved truncated singular subspace. 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.42109e-14 and relative 1.00836e-14.

- **Parity evidence** — 2/2 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.59872e-14 and relative 1.60978e-14. `benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)