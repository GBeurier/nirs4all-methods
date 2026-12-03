# `ds` — Direct Standardisation

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-08`

## Description

DS — Direct Standardization (§13)

> **Registry note** — Base R augmented QR on all centered bands with the native benchmark's fixed 1e-6 ridge penalty, then restore target means.

_No tunable parameters declared at the binding level._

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


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_ds_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L162). Use the linked public header for the exact signature, configuration, and result handles.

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

- 📐 **`ref.r_base`** (R · r) — `base` R 4.3.3 · strict (rmse_rel ≤ 1e-08) — Base R QR solves the same fixed ridge penalty (1e-6) as this fit route. DS centers all bands and restores the target means, while PDS uses a local band window through the origin.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)