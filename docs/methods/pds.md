# `pds` — Piecewise Direct Standardisation

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-08`

## Description

PDS — Piecewise Direct Standardization (§13)

> **Registry note** — Base R augmented QR with the native benchmark's fixed 1e-6 ridge penalty for each window of source bands and no intercept.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `window_half_width` | `int` | `2` | registry benchmark cell value |

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). *Multivariate instrument standardization*. Analytical Chemistry 63(23), 2750–2756. https://doi.org/10.1021/ac00023a016 — same paper as `ds`; PDS is introduced in §3 (piecewise local regression with a sliding window of width 2w+1).

### Mathematical principle

PDS generalises DS by allowing the transfer to vary across wavelength bands. For each wavelength $j$ on the primary instrument, a local regression maps a window of $\pm w$ wavelengths from the secondary instrument: $\hat{x}_{\mathrm{primary}, j} = \mathbf{x}_{\mathrm{secondary}, j-w:j+w} \cdot \mathbf{f}_j$. The full transfer matrix is then **banded**: only $\pm w$ off-diagonal columns per row are non-zero.

PDS handles wavelength-dependent inter-instrument behaviour — wavelength-axis drift, resolution differences, detector non-linearities — that DS cannot. The window half-width $w$ controls the locality: $w=0$ recovers a diagonal-only transfer, $w \to p/2$ recovers DS.

PDS is the de-facto standard in NIR / FT-IR calibration transfer; the `prospectr` R package's implementation is considered canonical.

### Appropriate uses

Local-window instrument standardization when wavelength-specific transfer maps are more plausible than one global map.

### Limits and validation

Window width and paired-standard coverage control extrapolation; boundary wavelengths have less contextual support.

### Implementation

`n4m_domain_adaptation_pds_fit` (TransformerMixin in tier 2). Reference: R `prospectr::pds`. Note: pls4all applies the transpose convention so that `transform(X_secondary)` returns the standardised primary-instrument estimate.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_pds_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L147). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`pds_fit(X_source, X_target, window_half_width = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- pds_fit(X_source, X_target)
```

**MATLAB / Octave (source-verified):** [`pds(X_source, X_target, window_half_width)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pds.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_base`** (R · r) — `base` R 4.3.3 · strict (rmse_rel ≤ 1e-08) — Base R QR solves the same fixed ridge penalty (1e-6) as this fit route. DS centers all bands and restores the target means, while PDS uses a local band window through the origin.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)