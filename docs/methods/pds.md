# `pds` — Piecewise Direct Standardisation

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (chemotools.adaptation.PiecewiseDirectStandardization)

## Description

PDS — Piecewise Direct Standardization (§13)

> **Registry note** — Base R augmented QR with the native benchmark's fixed 1e-6 ridge penalty for each window of source bands and no intercept.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `window_half_width` | `int` | `2` | Half-width (in channels) of the PDS local regression window. |
| `local_model` | `enum` | `least_squares` | Choices: least_squares, pls |
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `scale` | `bool` | `True` |  |
| `blend` | `double` | `0.0` |  |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `chemotools` | chemotools PiecewiseDirectStandardization | `local_model=pls` | — |
| `specproc` | specProc PDS | `local_model=pls`, `scale=false` | — |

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

## Qualification

Primary reference: chemotools.adaptation.PiecewiseDirectStandardization c7a53094c3b4ec789e3e4985c5bea95870426298.
preset=chemotools maps window_half_width to window_length, with n_components=2 and scale=True. Two diagonal transfer designs and four asymmetric, offset paired designs at half-widths 1/2, including duplicate neighboring calibration columns with at least two resolved latent directions in each local fit.

[Package source or manual](https://github.com/paucablop/chemotools/blob/c7a53094c3b4ec789e3e4985c5bea95870426298/chemotools/adaptation/_piecewise_direct_standardization.py)

Wang-style local PLS. Slave standards are X, master standards are X_source. 6/6 portable CLI cells passed. Maximum absolute 3.55271e-15 and relative 2.65742e-13.

- Secondary: specProc::pds 0.9.0 (`equivalent-on-domain`). preset=specproc, centered unscaled local PLS. Two diagonal cases use blend 0.3; two asymmetric offset cases at half-width 1/2 use blend 0.
  4/4 portable CLI cells pass. Maximum absolute 1.00570e-12 and relative 5.45435e-11.

- Secondary: spectral_predict.calibration_transfer.estimate_pds/apply_pds 929dea86755921b5668d6f6179037465eb22e324 (`equivalent-on-domain`). local_model=least_squares, local through-origin pseudoinverse. Actual test map is diagonal with zero offset, at widths 4 and 9 and half-width 1.
  2/2 portable CLI cells pass. Maximum absolute 2.66454e-15 and relative 4.96388e-15.

preset=chemotools maps window_half_width to window_length, with n_components=2 and scale=True. Two diagonal transfer designs and four asymmetric, offset paired designs at half-widths 1/2, including duplicate neighboring calibration columns with at least two resolved latent directions in each local fit.
All held-out wavelength predictions, including both window boundaries.

6/6 portable CLI cells passed. Maximum absolute 3.55271e-15 and relative 2.65742e-13. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_pds_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L205). Use the linked public header for the exact signature, configuration, and result handles.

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

- 📐 **Primary** — chemotools.adaptation.PiecewiseDirectStandardization (Python, established-package): Wang-style local PLS. Slave standards are X, master standards are X_source. 6/6 portable CLI cells passed. Maximum absolute 3.55271e-15 and relative 2.65742e-13.. The native and published calls use the same calibration matrix.

- **Secondary** — specProc::pds (R) · `equivalent-on-domain` with `preset=specproc`. preset=specproc, centered unscaled local PLS. Two diagonal cases use blend 0.3; two asymmetric offset cases at half-width 1/2 use blend 0. 4/4 portable CLI cells pass. Maximum absolute 1.00570e-12 and relative 5.45435e-11.

- **Secondary** — spectral_predict.calibration_transfer.estimate_pds/apply_pds (Python) · `equivalent-on-domain` · registered comparison: local_model=least_squares, local through-origin pseudoinverse. Actual test map is diagonal with zero offset, at widths 4 and 9 and half-width 1.

- **Parity evidence** — 6/6 portable CLI cells passed. Maximum absolute 3.55271e-15 and relative 2.65742e-13. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)