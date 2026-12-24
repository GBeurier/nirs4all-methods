# `pp_piecewise_direct_standardization` — Piecewise direct standardization (PDS)

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_piecewise_direct_standardization_*`

## Description

PDS: local regressions mapping source windows to target wavelengths.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `window_size` | `int` | `5` |
| `fit_intercept` | `bool` | `True` |
| `ridge` | `float` | `0.0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_piecewise_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L153) · [`n4m_domain_adaptation_piecewise_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L156) · [`n4m_domain_adaptation_piecewise_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L158) · [`n4m_domain_adaptation_piecewise_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L164) · [`n4m_domain_adaptation_piecewise_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L161). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.domain_adaptation.standardization import piecewise_direct_standardization
```

Source signature: [`piecewise_direct_standardization(X_source, X_target, X = None, window_size: int = 5, fit_intercept: bool = True, ridge: float = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L9822).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_piecewise_direct_standardization.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1843)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_piecewise_direct_standardization.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Bouveresse & Massart (1996), *Improvement of the piecewise direct standardisation procedure for the transfer of NIR spectra for multivariate calibration*, Chemometrics and Intelligent Laboratory Systems 32(2), 201–213, https://doi.org/10.1016/0169-7439(95)00074-7. The direct standardization it extends is Wang, Veltkamp & Kowalski (1991), *Multivariate instrument standardization*, Analytical Chemistry 63(23), 2750–2756, https://doi.org/10.1021/ac00023a016; the piecewise variant applied to NIR spectrometers is described in Wang & Kowalski (1992), *Calibration Transfer and Measurement Stability of Near-Infrared Spectrometers*, Applied Spectroscopy 46(5), 764–771, https://doi.org/10.1366/0003702924124808.

### Mathematical principle

For target channel $j$, the paired target values are regressed by least squares, with an intercept (`fit_intercept`) and optional `ridge`, on the source channels of the window $[j-h,\,j+h]$ with $h=\lfloor \mathrm{window\_size}/2\rfloor$, clipped at the spectrum ends. The local coefficients form a banded transfer map applied to new source spectra.

### Appropriate uses

Instrument transfer when wavelength-local response differences make one dense global DS map unnecessarily flexible.

### Limits and validation

Requires aligned paired standards. Window width trades locality against conditioning; edge windows differ in size and local linear maps cannot correct nonlinear detector effects. With too few pairs for a window, or a window of lower rank, the regression has the minimum norm, as in direct standardization. An even `window_size` spans `window_size + 1` channels. The agreement with the published implementation below holds for odd `window_size` and windows of at most n_pairs − 1 channels.

### Implementation

`n4m.domain_adaptation.standardization.PiecewiseDirectStandardization` uses `n4m_domain_adaptation_piecewise_direct_standardization_*`; window regressions are implemented in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_domain_adaptation_piecewise_direct_standardization_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0169-7439(95)00074-7; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: specProc::pds + predict 0.9.0.
Paired standards, odd window_size, no ridge, fit_intercept=True, full local rank. specProc win=(window_size−1)/2, ncomp=window_size, alpha=0.

[Package source or manual](https://cran.r-project.org/web/packages/specProc/refman/specProc.html)

R 4.3.3, direct package fit and S3 predict on held-out source rows.

32 transfer pairs and five held-out source rows, with exact and noisy targets.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. At radius three, local QR at 50 and 80 digits and the MF6 conditioning test check both arms. On the two held-out fixtures, n4m differs from QR by at most 4.0e-15. The stock SIMPLS error reaches 1.97e-10 and depends on BLAS.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_transfer`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)