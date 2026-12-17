# `spectral_noise_proxy` — n4m.diagnostics.spectral_noise_proxy

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.spectral_noise_proxy` · _Catalog id_: `diagnostics.spectral_noise_proxy`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (verified public re-export):** `from n4m.roles import SpectralNoiseProxy`

**Signature:** [`SpectralNoiseProxy(*, valid_mask = ())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3180)

**R (source-verified):** [`n4m_spectral_noise_proxy(valid_mask = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R).

```r
library(n4m)
result <- n4m_spectral_noise_proxy()
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/diagnostics_spectral_noise_proxy.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

### Parameters

| Name | Type | Default |
|---|---|---|
| `valid_mask` | `—` | `()` |

## Explanations

### Bibliographic source

A declared noise proxy under an approximately smooth signal, using normal-scaled MAD. SciPy documents the median absolute deviation definition used by the independent oracle: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html.

### Mathematical principle

For each row, median absolute deviation of index-space second differences is multiplied by 1.4826/sqrt(6). The sqrt(6) removes variance inflation for independent equal-variance white noise under differencing twice. Native summaries expose mean absolute amplitude, amplitude/noise and 20log10 of that positive finite ratio. Bandwise ratios divide each interior feature's absolute valid mean by its across-row second-difference MAD scale; native outputs retain their finite minimum, median and first minimum index.

### Appropriate uses

Describing high-frequency variation on an explicitly declared index-grid protocol and comparing that same protocol on identical populations and masks.

### Limits and validation

Smooth signal structure, correlated/heteroscedastic noise and nonuniform physical sampling can invalidate an instrumental interpretation. This is not instrument SNR and is distinct from the existing SG residual/noise-gain estimator. Zero estimated noise does not create an infinite or arbitrarily large finite ratio.

### Implementation

One mask-aware native procedure with per-row sparse availability and native global median/noise ratio and bandwise summaries. Independent NumPy reductions validate normalization, dB, masks and bandwise aggregation; no MAD or percentile is recomputed by a binding.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

## Qualification

The primary reference uses NumPy second differences and Gaussian MAD normalization (composed stock primitives).

The row [0,0,-1,-2,-2] has second differences [-1,0,1] and noise estimate 1.4826/sqrt(6).

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_second_difference_noise_for_three_known_residuals`

## Catalog note

Versioned descriptive protocol with native global and bandwise aggregates and explicit availability; see docs/intrinsic_diagnostics_contract.v1.json.


_See also_: [methods index](index.md).