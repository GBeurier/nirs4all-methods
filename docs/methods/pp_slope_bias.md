# `pp_slope_bias` — Slope-and-bias prediction correction

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_slope_bias_*`

## Description

Linear slope/bias correction for transferred predictions.

## Parameters

_No constructor parameters._

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_slope_bias_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L169) · [`n4m_domain_adaptation_slope_bias_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L171) · [`n4m_domain_adaptation_slope_bias_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L172) · [`n4m_domain_adaptation_slope_bias_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L178) · [`n4m_domain_adaptation_slope_bias_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L175). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.domain_adaptation.standardization import SlopeBiasCorrection
```

Source signature: [`SlopeBiasCorrection()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/advanced.py#L160).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_slope_bias.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1831)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_slope_bias.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

No single canonical paper defines this two-parameter post-calibration operation. It is ordinary least-squares bias/slope correction, with source code as the exact specification.

### Mathematical principle

Given paired source predictions $x$ and target values $y$, fit estimates $y=ax+b$ by closed-form OLS. Transform returns $ax+b$ for new source predictions; it acts on a one-dimensional prediction vector, not on spectra.

### Appropriate uses

Correcting a stable linear bias and gain error after moving a calibration between instruments or populations.

### Limits and validation

A constant source prediction makes the slope unidentified. The correction cannot fix nonlinear, heteroscedastic, or wavelength-specific transfer errors and needs paired target values.

### Implementation

`n4m.domain_adaptation.standardization.SlopeBiasCorrection` wraps `n4m_domain_adaptation_slope_bias_*`; the closed-form fit is in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_domain_adaptation_slope_bias_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp#L499-L523

## Qualification

Primary reference: specProc::slope_bias + predict 0.9.0.
Single nonconstant source prediction and paired response, with slope and bias enabled.

[Package source or manual](https://cran.r-project.org/web/packages/specProc/refman/specProc.html)

R 4.3.3, direct package fit and S3 predict on held-out source rows.

32 transfer pairs and five held-out source rows, with exact and noisy targets.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Two of two pass; maximum absolute 1.33227e-15 and relative 1.91998e-15.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_transfer`

Planted independent slope and intercept per channel.
Exact affine-correction witness.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_catalog_analytic_profiles.py:test_slope_bias_applies_fitted_affine_correction`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)