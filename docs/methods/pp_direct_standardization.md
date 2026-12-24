# `pp_direct_standardization` — Direct standardization (DS)

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_direct_standardization_*`

## Description

Direct standardization transfer map between paired instruments.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `fit_intercept` | `bool` | `True` |
| `ridge` | `float` | `0.0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L122) · [`n4m_domain_adaptation_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L124) · [`n4m_domain_adaptation_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L126) · [`n4m_domain_adaptation_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L132) · [`n4m_domain_adaptation_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L129). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.domain_adaptation.standardization import direct_standardization
```

Source signature: [`direct_standardization(X_source, X_target, X = None, fit_intercept: bool = True, ridge: float = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L9788).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_direct_standardization.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1837)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_direct_standardization.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991), *Multivariate instrument standardization*, Analytical Chemistry 63(23), 2750–2756, https://doi.org/10.1021/ac00023a016.

### Mathematical principle

Using n paired source and target spectra, DS fits a global affine map $X_s F+\mathbf{1}a\approx X_t$. Without ridge, F is the minimum-norm least-squares solution $F=X_{s,c}^{+}X_{t,c}$ on column-centred rows, with $a=\bar x_t-F^\top\bar x_s$; the pseudo-inverse keeps the singular values above max(n, p)·eps·‖X_s‖ (X_s before centring, whose rounding they would otherwise fit), so with n − 1 ≤ p channels the map is the minimum-norm one, as in the published DS. With `fit_intercept=false` the rows are not centred. With `ridge > 0` the normal equations are regularized, including the intercept coefficient.

### Appropriate uses

Transferring a calibration between instruments or measurement conditions when representative paired standards are available.

### Limits and validation

It requires paired samples and assumes one global linear relation. With many wavelengths the map can overfit unless regularized; extrapolation beyond transfer standards is unsafe. Methods releases before 1.7.0 returned an arbitrary exact fit, not the minimum-norm map, when n − 1 ≤ p.

### Implementation

`n4m.domain_adaptation.standardization.DirectStandardization` and the generic role wrap `n4m_domain_adaptation_direct_standardization_*`; the SVD-based fit is in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_domain_adaptation_direct_standardization_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1021/ac00023a016;https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: specProc::ds + predict 0.9.0.
Matched paired standards, fit_intercept=True, ridge=0; use all singular values above specProc's relative tolerance 1e-8.

[Package source or manual](https://cran.r-project.org/web/packages/specProc/refman/specProc.html)

R 4.3.3, direct package fit and S3 predict on held-out source rows.

32 transfer pairs and five held-out source rows, with exact and noisy targets.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Six of six pass; maximum absolute 1.13687e-13 and relative 1.80429e-12.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_transfer`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)