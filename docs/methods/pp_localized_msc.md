# `pp_localized_msc` — Localized moving-window multiplicative scatter correction

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_localized_msc_*`

## Description

Feature-wise MSC using a moving local wavelength window.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `window_size` | `int` | `32` |
| `reference` | `—` | `None` |
| `eps` | `float` | `1e-12` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_localized_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L304) · [`n4m_transform_localized_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L307) · [`n4m_transform_localized_msc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L309) · [`n4m_transform_localized_msc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L314) · [`n4m_transform_localized_msc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L311). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scatter import LocalizedMSC
```

Source signature: [`LocalizedMSC()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/advanced.py#L330).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_localized_msc.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1705)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_localized_msc.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

No single paper canonically defines this implementation. It is a moving-window extension of Geladi, MacDougall & Martens (1985), https://doi.org/10.1366/0003702854248656.

### Mathematical principle

At each wavelength, a local window is regressed on the corresponding reference window to obtain an intercept and slope; the center value is corrected by those local coefficients. The fitted reference is either supplied or learned from the training mean.

### Appropriate uses

Correcting scatter whose offset or gain changes gradually across the wavelength axis.

### Limits and validation

Local regressions become unstable in flat windows or with small windows; `eps` only guards degeneracy. Moving coefficients can distort broad bands and require a stable reference.

### Implementation

`n4m.transform.scatter.LocalizedMSC` wraps `n4m_transform_localized_msc_*`; the local regressions are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_localized_msc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702854248656; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: PSNV pmsc fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc.
Centered overlapping windows truncated at the edges, with a supplied frozen calibration reference.

[Package source or manual](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/Matlab/pmsc.m)

Use preset=psnv and window_size=5. 3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.3376e-12 and relative 5.53063e-12.

Three campaign spectral widths, including uneven segments for the nonoverlapping operations.
All transformed held-out channels, including edge windows.

3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.3376e-12 and relative 5.53063e-12.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)