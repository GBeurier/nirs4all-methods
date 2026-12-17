# `pp_piecewise_snv` — Piecewise standard normal variate

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_piecewise_snv_*`

## Description

Apply SNV independently inside fixed wavelength intervals.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `window_size` | `int` | `32` |
| `ddof` | `int` | `0` |
| `eps` | `float` | `1e-12` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_piecewise_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L278) · [`n4m_transform_piecewise_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L281) · [`n4m_transform_piecewise_snv_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L282) · [`n4m_transform_piecewise_snv_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L287) · [`n4m_transform_piecewise_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L284). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scatter import PiecewiseSNV
```

Source signature: [`PiecewiseSNV(window_size: int = 32, ddof: int = 0, eps: float = 1e-12)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/advanced.py#L255).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_piecewise_snv.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1723)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_piecewise_snv.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

No single paper canonically defines this interval variant. It applies the SNV normalization of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201, independently by interval.

### Mathematical principle

The axis is partitioned into non-overlapping windows of `window_size`. Within each window, each row is centered by its local mean and divided by its local standard deviation using `ddof`, with variance floored by `eps`.

### Appropriate uses

Removing region-dependent scatter while preserving separation between spectral regions better than a single global SNV statistic.

### Limits and validation

Window boundaries can cause jumps, and low-variance or narrow intervals amplify noise. Local normalization may erase broad analyte differences between regions.

### Implementation

`n4m.transform.scatter.PiecewiseSNV` calls `n4m_transform_piecewise_snv_*`; the exact interval and variance rules are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_piecewise_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: PSNV::lsnv 0.1.0.
Nonoverlapping balanced segments with sample standard deviation. The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively.

[Package source or manual](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/R/R/lsnv.R)

Use preset=psnv with 3, 4 and 3 segments for widths 48, 63 and 96, respectively. 3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.33227e-15 and relative 9.68686e-14.

- Secondary: PSNV lsnv fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc (`equivalent-on-domain`). Compare Methods with `preset=psnv` against the authors' MATLAB implementation in GNU Octave 10.3.0. The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively.
  3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.

The widths 48, 63 and 96 use 3, 4 and 3 segments, respectively. Uneven segment sizes are retained.
All transformed held-out channels, including edge windows.

3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.33227e-15 and relative 9.68686e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)