# `pp_lsnv` — Local standard normal variate (LSNV)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_local_snv_*`

## Description

Sliding-window (local) SNV.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `window` | `int` | `11` |
| `pad_mode` | `str` | `'reflect'` |
| `constant_value` | `float` | `0.0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_local_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L40) · [`n4m_transform_local_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L43) · [`n4m_transform_local_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L44). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.scatter import LSNV
```

Source signature: [`LSNV(window: int = 11, pad_mode: str = 'reflect', constant_value: float = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/preprocessing.py#L79).

**R (source-verified):** [`local_snv_transform(X, window = 11L, pad_mode = "reflect", constant_value = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preprocessing.R).

```r
library(n4m)
result <- local_snv_transform(X)
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_lsnv.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

No single canonical paper defines this sliding-window variant. It locally applies the SNV concept of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201.

### Mathematical principle

For each wavelength, LSNV computes the mean and standard deviation in a centered window of the same spectrum and standardizes the center sample. The population variance is evaluated with centered differences. A constant window produces zero. Reflect, edge, or constant padding supplies the boundary values.

### Appropriate uses

Removing wavelength-dependent local offset and scale variation that one global SNV cannot represent.

### Limits and validation

It can suppress broad chemical bands and amplify noise where local variance is small. Window width and padding materially affect the output, especially near edges.

### Implementation

`n4m.transform.scatter.LSNV` calls `n4m_transform_local_snv_*`; rolling statistics and padding modes are implemented in `preprocessing/scatter/local_snv.c`.

The ABI-2 implementation is the `n4m_transform_local_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/local_snv.c

## Qualification

Primary reference: PSNV::psnv 0.1.0.
Odd moving windows with truncated edges and sample standard deviation.

[Package source or manual](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/R/R/psnv.R)

Use preset=psnv for PSNV::psnv with method=simple. 9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.0103e-14 and relative 3.41171e-13.

- Secondary: PSNV psnv fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc (`equivalent-on-domain`). Compare Methods with `preset=psnv` against the authors' MATLAB routine in GNU Octave 10.3.0 using the same window width.
  9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.07969e-14 and relative 1.39493e-12.

Three campaign spectral widths, including uneven segments for the nonoverlapping operations.
All transformed held-out channels, including edge windows.

9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.0103e-14 and relative 3.41171e-13.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)