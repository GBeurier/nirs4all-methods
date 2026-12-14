# `snv` — n4m.metrics.preflight.snv

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.snv` · _Catalog id_: `diagnostics.preflight_snv`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_snv_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L371). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.preflight import snv`

**Signature:** [`snv(x: ArrayLike, *, groups: ArrayLike | None = None, n_groups: int | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/preflight.py#L283)

**R (source-verified):** [`snv_transform(X, with_mean = TRUE, with_std = TRUE, ddof = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preprocessing.R).

```r
library(n4m)
result <- snv_transform(X)
```

**MATLAB / Octave (source-verified):** [`snv_transform(X, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/snv_transform.m).

```matlab
addpath('bindings/matlab')
result = n4m.snv_transform(X);
```

### Parameters

| Name | Type | Default |
|---|---|---|
| `x` | `ArrayLike` | `required` |
| `groups` | `ArrayLike \| None` | `None` |
| `n_groups` | `int \| None` | `None` |

## Explanations

### Bibliographic source

Barnes, Dhanoa and Lister (1989), Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra. https://doi.org/10.1366/0003702894202201.

### Mathematical principle

Center each spectrum and divide by its population standard deviation before averaging within replicate groups. For a nonconstant spectrum $x$ of width $p$, use $z_j=(x_j-\bar x)/\sqrt{\sum_i(x_i-\bar x)^2/p}$.

### Appropriate uses

Compare spectral shapes across repeated scans with different baselines and amplitudes.

### Limits and validation

Absolute intensity information is lost. Inspect near-constant rows and the reported error bounds before comparing groups.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Reduce additive and multiplicative scatter before comparing replicate spectra.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

No published implementation verified. The independent Preflight profile in bindings/python/tests/test_catalog_preflight_references.py checks the full Grouped standard normal variate output by composition.

## Catalog note

Generic procedure for n4m_preflight_snv_compute.


_See also_: [methods index](index.md).