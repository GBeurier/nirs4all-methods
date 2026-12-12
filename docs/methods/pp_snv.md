# `pp_snv` — Standard normal variate (SNV)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_snv_*`

## Description

Standard Normal Variate normalisation.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `with_mean` | `bool` | `True` |
| `with_std` | `bool` | `True` |
| `ddof` | `int` | `0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L25) · [`n4m_transform_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L27) · [`n4m_transform_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L28). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.metrics.preflight import snv
```

Source signature: [`snv(x: ArrayLike, *, groups: ArrayLike | None = None, n_groups: int | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/preflight.py#L283).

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

## Explanations

### Bibliographic source

Barnes, Dhanoa & Lister (1989), *Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra*, Applied Spectroscopy 43(5), 772–777, https://doi.org/10.1366/0003702894202201.

### Mathematical principle

Each spectrum is independently centered and scaled: $x'_i=(x_i-\bar{x}_i)/s_i$, with optional centering, scaling, and configurable `ddof` (default 0, the population standard deviation). Row statistics make the transform stateless across samples.

### Appropriate uses

Reducing additive and multiplicative scatter caused by particle size or optical path variation in diffuse-reflectance spectra.

### Limits and validation

Near-constant spectra have unstable scale, and SNV removes absolute row amplitude that may contain analyte information. It does not remove wavelength-dependent baselines. For nonempty input, scaling requires `0 <= ddof < n_features`; an invalid denominator is refused before output or bound writes, even for constant or non-finite rows. A valid constant row keeps the zero-standard-deviation fallback and returns an exact zero row, where R `prospectr::standardNormalVariate` returns NaN (0 / 0). With `with_std=False`, variance is unused and any nonnegative C-int `ddof` remains valid. With centering disabled but scaling enabled, SD is still computed about the row mean. prospectr has a single option set, centre and scale with the sample standard deviation (`ddof=1`). SciPy `stats.zscore(axis=1, ddof=0)` covers the default on nonconstant rows and returns NaN on constant rows. The NumPy control also covers center-only and scale-only modes.

The SDK suite separates the constant-row test from the nonconstant spectra used to compare `prospectr`. Both use tall, wide, and square matrices with an isolated outlier. The release matrix derives the applicability of `prospectr` from the archived parameters and input rows. When a scenario uses options the R function cannot express, the matrix records the reason and the archive identity.

### Implementation

`n4m.transform.scatter.SNV` wraps `n4m_transform_snv_*`; row mean/variance and flags are in `preprocessing/scatter/snv.c`. Primary reference: R `prospectr::standardNormalVariate` (prospectr 0.2.8, A. Stevens and L. Ramirez-Lopez, established package): max abs difference 1.3e-15 on the three campaign scenarios (tall, wide and square matrices), inside the budget (atol 1e-12 + rtol 1e-10); domain `ddof=1`, centre and scale. Secondary SciPy 1.17.1 qualifies the default `ddof=0` on nonconstant spectra (max abs 8.9e-16 at two widths). See the discrepancy register for constant rows. Parity tests: `benchmarks/cross_binding/tests/test_published_references_scatter.py::test_snv_matches_prospectr_standard_normal_variate` and `bindings/python/tests/test_catalog_preprocessing_references.py`.

The ABI-2 implementation is the `n4m_transform_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://CRAN.R-project.org/package=prospectr; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/snv.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)