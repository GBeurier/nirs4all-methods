# `pp_detrend` — Polynomial spectral detrending

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_detrend_*`

## Description

Polynomial baseline subtraction.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `polyorder` | `int` | `1` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_detrend_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L14) · [`n4m_transform_detrend_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L16) · [`n4m_transform_detrend_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L17). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import Detrend
```

Source signature: [`Detrend(polyorder: int = 1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L12).

**R (source-verified):** [`detrend_transform(X, polyorder = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preprocessing.R).

```r
library(n4m)
result <- detrend_transform(X)
```

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_detrend.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Barnes, Dhanoa & Lister (1989), *Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra*, Applied Spectroscopy 43(5), 772–777, https://doi.org/10.1366/0003702894202201.

### Mathematical principle

For each row, least squares fits a polynomial of degree `polyorder` against the channel position (0, 1, …, n−1) by Householder QR on the descending-power Vandermonde matrix and subtracts the fitted curve. Degree zero removes the row mean, degree one removes offset and slope, and higher degrees remove progressively curved backgrounds.

### Appropriate uses

Removing smooth per-spectrum baseline drift before calibration, often after or alongside scatter normalization.

### Limits and validation

A high polynomial degree can remove broad chemical bands or oscillate near edges; channel positions are treated as equally spaced unless the data were resampled.

### Implementation

`n4m.transform.baseline.Detrend` uses `n4m_transform_detrend_*`; the row-wise least-squares fit is implemented in `preprocessing/baselines/detrend.c`. Primary reference: `scipy.signal.detrend` (established package). Secondary reference: Python `pybaselines.Baseline.poly` (pybaselines 1.2.1, D. Erb, established package, `poly_order = polyorder`), `equivalent`: max abs difference 1.2e-14 (worst budget ratio 0.001, atol 1e-12 + rtol 1e-10) for polynomial orders 0 to 3 on the three campaign scenarios. Parity test: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.

The ABI-2 implementation is the `n4m_transform_detrend_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/detrend.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)