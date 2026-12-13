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

Barnes, R. J., Dhanoa, M. S. and Lister, S. J. (1989). Standard Normal Variate Transformation
and De-Trending of Near-Infrared Diffuse Reflectance Spectra. Applied Spectroscopy 43(5),
772-777. [DOI](https://doi.org/10.1366/0003702894202201).

### Mathematical principle

Each spectrum is independently centered and scaled: $x'_i=(x_i-\bar{x}_i)/s_i$, with optional centering, scaling, and configurable `ddof` (default 0, the population standard deviation). Row statistics make the transform stateless across samples.

For row $x$ of width $p$ and mean $\bar x$, estimate $s^2=\sum_j(x_j-\bar x)^2/(p-\mathrm{ddof})$. Use the optional centring and scaling independently. At zero spread, the default uses unit scale and the alternative yields NaN if scaling is enabled.

### Appropriate uses

Remove each spectrum's overall offset and amplitude by standardizing its channel intensities.

Use SNV when an additive offset and multiplicative scatter dominate nuisance variation. Very
small within-spectrum spread can amplify noise. Removing overall amplitude can also remove
concentration information. For nonempty spectra with scaling enabled, use `0 <= ddof <
n_features`. With scaling disabled, variance is unused and any nonnegative C-int `ddof` is
accepted.

### Limits and validation

For varying rows at two widths, the primary matched to 4.44e-16 absolute and 9.12e-15
relative. SciPy matched to 8.88e-16 absolute and 9.05e-15 relative. All seven constant-row
channel classifications matched each package exactly. See the <a href="../divergence-register.html#preprocessing.scatter.snv">SNV divergences</a>.

### Implementation

The rowwise transformer exposes the zero-spread policy through its generic role. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/snv.c).

To reproduce the primary R `prospectr::standardNormalVariate` 0.2.8 on finite spectra with at
least two channels, set `with_mean=true`, `with_std=true`, `ddof=1` and `zero_spread=nan`.
For secondary SciPy 1.17.1 `stats.zscore(axis=1, ddof=0)`, keep both flags and the NaN policy
and set `ddof=0`. Both packages return NaN on constant rows in these configurations. The
equivalent NumPy mean-and-standard-deviation control also covers the default unit-scale
policy on zero spread and the centre-only and scale-only modes.

The ABI-2 implementation is the `n4m_transform_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://CRAN.R-project.org/package=prospectr; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/snv.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)