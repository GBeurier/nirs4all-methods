# `qualification` — n4m.metrics.preflight.qualification

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.qualification` · _Catalog id_: `diagnostics.preflight_qualification`

## API surface

**C ABI:** [`n4m_preflight_local_contrast`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L179) · [`n4m_preflight_nearest_neighbors`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L151) · [`n4m_preflight_pairs_within_tolerance`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L395) · [`n4m_preflight_pca_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L94) · [`n4m_preflight_summary_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L137). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`pca(x: ArrayLike, n_components: int)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/preflight.py#L110).

```python
from n4m.metrics.preflight import pca

result = pca(X, 2)
```

For the PCA check, put one spectrum in each row of X. This example keeps two components.

**R (source-verified):** [`preflight_pca(x, components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preflight.R).

```r
library(n4m)
result <- preflight_pca(X, 2)
```

For the PCA check, use one row per spectrum and one column per wavelength.

**MATLAB / Octave (source-verified):** [`n4m.preflight_pca(x, components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/preflight_pca.m).

```matlab
addpath('bindings/matlab');
result = n4m.preflight_pca(X, 2);
```

For the PCA check, use one row per spectrum and one column per wavelength.

**JavaScript / WASM (source-verified):** [`preflightPca(X, 2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/preflightDiagnostics.ts).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = n4m.preflightPca(X, 2);
```

Use matrices with rows, cols and a row-major Float64Array named data. For the PCA check, put one spectrum in each row of X. This example keeps two components.

**Rust (source-verified):** [`n4m::preflight::pca`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/preflight.rs).

```rust
use n4m::preflight::pca;
use n4m::Context;

let ctx = Context::new()?;
let result = pca(&ctx, x, 2)?;
```

For a two-component PCA check, use a MatrixRef with one row per spectrum and one column per wavelength.

### Parameters

This table gives the parameters of the Python function `pca`.

| Name | Type | Default |
|------|------|---------|
| `x` | `ArrayLike` | `required` |
| `n_components` | `int` | `required` |

## Explanations

### Bibliographic source

This kernel bundle has no single canonical paper. The noise proxy smooths with the Savitzky–Golay filter (Savitzky & Golay, 1964, *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*, https://doi.org/10.1021/ac60214a047). Repeatability reports the one-way random-effects ICC(1,1) (Shrout & Fleiss, 1979, *Intraclass correlations: uses in assessing rater reliability*, https://doi.org/10.1037/0033-2909.86.2.420). Factor association uses eta² with the one-way ANOVA F statistic, or Cramér's V with the Pearson chi-square statistic.

### Mathematical principle

PCA returns centered scores, loadings and $k$ eigenvalues (ddof=1) plus the exact full-spectrum moments $\sum\lambda$ and $\sum\lambda^2$. Repeatability returns, per feature, the pooled within-group SD and, for balanced groups of $r$ repeats, $ICC(1,1)=(MS_B-MS_W)/(MS_B+(r-1)MS_W)$. The summary returns count, min, max, mean, sample SD and type-7 quartiles. Nearest neighbors are Euclidean and can exclude rows of the same group. Local contrast compares target disagreement among neighbors with the disagreement expected over all admissible rows. The noise proxy is the RMS of $x-\mathrm{SG}(x)$ over interior features divided by the white-noise residual gain $g=\sqrt{\sum_k(\delta_k-w_k)^2}$. Tolerance pairs list row pairs whose RMS feature difference is at most a tolerance. Factor association returns eta² and F, or Cramér's V and chi-square, with an optional seeded permutation p-value $(1+b)/(1+B)$.

### Appropriate uses

Qualifying a spectral dataset before modelling: spectral rank and dominance, replicate repeatability, local target structure, a smoothing-based noise level, near-duplicate rows, and association between metadata factors and the target.

### Limits and validation

These are descriptive diagnostics, not model-validation scores. The noise proxy assumes equally spaced features and a locally polynomial signal; it is not an SNR. ICC is computed only for balanced complete groups and is NaN otherwise. The association test assumes exchangeable units and permutes targets as one unrestricted block. A PCA whose guaranteed work bound (QL iteration at its ceiling) exceeds 40 billion compensated product equivalents or whose live buffers exceed 1 GiB, and permutation tests above 250 million operations, return `N4M_ERR_UNSUPPORTED`; neighbor and pair searches are exhaustive and quadratic in rows.

### Implementation

The example uses `pca`. Choose among eight functions in `n4m.metrics.preflight`.

- `pca` returns scores, loadings, sample eigenvalues and full-spectrum moments.
- `repeatability` estimates pooled within-group SD and ICC(1,1) by channel.
- `summary` gives counts, extrema, mean, sample SD and quartiles.
- `nearest_neighbors` finds Euclidean neighbours and can exclude the same group.
- `local_contrast` compares target disagreement among neighbours with that among eligible rows.
- `noise_proxy` scales Savitzky–Golay residuals by their white-noise gain.
- `pairs_within_tolerance` lists row pairs within a specified RMS difference.
- `factor_association` measures association with a target and optionally tests it by permutation.

The separate `snv` function standardizes each row and can average replicates.

### Sources and provenance

https://doi.org/10.1021/ac60214a047; https://doi.org/10.1037/0033-2909.86.2.420; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

## Qualification

The primary reference uses NumPy / SciPy preflight kernels (composed stock primitives).
Archived SciPy and NumPy kernels. The additional Python SDK control compares PCA eigenvalues.

Identical replicates with distinct group means give pooled within-group SD zero and ICC one. This checks the repeatability component of the preflight protocol.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_identical_replicates_have_unit_icc`

## Catalog note

Dataset checks cover spectral rank, repeatability, summary statistics, neighbours, local contrast, residual noise, similar pairs and factor association. SNV can also average normalized replicates.


_See also_: [methods index](index.md).