# `qualification` — n4m.metrics.preflight.qualification

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.qualification` · _Catalog id_: `diagnostics.preflight_qualification`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_local_contrast`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L179) · [`n4m_preflight_nearest_neighbors`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L151) · [`n4m_preflight_pairs_within_tolerance`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L395) · [`n4m_preflight_pca_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L94) · [`n4m_preflight_summary_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L137). Use the linked public header for the exact signature, configuration, and result handles.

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

Eight caller-buffer kernels. PCA returns centered scores, loadings and $k$ eigenvalues (ddof=1) plus the exact full-spectrum moments $\sum\lambda$ and $\sum\lambda^2$. Repeatability returns, per feature, the pooled within-group SD and, for balanced groups of $r$ repeats, $ICC(1,1)=(MS_B-MS_W)/(MS_B+(r-1)MS_W)$. The summary returns count, min, max, mean, sample SD and type-7 quartiles. Nearest neighbors are Euclidean and can exclude rows of the same group. Local contrast compares target disagreement among neighbors with the disagreement expected over all admissible rows. The noise proxy is the RMS of $x-\mathrm{SG}(x)$ over interior features divided by the white-noise residual gain $g=\sqrt{\sum_k(\delta_k-w_k)^2}$. Tolerance pairs list row pairs whose RMS feature difference is at most a tolerance. Factor association returns eta² and F, or Cramér's V and chi-square, with an optional seeded permutation p-value $(1+b)/(1+B)$.

### Appropriate uses

Qualifying a spectral dataset before modelling: spectral rank and dominance, replicate repeatability, local target structure, a smoothing-based noise level, near-duplicate rows, and association between metadata factors and the target.

### Limits and validation

These are descriptive diagnostics, not model-validation scores. The noise proxy assumes equally spaced features and a locally polynomial signal; it is not an SNR. ICC is computed only for balanced complete groups and is NaN otherwise. The association test assumes exchangeable units and permutes targets as one unrestricted block. A PCA whose guaranteed work bound (QL iteration at its ceiling) exceeds 40 billion compensated product equivalents or whose live buffers exceed 1 GiB, and permutation tests above 250 million operations, return `N4M_ERR_UNSUPPORTED`; neighbor and pair searches are exhaustive and quadratic in rows. The PCA limit is a working bound, not a browser performance qualification: the WebAssembly kernel alone (Methods 1.3.11, Node 24) took 0.51 s for 650 x 650, k = 10.

### Implementation

The ABI-2 symbols `n4m_preflight_{pca_compute,repeatability_compute,summary_compute,nearest_neighbors,local_contrast,noise_proxy_compute,pairs_within_tolerance,factor_association}` in `n4m/metrics.h` are implemented in `cpp/src/c_api/c_api_preflight.cpp`. They reuse the Methods PCA helper, the Savitzky–Golay engine and the PCG64 generator, seeded like `numpy.random.default_rng`. The JS/WASM binding wraps them in `bindings/js/src/preflightDiagnostics.ts`. NumPy/SciPy reference values are pinned in `cpp/tests/test_preflight.cpp`.

### Sources and provenance

https://doi.org/10.1021/ac60214a047; https://doi.org/10.1037/0033-2909.86.2.420; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

## Qualification

The primary reference uses NumPy / SciPy preflight kernels (composed stock primitives).
Archived SciPy and NumPy kernels. The additional Python SDK control compares PCA eigenvalues.

Identical replicates with distinct group means give pooled within-group SD zero and ICC one. This checks the repeatability component of the preflight protocol.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_identical_replicates_have_unit_icc`

## Catalog note

Caller-buffer dataset-qualification kernels for Preflight (ABI 2.18: PCA spectral moments, repeatability/ICC(1,1), finite summary, group-excluding nearest neighbors, local target contrast; ABI 2.19: Savitzky-Golay residual noise proxy, tolerance pairs, factor-target association with seeded permutation test; ABI 2.20: SNV with per-row rounding bounds, PCA with its absolute resolution bound and per-component unresolved flags). Native contract tests in cpp/tests/test_preflight.cpp; JS/WASM wrappers in bindings/js/src/preflightDiagnostics.ts.


_See also_: [methods index](index.md).