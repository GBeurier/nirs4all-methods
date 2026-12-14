# `pca` — n4m.metrics.preflight.pca

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.pca` · _Catalog id_: `diagnostics.preflight_pca`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_pca_compute_resolved`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L23). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):** `from n4m.metrics.preflight import pca`

**Signature:** [`pca(x: ArrayLike, n_components: int)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/preflight.py#L110)

**R (source-verified):** [`preflight_pca(x, components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/preflight.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`preflight_pca(x, components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/preflight_pca.m).

The source signature has additional required inputs, so no example call is fabricated.

### Parameters

| Name | Type | Default |
|---|---|---|
| `x` | `ArrayLike` | `required` |
| `n_components` | `int` | `required` |

## Explanations

### Bibliographic source

Pearson (1901), On Lines and Planes of Closest Fit to Systems of Points in Space. https://doi.org/10.1080/14786440109462720.

### Mathematical principle

Diagonalize the covariance of the centered spectra and retain the leading scores and loadings. Report full spectral moments alongside the selected axes. For centered spectra $X$, the eigenvalues of $X^T X/(n-1)$ give sample variances. Their sum and sum of squares include the omitted directions.

### Appropriate uses

Inspect rank and cumulative spectral variance on calibration spectra before choosing a dimension.

### Limits and validation

Nearly tied eigenvalues make individual axes unstable. Inspect the retained subspace and resolution flags before interpreting loadings.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Estimate the dominant directions of variation and identify components that cannot be resolved reliably.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

No published implementation verified. The independent Preflight profile in bindings/python/tests/test_catalog_preflight_references.py checks the full Resolved spectral PCA output by composition.

## Catalog note

Generic procedure for n4m_preflight_pca_compute_resolved. Loadings are feature by component.


_See also_: [methods index](index.md).