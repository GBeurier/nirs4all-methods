# `pca` — n4m.metrics.preflight.pca

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.pca` · _Catalog id_: `diagnostics.preflight_pca`

## API surface

**C ABI (ABI 2):** [`n4m_preflight_pca_compute_resolved`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L23). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PreflightPCA(*, n_components=2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3304).

```python
from n4m.roles import PreflightPCA

result = PreflightPCA().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_preflight_pca(n_components = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1091).

```r
library(n4m)
spec <- n4m_preflight_pca()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.preflight_pca', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`PreflightPCA.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3504).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PreflightPCA().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.preflight_pca";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let scores = result.double_matrix("scores")?;
let loadings = result.double_matrix("loadings")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of leading spectral directions requested. Minimum `1`. |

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

The primary reference uses sklearn.decomposition.PCA (composed stock primitives).
First two eigenvalues.

## Catalog note

Generic procedure for n4m_preflight_pca_compute_resolved. Loadings are feature by component.


_See also_: [methods index](index.md).