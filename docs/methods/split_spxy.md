# `split_spxy` — SPXY joint X–Y maximin split

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_spxy_*`

## Description

SPXY (Sample set Partitioning based on X and Y) train/test split.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `test_size` | `double` | `0.25` | Fraction of observations assigned to the held-out partition. Minimum `0.0`. Maximum `1.0`. |
| `metric` | `enum` | `"euclidean"` | Choose Euclidean, Manhattan, cosine, correlation (one minus Pearson correlation), Chebyshev (largest absolute difference) or Mahalanobis. For Mahalanobis use Euclidean distance on PC scores divided by their sample standard deviations, as in [prospectr](https://rdrr.io/cran/prospectr/man/kenStone.html). For $n$ rows and $p$ columns, discard eigenvalues at or below machine precision times $\max(n,p)$ times the largest eigenvalue. This uses a pseudoinverse for singular data. With $n-1$ components, as when $p \ge n$, all rows are equally distant, so the method asks for a smaller `pca_components`. Correlation is refused on PC scores, where it would depend on their arbitrary signs. Values are `euclidean`, `manhattan`, `cosine`, `correlation`, `chebyshev`, `mahalanobis`. |
| `pca_components` | `double` | `0` | Zero uses all dimensions. A positive integer fixes the centered PCA dimension. A fraction strictly between zero and one keeps the shortest prefix reaching that share of total variance. Minimum `0`. |

## API and bindings

**C ABI:** [`n4m_model_selection_spxy_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L86) · [`n4m_model_selection_spxy_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L88) · [`n4m_model_selection_spxy_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L89). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SPXY(*, test_size=0.25, metric='euclidean', pca_components=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10049).

```python
from n4m.roles import SPXY

folds = list(SPXY().split(X, y))
```

Use one sample per row. Put the corresponding measured responses in y.

**R (source-verified):** [`n4m_spxy(test_size = 0.25, metric = "euclidean", pca_components = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2203).

```r
library(n4m)
spec <- n4m_spxy()
folds <- n4m_split(spec, X, y = y)
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('splitters.spxy', X, struct(), [], y);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SPXY.split(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10278).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.SPXY().split(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.spxy";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

Galvão et al. (2005), *A method for calibration and validation subset partitioning*, Talanta 67, 736–740, DOI 10.1016/j.talanta.2005.03.025 (https://doi.org/10.1016/j.talanta.2005.03.025).

### Mathematical principle

Compute pairwise distances in X using `metric` (Euclidean by default) after any requested PCA. Use Euclidean distances in Y. Divide each distance matrix by its own positive maximum and add the results. A constant response contributes zero. Start with the farthest pair and repeatedly add the row farthest from its nearest selected neighbour.

### Appropriate uses

Calibration/validation partitioning that covers both spectra and reference-value space.

### Limits and validation

The split uses all responses, so reserve a separate blind test set. `n4m.roles.SPXY` accepts a vector or a matrix. For one response, `n4m.model_selection.splitters.SPXY` requires shape `(n_samples, 1)`. Python roles accept `split(X, y, groups)`. Ignore groups. A response vector or matrix aligned with X is required.

### Implementation

Python role API `n4m.model_selection.splitters.SPXY`; binding class `SPXYSplitter`; ABI 2 family `n4m_model_selection_spxy_{create,split,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_spxy_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/spxy.h; https://doi.org/10.1016/j.talanta.2005.03.025

## Qualification

Primary reference: IOS spxy.m 65736004cf246d384de4fa52bf6e128c800f5c85.
At least three calibration rows, positive maxima in the X and Y distance matrices, and unique farthest-pair and maximin choices.

[Package source or manual](https://github.com/zmzhang/IOS/blob/65736004cf246d384de4fa52bf6e128c800f5c85/spxy.m)

Pinned IOS source under stock GNU Octave 10.3.0. Pass Ncal=n−ceil(n×test_size). Convert returned indices from one- to zero-based.

Three Gaussian matrix shapes (40 × 8, 20 × 20, 9 × 60), two response columns and two holdout fractions.
Ordered training and test indices.

Elementwise atol 1e-12 + rtol 1e-10. Six of six exact.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_spxy`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)