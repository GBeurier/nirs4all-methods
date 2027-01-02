# `split_spxy_fold` — Alternating maximin SPXY K-fold assignment

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_spxy_fold_*`

## Description

SPXY k-fold splitter over paired ``X`` and ``y`` matrices.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_splits` | `int` | `5` | Number of validation folds to construct. Minimum `2`. |
| `y_metric` | `enum` | `"euclidean"` | Select Euclidean or Hamming response distances. In Python use `x_only=True` to ignore y. An ambiguous `y_metric=None` or conflicting Hamming request fails. Values are `x_only`, `euclidean`, `hamming`. |
| `metric` | `enum` | `"euclidean"` | Choose Euclidean, Manhattan, cosine, correlation (one minus Pearson correlation), Chebyshev (largest absolute difference) or Mahalanobis. For Mahalanobis use Euclidean distance on PC scores divided by their sample standard deviations, as in [prospectr](https://rdrr.io/cran/prospectr/man/kenStone.html). For $n$ rows and $p$ columns, discard eigenvalues at or below machine precision times $\max(n,p)$ times the largest eigenvalue. This uses a pseudoinverse for singular data. With $n-1$ components, as when $p \ge n$, all rows are equally distant, so the method asks for a smaller `pca_components`. Correlation is refused on PC scores, where it would depend on their arbitrary signs. Values are `euclidean`, `manhattan`, `cosine`, `correlation`, `chebyshev`, `mahalanobis`. |
| `pca_components` | `double` | `0` | Zero uses all dimensions. A positive integer fixes the centered PCA dimension. A fraction strictly between zero and one keeps the shortest prefix reaching that share of total variance. Minimum `0`. |

## API and bindings

**C ABI:** [`n4m_model_selection_spxy_fold_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L96) · [`n4m_model_selection_spxy_fold_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L99) · [`n4m_model_selection_spxy_fold_n_splits`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L100) · [`n4m_model_selection_spxy_fold_split_fold`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L102). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SPXYFold(*, n_splits=5, y_metric='euclidean', metric='euclidean', pca_components=0, x_only=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10081).

```python
from n4m.roles import SPXYFold

folds = list(SPXYFold().split(X))
```

Use one sample per row.

**R (source-verified):** [`n4m_spxy_fold(n_splits = 5L, y_metric = "euclidean", metric = "euclidean", pca_components = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2209).

```r
library(n4m)
spec <- n4m_spxy_fold()
folds <- n4m_split(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('splitters.spxy_fold', X);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`SPXYFold.split(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10310).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.SPXYFold().split(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.spxy_fold";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

This is an internal K-fold extension of Galvão et al.'s SPXY criterion (2005), DOI 10.1016/j.talanta.2005.03.025 (https://doi.org/10.1016/j.talanta.2005.03.025); the alternating fold assignment itself is not defined by that paper.

### Mathematical principle

Build normalized X-plus-Y pairwise distances (or X alone). The engine seeds each fold with one of the `n_splits` samples having the largest mean distance, in increasing order of that mean distance, then cycles through folds. Hamming adds one to the normalized X distance when any Y coordinate differs. On each turn it assigns to that fold the remaining sample whose minimum distance to members already in that same fold is largest, up to `ceil(n/n_splits)`. Each requested fold returns that assignment as test and its complement as train.

### Appropriate uses

Deterministic folds intended to spread X/Y diversity across validation partitions.

### Limits and validation

The Python role accepts `x_only`, `euclidean` or `hamming` for `y_metric`. With `x_only` the folds take turns selecting by X distance alone. Kennard–Stone instead starts one training set with the farthest pair. Use response-based folds only within training data. Python roles accept `split(X, y, groups)`. Ignore groups. Joint metrics require y. Set x_only=True to ignore y. Use a single distance rule, since y_metric=None is ambiguous and a Hamming request conflicts with X alone.

### Implementation

Python role API `n4m.model_selection.splitters.SPXYFold`; binding class `SPXYFoldSplitter`; ABI 2 family `n4m_model_selection_spxy_fold_{create,n_splits,split_fold,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_spxy_fold_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/spxy_fold.h; https://doi.org/10.1016/j.talanta.2005.03.025

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)