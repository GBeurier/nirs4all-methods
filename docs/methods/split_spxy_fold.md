# `split_spxy_fold` — Alternating maximin SPXY K-fold assignment

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_spxy_fold_*`

## Description

SPXY k-fold splitter over paired ``X`` and ``y`` matrices.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_splits` | `int` | `5` | Number of validation folds to construct. Minimum `2`. |
| `y_metric` | `enum` | `"euclidean"` | Determines whether response distances contribute to fold construction and how they are measured. Values are `x_only`, `euclidean`, `hamming`. |
| `metric` | `enum` | `"euclidean"` | Use Euclidean distance, absolute differences summed over predictors or one minus cosine similarity. Values are `euclidean`, `manhattan`, `cosine`. |
| `pca_components` | `int` | `0` | Project the split design onto this many centered principal components before computing distances. Zero keeps all original columns. Minimum `0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_model_selection_spxy_fold_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L96) · [`n4m_model_selection_spxy_fold_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L99) · [`n4m_model_selection_spxy_fold_n_splits`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L100) · [`n4m_model_selection_spxy_fold_split_fold`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L102). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SPXYFold(*, n_splits=5, y_metric='euclidean', metric='euclidean', pca_components=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9302).

```python
from n4m.roles import SPXYFold

folds = list(SPXYFold().split(X, y))
```

Use one sample per row. Put the corresponding measured responses in y.

**R (source-verified):** [`n4m_spxy_fold(n_splits = 5L, y_metric = "euclidean", metric = "euclidean", pca_components = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2169).

```r
library(n4m)
spec <- n4m_spxy_fold()
folds <- n4m_split(spec, X, y = y)
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('splitters.spxy_fold', X, struct(), [], y);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SPXYFold.split(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10077).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.SPXYFold().split(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.spxy_fold";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

This is an internal K-fold extension of Galvão et al.'s SPXY criterion (2005), DOI 10.1016/j.talanta.2005.03.025 (https://doi.org/10.1016/j.talanta.2005.03.025); the alternating fold assignment itself is not defined by that paper.

### Mathematical principle

Build normalized X-plus-Y pairwise distances (or X alone). The engine seeds each fold with one of the `n_splits` samples having the largest mean distance, in ascending order within that set, then cycles through folds. Hamming adds one to the normalized X distance when any Y coordinate differs. On each turn it assigns to that fold the remaining sample whose minimum distance to members already in that same fold is largest, up to `ceil(n/n_splits)`. Each requested fold returns that assignment as test and its complement as train.

### Appropriate uses

Deterministic folds intended to spread X/Y diversity across validation partitions.

### Limits and validation

The public string aliases `y_metric='euclidean'` and `'mahalanobis'` both map to the same Euclidean-Y code; the latter name does not invoke a Mahalanobis kernel. `x_only` is pure Kennard–Stone. Using y in fold design is supervised resampling and must remain inside the training data.

### Implementation

Python role API `n4m.model_selection.splitters.SPXYFold`; binding class `SPXYFoldSplitter`; ABI 2 family `n4m_model_selection_spxy_fold_{create,n_splits,split_fold,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_spxy_fold_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/splitters.py#L146; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/spxy_fold.h; https://doi.org/10.1016/j.talanta.2005.03.025

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)