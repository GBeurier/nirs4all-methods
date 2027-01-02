# `split_binned_strat_group_kfold` — Binned, group-preserving round-robin folds

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_binned_strat_group_kfold_*`

## Description

Stratified group k-fold splitter after binning continuous ``y``.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_splits` | `int` | `5` | Number of validation folds to construct. Minimum `2`. |
| `n_bins` | `int` | `5` | Number of target value intervals considered when balancing the split. Minimum `2`. |
| `strategy` | `enum` | `"uniform"` | Uniform widths, quantiles or Lloyd clustering from uniform midpoints. Kmeans rejects empty clusters and splits at adjacent centre midpoints. Values are `uniform`, `quantile`, `kmeans`. |
| `shuffle` | `bool` | `true` | Randomize assignment order within concentration bins before allocating groups. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_model_selection_binned_strat_group_kfold_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L146) · [`n4m_model_selection_binned_strat_group_kfold_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L150) · [`n4m_model_selection_binned_strat_group_kfold_n_splits`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L152) · [`n4m_model_selection_binned_strat_group_kfold_split_fold`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L154). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BinnedStratifiedGroupKFold(*, n_splits=5, n_bins=5, strategy='uniform', shuffle=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10053).

```python
from n4m.roles import BinnedStratifiedGroupKFold

folds = list(BinnedStratifiedGroupKFold().split(X, y, groups=groups))
```

Use one sample per row. The default five folds need at least five groups. Put the corresponding measured responses in y. Give each row an integer group code.

**R (source-verified):** [`n4m_binned_strat_group_kfold(n_splits = 5L, n_bins = 5L, strategy = "uniform", shuffle = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2205).

```r
library(n4m)
spec <- n4m_binned_strat_group_kfold()
folds <- n4m_split(spec, X, y = y, groups = groups)
```

Use one row per sample and one column per feature. Match the response to the sample rows. Give a group ID for each row. The default five folds need at least five groups.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('splitters.binned_strat_group_kfold', X, struct(), [], y, aux);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature. Match the response to the sample rows. Give a group ID for each row. The default five folds need at least five groups.

**JavaScript / WASM (source-verified):** [`BinnedStratifiedGroupKFold.split(X, y, groups)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10258).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.BinnedStratifiedGroupKFold().split(X, y, groups);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The default five folds need at least five groups. Put the corresponding measured responses in y. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.binned_strat_group_kfold";
let inputs = FitInputs::new(x).y(y).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Use one integer group code per row.

## Explanations

### Bibliographic source

No canonical paper defines this simplified grouped heuristic. It is inspired by binned stratification and `StratifiedGroupKFold`, but the native source explicitly documents a different assignment algorithm.

### Mathematical principle

Bin continuous y by equal widths, stable ranks or one-dimensional k-means. Label each group using the bin of its first encountered sample; within each bin, optionally PCG64-shuffle groups. Traverse the bins in order and assign groups round-robin to `n_splits`, carrying the fold offset across bins. Expand group fold labels to samples, preserving group integrity.

### Appropriate uses

Approximate target stratification when all rows from a group must stay in one fold.

### Limits and validation

The first observed response in each group determines its bin. If responses differ within a group, reordering rows can change the folds. Large groups can unbalance fold sizes. The Python role accepts a one-dimensional response. Use a single response per row. Python roles accept `split(X, y, groups)`. Supply one response and a group per row. Aggregation requires an unambiguous response.

### Implementation

Python role API `n4m.model_selection.splitters.BinnedStratifiedGroupKFold`; binding class `BinnedStratifiedGroupKFoldSplitter`; ABI 2 family `n4m_model_selection_binned_strat_group_kfold_{create,n_splits,split_fold,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_binned_strat_group_kfold_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/binned_strat_group_kfold.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)