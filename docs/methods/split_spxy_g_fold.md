# `split_spxy_g_fold` — Group-preserving SPXY K-fold assignment

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_spxy_g_fold_*`

## Description

Group-aware SPXY k-fold splitter.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_splits` | `int` | `5` | Number of validation folds to construct. Minimum `2`. |
| `y_metric` | `enum` | `"euclidean"` | Select Euclidean or Hamming response distances. In Python use `x_only=True` to ignore y. An ambiguous `y_metric=None` or conflicting Hamming request fails. Values are `x_only`, `euclidean`, `hamming`. |
| `aggregation` | `enum` | `"mean"` | Coordinatewise mean or median for the group representatives used to compute distances. Values are `mean`, `median`. |
| `metric` | `enum` | `"euclidean"` | Choose Euclidean, Manhattan, cosine, correlation (one minus Pearson correlation), Chebyshev (largest absolute difference) or Mahalanobis. For Mahalanobis use Euclidean distance on PC scores divided by their sample standard deviations, as in [prospectr](https://rdrr.io/cran/prospectr/man/kenStone.html). For $n$ rows and $p$ columns, discard eigenvalues at or below machine precision times $\max(n,p)$ times the largest eigenvalue. This uses a pseudoinverse for singular data. With $n-1$ components, as when $p \ge n$, all rows are equally distant, so the method asks for a smaller `pca_components`. Correlation is refused on PC scores, where it would depend on their arbitrary signs. Values are `euclidean`, `manhattan`, `cosine`, `correlation`, `chebyshev`, `mahalanobis`. |
| `pca_components` | `double` | `0` | Zero uses all dimensions. A positive integer fixes the centered PCA dimension. A fraction strictly between zero and one keeps the shortest prefix reaching that share of total variance. Minimum `0`. |
| `test_size` | `double` | `0.0` | A positive fraction requests one holdout of that fraction of groups rounded up. Zero generates all folds. Minimum `0`. |

## API and bindings

**C ABI:** [`n4m_model_selection_spxy_g_fold_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L109) · [`n4m_model_selection_spxy_g_fold_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L113) · [`n4m_model_selection_spxy_g_fold_n_splits`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L114) · [`n4m_model_selection_spxy_g_fold_split_fold`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L116). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SPXYGroupFold(*, n_splits=5, y_metric='euclidean', aggregation='mean', metric='euclidean', pca_components=0, test_size=0, x_only=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10125).

```python
from n4m.roles import SPXYGroupFold

folds = list(SPXYGroupFold().split(X, groups=groups))
```

Use one sample per row. The default five folds need at least five groups. Give each row an integer group code.

**R (source-verified):** [`n4m_spxy_g_fold(n_splits = 5L, y_metric = "euclidean", aggregation = "mean", metric = "euclidean", pca_components = 0.0, test_size = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2215).

```r
library(n4m)
spec <- n4m_spxy_g_fold()
folds <- n4m_split(spec, X, groups = groups)
```

Use one row per sample and one column per feature. Give a group ID for each row. The default five folds need at least five groups.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('groups', groups);
result = n4m.procedure('splitters.spxy_g_fold', X, struct(), [], [], aux);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature. Give a group ID for each row. The default five folds need at least five groups.

**JavaScript / WASM (source-verified):** [`SPXYGroupFold.split(X, groups)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10347).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.SPXYGroupFold().split(X, groups);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The default five folds need at least five groups. Give each row an integer group code.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.spxy_g_fold";
let inputs = FitInputs::new(x).groups(&groups);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer group code per row.

## Explanations

### Bibliographic source

This is an internal grouped extension of SPXY (Galvão et al., 2005, DOI 10.1016/j.talanta.2005.03.025, https://doi.org/10.1016/j.talanta.2005.03.025); no canonical paper defines its representative aggregation.

### Mathematical principle

Aggregate every integer-labeled group in order of first appearance, columnwise by mean or median in X and Y. Run the same alternating per-fold maximin SPXY assignment on group representatives, then expand each group assignment back to all member rows.

### Appropriate uses

Preventing replicates, batches, subjects, or lots from crossing train/test folds while spreading representatives.

### Limits and validation

The Python role accepts `x_only`, `euclidean` or `hamming` for `y_metric`. Group representatives can hide variation within groups. Fold sizes may differ. Python roles accept `split(X, y, groups)`. Groups remain required. Joint metrics require y. Use x_only=True to ignore y. A null metric or a conflicting Hamming request fails.

### Implementation

Python role API `n4m.model_selection.splitters.SPXYGroupFold`; binding class `SPXYGroupFoldSplitter`; ABI 2 family `n4m_model_selection_spxy_g_fold_{create,n_splits,split_fold,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_spxy_g_fold_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/spxy_g_fold.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py; https://doi.org/10.1016/j.talanta.2005.03.025

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)