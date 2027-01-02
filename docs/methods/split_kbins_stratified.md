# `split_kbins_stratified` — Continuous-target binned stratified split

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_kbins_stratified_*`

## Description

Stratified split using K equal-width or quantile bins of ``y``.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `test_size` | `double` | `0.25` | Fraction of observations assigned to the held-out partition. Minimum `0.0`. Maximum `1.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `n_bins` | `int` | `5` | Number of target value intervals considered when balancing the split. Minimum `2`. |
| `strategy` | `enum` | `"uniform"` | Uniform widths, quantiles or Lloyd clustering from uniform midpoints. Kmeans rejects empty clusters and splits at adjacent centre midpoints. Values are `uniform`, `quantile`, `kmeans`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_model_selection_kbins_stratified_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L134) · [`n4m_model_selection_kbins_stratified_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L138) · [`n4m_model_selection_kbins_stratified_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L139). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`KBinsStratified(*, test_size=0.25, seed=None, n_bins=5, strategy='uniform')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10091).

```python
from n4m.roles import KBinsStratified

folds = list(KBinsStratified().split(X, y))
```

Use one sample per row. Use enough samples in each response bin to form both subsets. Put the corresponding measured responses in y.

**R (source-verified):** [`n4m_kbins_stratified(test_size = 0.25, seed = NULL, n_bins = 5L, strategy = "uniform")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2211).

```r
library(n4m)
spec <- n4m_kbins_stratified()
folds <- n4m_split(spec, X, y = y)
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('splitters.kbins_stratified', X, struct(), [], y);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`KBinsStratified.split(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10292).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.KBinsStratified().split(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Use enough samples in each response bin to form both subsets. Put the corresponding measured responses in y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.kbins_stratified";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

No single paper defines this composition of discretization and stratified shuffle split.

### Mathematical principle

Discretize y into `n_bins` using equal widths, quantiles or one-dimensional k-means. Allocate class-wise train/test counts with sklearn's approximate-mode rule, shuffle members and final outputs with legacy MT19937 seeded by `seed`, and choose $n_{test}=\lceil n\,test\_size\rceil$.

### Appropriate uses

Preserving an approximate continuous-target distribution in one random train/test split.

### Limits and validation

A single extreme response can leave just one row in an occupied uniform bin. Each occupied bin needs at least two rows. Try `strategy="quantile"` or fewer bins. The Python role accepts a one-dimensional response. Use a single response per row. Python roles accept `split(X, y, groups)`. Ignore groups. Supply a single response per row to avoid an ambiguous binning target.

### Implementation

Python role API `n4m.model_selection.splitters.KBinsStratified`; binding class `KBinsStratifiedSplitter`; ABI 2 family `n4m_model_selection_kbins_stratified_{create,split,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_kbins_stratified_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/kbins_stratified.h; https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedShuffleSplit.html

## Qualification

The primary reference uses sklearn KBinsDiscretizer and StratifiedShuffleSplit (composed stock primitives).

Two balanced occupied strata, exact half holdout, both binning strategies.
Disjoint exhaustive train and test splits with two rows from each stratum in both subsets.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_s20b_analytic_witnesses.py:test_kbins_allocates_each_of_two_balanced_strata`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)