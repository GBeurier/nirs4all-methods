# `split_split_splitter` — Sequential data-twinning split

_Group_: **Splitters** · _C ABI_: `n4m_model_selection_data_twinning_*`

## Description

Despite its name, `SPlitSplitter` performs data twinning, a different algorithm from the SPlit support-point method of Joseph and Vakayil.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `test_size` | `double` | `0.25` | Fraction of observations assigned to the held-out partition. Minimum `0.0`. Maximum `1.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_model_selection_data_twinning_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L172) · [`n4m_model_selection_data_twinning_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L174) · [`n4m_model_selection_data_twinning_split`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L175). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SPlitSplitter(*, test_size=0.25, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10030).

```python
from n4m.roles import SPlitSplitter

folds = list(SPlitSplitter().split(X))
```

Use one sample per row.

**R (source-verified):** [`n4m_split_splitter(test_size = 0.25, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2197).

```r
library(n4m)
spec <- n4m_split_splitter()
folds <- n4m_split(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('splitters.split_splitter', X);
folds = result.folds;  % Add 1 to train and test indices before indexing X.
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`SPlitSplitter.split(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10249).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const folds = new n4m.SPlitSplitter().split(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "splitters.split_splitter";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let folds = result.folds()?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Vakayil, A. & Joseph, V. R. (2022). *Data Twinning*. Statistical Analysis and Data Mining 15(5), 598–610. https://doi.org/10.1002/sam.11574. The external reference is [R twinning::twin](https://cran.r-project.org/web/packages/twinning/refman/twinning.html) with the same starting row. The earlier support-points split was published separately as [SPlit](https://doi.org/10.1080/00401706.2021.1921037).

### Mathematical principle

Drop constant columns and standardise the rest using population standard deviations (divisor n). Set the test count to `ceil(test_size * n)` and choose a seeded start. Repeatedly take the nearest active samples to the current point, place the closest representative in the smaller twin (test), deactivate that neighborhood, and choose the next current point from the remaining set near the farthest deactivated member. Training is the ascending complement.

### Appropriate uses

Producing model-independent train/test twins intended to have similar multivariate distributions.

### Limits and validation

The Python names are `SPlitSplitter` and `DataTwinning`. The test twin needs at least two rows and at most `ceil(n / 2)`. The grouping schedule follows R twinning at compatible sizes and balances group sizes for other valid test counts. In Python, `split(X, y, groups)` ignores `y` and `groups`, as in scikit-learn.

### Implementation

Python role API `n4m.model_selection.splitters.DataTwinning`; binding class `SPlitSplitter`; ABI 2 family `n4m_model_selection_data_twinning_{create,split,destroy}`.

The ABI-2 implementation is the `n4m_model_selection_data_twinning_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/split_splitter.h; https://doi.org/10.1080/00401706.2021.1921037

## Qualification

Primary reference: twinning::twin 1.1.
At least one varying column and no ambiguous distance ties, with test count ceil(n/r) for the corresponding integer r.

- Secondary: twinning::twin (integer ratio control) 1.1 (`known-divergence`). When no integer inverse ratio yields the requested holdout count, the archive control records the stock call at the chosen integer ratio and the native call at its original fraction.

atol 1e-12 + rtol 1e-10 elementwise; row indices compare exactly.
`benchmarks/cross_binding/tests/test_stochastic_splitter_references.py:test_r_twinning_draws`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)