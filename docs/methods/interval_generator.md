# `interval_generator` — Fixed and overlapping interval expansion

_Group_: **Signal transforms** · _C ABI_: `n4m_feature_selection_interval_generator_*`

## Description

Generate fixed or overlapping wavelength intervals.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `interval_size` | `int` | `32` | Width in channels of each window before truncation at the end of the axis. Minimum `1`. |
| `step` | `int` | `0` | Stride between consecutive fixed windows. Zero uses `interval_size`. Minimum `0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_interval_generator_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L42) · [`n4m_feature_selection_interval_generator_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L44) · [`n4m_feature_selection_interval_generator_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L46) · [`n4m_feature_selection_interval_generator_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L53) · [`n4m_feature_selection_interval_generator_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L51) · [`n4m_feature_selection_interval_generator_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L48) · [`n4m_feature_selection_interval_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L90). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IntervalGenerator(*, interval_size=32, step=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8029).

```python
from n4m.roles import IntervalGenerator

model = IntervalGenerator()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_interval(interval_size = 32L, step = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1969).

```r
library(n4m)
spec <- n4m_interval()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.interval');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`IntervalGenerator.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8685).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IntervalGenerator();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "selection.interval";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: this is a deterministic interval-construction and column-copy operation; `interval_fit` is its normative definition.

### Mathematical principle

Fit creates half-open bands of width `interval_size` starting every `step` columns (`step=interval_size` by default), truncating the last band at the feature count. Transform concatenates every band, so overlapping columns are deliberately repeated.

### Appropriate uses

Building interval blocks for downstream interval selection or block-wise models, with optional overlap.

### Limits and validation

It does not score or select intervals. Overlap increases output dimension and repeats features, while position indices assume an already aligned common wavelength grid.

### Implementation

`n4m.feature_selection.interval.IntervalGenerator` and `interval_generator` use `n4m_feature_selection_interval_generator_*`; construction/copying are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_feature_selection_interval_generator_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp#L1225-L1303

## Qualification

The primary reference uses numpy.concatenate (ordered interval slices) (composed stock primitives).

Width 3 and step 2 preserve repeated columns, and the final two-column interval is retained.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_overlapped_intervals_truncate_the_tail`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)