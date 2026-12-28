# `filter_correlation` — Absolute Pearson-correlation feature filter

_Group_: **Signal transforms** · _C ABI_: `n4m_feature_selection_correlation_*`

## Description

Model-agnostic feature filter by absolute correlation to ``y``.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `threshold` | `double` | `0.0` | Strict cutoff on absolute correlation when no top count is requested. |
| `top_k` | `int` | `-1` | Retain this many wavelengths with the largest absolute correlations, taking precedence over the threshold. Minimum `-1`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_correlation_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L26) · [`n4m_feature_selection_correlation_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L28) · [`n4m_feature_selection_correlation_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L30) · [`n4m_feature_selection_correlation_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L38) · [`n4m_feature_selection_correlation_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L36) · [`n4m_feature_selection_correlation_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L33). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CorrelationFilter(*, threshold=0, top_k=-1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3600).

```python
from n4m.roles import CorrelationFilter

model = CorrelationFilter()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_correlation(threshold = 0.0, top_k = -1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1161).

```r
library(n4m)
spec <- n4m_correlation()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'filters.correlation');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`CorrelationFilter.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3845).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CorrelationFilter();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "filters.correlation";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

There is no single canonical feature-selection paper for this use of Pearson correlation. The absolute-score threshold and top-k policy are implementation-specific.

### Mathematical principle

For each channel, compute the centered Pearson coefficient $r_j=\sum_i(x_{ij}-\bar x_j)(y_i-\bar y)/[\sqrt{\sum_i(x_{ij}-\bar x_j)^2}\sqrt{\sum_i(y_i-\bar y)^2}]$ and score it by $|r_j|$. Zero-denominator features score zero. Retain scores strictly above `threshold` or the `top_k` largest.

### Appropriate uses

Fast supervised screening of wavelengths with a strong marginal linear relation to one target.

### Limits and validation

It is univariate, linear, and ignores redundancy between selected wavelengths. Absolute value removes sign information; constant y makes every score zero; using it before cross-validation would leak targets.

### Implementation

Python role API `n4m.feature_selection.filter.CorrelationFilter`; ABI 2 family `n4m_feature_selection_correlation_{create,fit,transform,output_cols,destroy}`.

The ABI-2 implementation is the `n4m_feature_selection_correlation_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp#L1138


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)