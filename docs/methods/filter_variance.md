# `filter_variance` — Population-variance feature filter

_Group_: **Signal transforms** · _C ABI_: `n4m_feature_selection_variance_*`

## Description

Model-agnostic feature filter by variance.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `threshold` | `double` | `0.0` | Strict population-variance cutoff in squared measurement units. |
| `top_k` | `int` | `-1` | Keep the largest variances. Set to -1 to use the threshold instead. Minimum `-1`. |

## API and bindings

**C ABI:** [`n4m_feature_selection_variance_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L12) · [`n4m_feature_selection_variance_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L14) · [`n4m_feature_selection_variance_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L15) · [`n4m_feature_selection_variance_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L22) · [`n4m_feature_selection_variance_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L20) · [`n4m_feature_selection_variance_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L17). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`VarianceFilter(*, threshold=0, top_k=-1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3851).

```python
from n4m.roles import VarianceFilter

model = VarianceFilter()
model.fit(X_train)
selected = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_variance(threshold = 0.0, top_k = -1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1215).

```r
library(n4m)
spec <- n4m_variance()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'filters.variance');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`VarianceFilter.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4065).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.VarianceFilter();
let selected;
try {
  model.fit(X_train);
  selected = model.transform(X_new);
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
let id = "filters.variance";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Variance thresholding is a basic descriptive-statistics filter with no single canonical method paper. The shipped scoring and tie behavior are defined by the ABI implementation.

### Mathematical principle

At fit time, score channel $j$ by the population variance $v_j=n^{-1}\sum_i(X_{ij}-\bar X_j)^2$. With no `top_k`, retain channels satisfying $v_j>\text{threshold}$ (strict inequality). With `top_k`, retain the k largest scores; stable ascending ranking makes original channel order the tie-break before the retained indices are emitted.

### Appropriate uses

Removing constant or nearly constant wavelengths before modeling.

### Limits and validation

Variance depends on units and preprocessing and says nothing about association with y. The selector does not expose a Boolean support mask through the Python API, only transformed columns.

### Implementation

Python role API `n4m.feature_selection.filter.VarianceFilter`; ABI 2 family `n4m_feature_selection_variance_{create,fit,transform,output_cols,destroy}`.

The ABI-2 implementation is the `n4m_feature_selection_variance_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)