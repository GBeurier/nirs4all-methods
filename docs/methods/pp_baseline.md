# `pp_baseline` — Training-set column mean centering

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_baseline_center_*`

## Description

Column-mean baseline centering.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_baseline_center_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L83) · [`n4m_transform_baseline_center_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L84) · [`n4m_transform_baseline_center_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L85) · [`n4m_transform_baseline_center_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L91) · [`n4m_transform_baseline_center_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L95) · [`n4m_transform_baseline_center_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L87). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BaselineCenter()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6507).

```python
from n4m.roles import BaselineCenter

model = BaselineCenter()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_baseline()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1681).

```r
library(n4m)
spec <- n4m_baseline()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scaling.baseline');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`BaselineCenter.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7033).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BaselineCenter();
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
let id = "preprocessing.scaling.baseline";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical paper: this is the standard centering operation used by PCA, PLS, and linear models. The implementation source is the normative definition.

### Mathematical principle

Fit stores $\mu_j=n^{-1}\sum_i X_{ij}$ for every wavelength; transform returns $X_{ij}-\mu_j$ and inverse transform adds the same training mean. It is feature centering across samples, not row-wise spectral baseline subtraction.

### Appropriate uses

Preparing calibration matrices for covariance-based models and reproducing the training coordinate system on validation or prediction data.

### Limits and validation

It only removes a constant offset per feature and is stateful: fitting before a data split leaks validation information. It does not correct per-spectrum drift.

### Implementation

`n4m.transform.scaling.BaselineCenter` uses `n4m_transform_baseline_center_*`; `scaling/baseline.c` stores and reuses the training column means.

The ABI-2 implementation is the `n4m_transform_baseline_center_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/baseline.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)