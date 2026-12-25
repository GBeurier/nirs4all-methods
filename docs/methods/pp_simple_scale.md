# `pp_simple_scale` — Column-wise min–max scaling to [0, 1]

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_simple_scale_*`

## Description

Column-wise scaling to ``[0, 1]`` over the training rows.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_simple_scale_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L28) · [`n4m_transform_simple_scale_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L30) · [`n4m_transform_simple_scale_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SimpleScale()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6581).

```python
from n4m.roles import SimpleScale

model = SimpleScale()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_simple_scale()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1711).

```r
library(n4m)
spec <- n4m_simple_scale()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scaling.simple_scale');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`SimpleScale.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7164).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SimpleScale();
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
let id = "preprocessing.scaling.simple_scale";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: this is the affine min–max transform $(x_j-\min x_j)/(\max x_j-\min x_j)$.

### Mathematical principle

For each column, the operation computes its minimum and maximum over the supplied rows and scales their differences from the minimum by the reciprocal range. Ranges below ten times binary64 machine epsilon use a unit denominator, as in scikit-learn 1.9.1 MinMaxScaler.

### Appropriate uses

Putting wavelength variables on a common bounded numeric scale before distance- or regularization-sensitive procedures.

### Limits and validation

Extrema are sensitive to outliers. The stateless C ABI recomputes them for every input and maps constant columns to zero. The generic estimator and the Python classes retain the calibration extrema. On a constant calibration column they subtract the calibration minimum from held-out values. Held-out values can fall outside [0, 1].

### Implementation

`n4m.transform.scaling.SimpleScale` uses `n4m_transform_simple_scale_*`; column extrema and affine scaling are in `preprocessing/scaling/simple_scale.c`.

The ABI-2 implementation is the `n4m_transform_simple_scale_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/simple_scale.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)