# `pp_normalize` — Column-wise normalization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_normalize_*`

## Description

Scale calibration columns to comparable lengths or map intensities to a declared range.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `feature_min` | `double` | `-1.0` | Lower endpoint. Must be less than `feature_max`. The pair `(-1, 1)` selects column L2 scaling. |
| `feature_max` | `double` | `1.0` | Upper endpoint. The pair `(-1, 1)` is reserved for column L2 scaling. |

## API and bindings

**C ABI:** [`n4m_transform_normalize_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L15) · [`n4m_transform_normalize_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L18) · [`n4m_transform_normalize_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Normalize(*, feature_min=-1, feature_max=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6708).

```python
from n4m.roles import Normalize

model = Normalize()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_normalize(feature_min = -1.0, feature_max = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1725).

```r
library(n4m)
spec <- n4m_normalize()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scaling.normalize');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`Normalize.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7252).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Normalize();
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
let id = "preprocessing.scaling.normalize";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: the default is column L2 normalization; a non-default feature range selects column-wise min–max scaling. The source defines this mode switch.

### Mathematical principle

With the default range `(-1, 1)`, every column is divided by $\sqrt{\sum_i X_{ij}^2}$. If either range endpoint is changed, each column is instead mapped affinely from its observed minimum and maximum to the requested interval.

### Appropriate uses

Equalizing feature magnitudes before algorithms sensitive to Euclidean scale, or mapping every wavelength to a prescribed numeric range.

### Limits and validation

The lower endpoint must be strictly below the upper one. The pair `(-1, 1)` selects column L2 scaling, so that exact output range is unavailable. Norms and ranges below ten times machine precision use a divisor of 1.

### Implementation

The fitted transformer uses the calibration norms or extrema for new rows. New values can fall outside the calibration range.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/normalize.c

## Qualification

Comparison with [sklearn.preprocessing.MinMaxScaler (fitted range) 1.9.1](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html).

Explicit non-default bounds selecting fitted range scaling, clip=False. Default (-1, 1) selects native fitted column L2.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)