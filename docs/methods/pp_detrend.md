# `pp_detrend` — Polynomial spectral detrending

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_detrend_*`

## Description

Remove broad trends that can obscure narrower absorption features.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `polyorder` | `int` | `1` | Trend degree. The default is linear. Barnes et al. (1989) used degree 2. Minimum `0`. |
| `bp` | `int_array` | `[]` | Interior zero-based breakpoints in strictly increasing order. Fit a separate polynomial on each interval. |

## API and bindings

**C ABI:** [`n4m_transform_detrend_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L14) · [`n4m_transform_detrend_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L16) · [`n4m_transform_detrend_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L17). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Detrend(*, polyorder=1, bp=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6018).

```python
from n4m.roles import Detrend

model = Detrend()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_detrend(polyorder = 1L, bp = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1589).

```r
library(n4m)
spec <- n4m_detrend()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.detrend');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`Detrend.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6480).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Detrend();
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
let id = "preprocessing.baselines.detrend";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Barnes, Dhanoa & Lister (1989), *Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra*, Applied Spectroscopy 43(5), 772–777, https://doi.org/10.1366/0003702894202201.

### Mathematical principle

Map equally spaced channel positions to $[-1,1]$ in each interval. Fit a polynomial by least squares and subtract it. Degree zero removes the mean. Degree one removes the offset and slope.

### Appropriate uses

Removing smooth per-spectrum baseline drift before calibration, often after or alongside scatter normalization.

### Limits and validation

A high polynomial degree can remove broad chemical bands or oscillate near edges; channel positions are treated as equally spaced unless the data were resampled.

### Implementation

The default degree is 1, as in SciPy 1.17.1. Set `polyorder=2` for the quadratic trend described by Barnes et al. (1989).

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/detrend.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)