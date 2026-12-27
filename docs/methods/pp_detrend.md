# `pp_detrend` — Polynomial spectral detrending

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_detrend_*`

## Description

Polynomial baseline subtraction.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `polyorder` | `int` | `1` | Highest degree of the polynomial used to describe the spectral background. Minimum `0`. |
| `bp` | `int_array` | `[]` | Interior zero-based breakpoints in strictly increasing order. Fit a separate polynomial on each interval. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_detrend_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L14) · [`n4m_transform_detrend_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L16) · [`n4m_transform_detrend_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L17). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Detrend(*, polyorder=1, bp=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5833).

```python
from n4m.roles import Detrend

model = Detrend()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_detrend(polyorder = 1L, bp = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1553).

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

**JavaScript / WASM (source-verified):** [`Detrend.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6305).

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

For each row, least squares fits a polynomial of degree `polyorder` against the channel position (0, 1, …, n−1) by Householder QR on the descending-power Vandermonde matrix and subtracts the fitted curve. Degree zero removes the row mean, degree one removes offset and slope, and higher degrees remove progressively curved backgrounds.

### Appropriate uses

Removing smooth per-spectrum baseline drift before calibration, often after or alongside scatter normalization.

### Limits and validation

A high polynomial degree can remove broad chemical bands or oscillate near edges; channel positions are treated as equally spaced unless the data were resampled.

### Implementation

`n4m.transform.baseline.Detrend` uses `n4m_transform_detrend_*`; the row-wise least-squares fit is implemented in `preprocessing/baselines/detrend.c`. Primary reference: `scipy.signal.detrend` (established package). Secondary reference: Python `pybaselines.Baseline.poly` (pybaselines 1.2.1, D. Erb, established package, `poly_order = polyorder`), `equivalent`: max abs difference 1.2e-14 (worst budget ratio 0.001, atol 1e-12 + rtol 1e-10) for polynomial orders 0 to 3 on the three campaign scenarios. Parity test: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.

The ABI-2 implementation is the `n4m_transform_detrend_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/detrend.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)