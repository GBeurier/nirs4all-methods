# `recursive_pls` — Recursive (moving-window) PLS

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`

## Description

Adapt a PLS calibration over time using a fixed window of recent labelled samples.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `window_size` | `int` (required) | `—` | Number of most recent labelled rows retained in the hard-window refit. Minimum `2`. |
| `scale_x` | `bool` | `true` | Divide each centered predictor by its calibration sample standard deviation. |
| `scale_y` | `bool` | `true` | Divide each centered response by its calibration sample standard deviation. |

## Explanations

### Bibliographic source

Helland, K., Berntsen, H. E., Borgen, O. S. & Martens, H. (1992). *Recursive algorithm for partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 14(1--3), 129--137. DOI [10.1016/0169-7439(92)80098-O](https://doi.org/10.1016/0169-7439(92)80098-O).

### Mathematical principle

The estimator fits SIMPLS once on the last `window_size` training rows. It applies the same model to each new row. The component count must be smaller than the window.

For a window of width $w$ ending at observation $t$, the calibration set is the rows $\max(1,t-w+1),\ldots,t$ in acquisition order.

### Appropriate uses

Adapt a PLS calibration over time using a fixed window of recent labelled samples.

For process monitoring with periodically acquired reference measurements, a shorter window adapts more quickly and a longer window gives more stable estimates. Validate in time order.

### Limits and validation

The final window recovers a known affine calibration independently of the dropped prefix.

### Implementation

The C procedure `n4m_estimators_recursive_pls_run` refits on the preceding window before each prediction in a labelled sequence.

To check the estimator, fit a single SIMPLS model on the final window with the same centring and scaling.

### Sources and provenance

Current implementation: [cpp/src/core/recursive_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/recursive_pls.cpp).


### API and bindings

**C ABI:** [`n4m_estimators_recursive_pls_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L51). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RecursivePLS(*, n_components=2, window_size=None, scale_x=True, scale_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5565).

```python
from n4m.roles import RecursivePLS

model = RecursivePLS(window_size=20)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_recursive(n_components = 2L, window_size = NULL, scale_x = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1491).

```r
library(n4m)
spec <- n4m_recursive(window_size = 20)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.recursive');
step.params = struct('window_size', 20);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`RecursivePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5976).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RecursivePLS({ window_size: 20 });
let predictions, transformed;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "models.specialized.recursive";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("window_size", 20)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)