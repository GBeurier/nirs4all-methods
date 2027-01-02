# `pp_slope_bias` — Slope-and-bias prediction correction

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_slope_bias_*`

## Description

Align the predictions of transferred calibrations with paired reference measurements.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI:** [`n4m_domain_adaptation_slope_bias_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L267) · [`n4m_domain_adaptation_slope_bias_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L269) · [`n4m_domain_adaptation_slope_bias_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L270) · [`n4m_domain_adaptation_slope_bias_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L276) · [`n4m_domain_adaptation_slope_bias_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L273). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SlopeBiasCorrection()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7667).

```python
from n4m.roles import SlopeBiasCorrection

predictions = old_model_predictions.reshape(-1, 1)
model = SlopeBiasCorrection()
model.fit(predictions, y_train)
transformed = model.transform(new_predictions)
```

Use one sample per row. Use one column per model in predictions and new_predictions. Put the corresponding measured responses in y_train.

**R (source-verified):** [`n4m_slope_bias()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1937).

```r
library(n4m)
X_train <- as.matrix(training_predictions)
X_new <- as.matrix(new_predictions)
spec <- n4m_slope_bias()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use one column per model. Match each row of training_predictions to its measured value in y_train.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
X_train = training_predictions;
X_new = new_predictions;
step = struct('method_id', 'preprocessing.transfer.slope_bias');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use one column per model. Match each row of training_predictions to its measured value in y_train.

**JavaScript / WASM (source-verified):** [`SlopeBiasCorrection.fit(predictions, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8328).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SlopeBiasCorrection();
let transformed;
try {
  model.fit(predictions, y_train);
  transformed = model.transform(new_predictions);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Use one column per model in predictions and new_predictions. Put the corresponding measured responses in y_train.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.transfer.slope_bias";
let inputs = FitInputs::new(predictions).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, new_predictions)?;
```

Represent matrices with n4m::MatrixRef. Use one column per model in predictions and new_predictions. y holds the corresponding measured responses.

## Explanations

### Bibliographic source

No single canonical paper defines this two-parameter post-calibration operation. It is ordinary least-squares bias/slope correction, with source code as the exact specification.

### Mathematical principle

Supply paired predictions and a single measured response. Fit a separate least-squares line to each prediction column against the same response. Apply each line to the corresponding column of new predictions.

### Appropriate uses

Correcting a stable linear bias and gain error after moving a calibration between instruments or populations.

### Limits and validation

A constant source prediction makes the slope unidentified. The correction cannot fix nonlinear, heteroscedastic, or wavelength-specific transfer errors and needs paired target values.

### Implementation

Each prediction column must vary. A constant column leaves its slope undefined and the fit fails.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Comparison with [specProc::slope_bias + predict 0.9.0](https://cran.r-project.org/web/packages/specProc/refman/specProc.html).

Single nonconstant source prediction and paired response, with slope and bias enabled.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)