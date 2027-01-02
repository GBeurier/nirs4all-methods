# `pp_direct_standardization` — Direct standardization (DS)

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_direct_standardization_*`

## Description

Transfer spectra between instruments by estimating a map from jointly measured calibration standards.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fit_intercept` | `bool` | `true` | Fit an additive shift between the paired source and target spectra. |
| `ridge` | `double` | `0.0` | Squared-coefficient penalty on slopes only. A fitted intercept is unpenalized. Minimum `0.0`. |

## API and bindings

**C ABI:** [`n4m_domain_adaptation_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L220) · [`n4m_domain_adaptation_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L222) · [`n4m_domain_adaptation_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L224) · [`n4m_domain_adaptation_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L230) · [`n4m_domain_adaptation_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L227). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DirectStandardization(*, fit_intercept=True, ridge=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7592).

```python
from n4m.roles import DirectStandardization

model = DirectStandardization()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_direct_standardization(fit_intercept = TRUE, ridge = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1919).

```r
library(n4m)
spec <- n4m_direct_standardization()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.transfer.direct_standardization');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`DirectStandardization.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8242).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.DirectStandardization();
let transformed;
try {
  model.fit(X_train, undefined, { XTarget: X_target });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.transfer.direct_standardization";
let inputs = FitInputs::new(x).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991), *Multivariate instrument standardization*, Analytical Chemistry 63(23), 2750–2756, https://doi.org/10.1021/ac00023a016.

### Mathematical principle

Fit one linear map from paired source spectra to target spectra of the same shape. A positive ridge penalty shrinks the slopes and leaves the fitted intercept free.

### Appropriate uses

Transferring a calibration between instruments or measurement conditions when representative paired standards are available.

### Limits and validation

The map can overfit when channels outnumber standards. Check it on independent pairs before extrapolating.

### Implementation

With an intercept, centre both matrices on the paired standards and restore the target mean after prediction. Without an intercept, use the uncentred matrices. A zero or numerically unresolved penalty gives the minimum-norm least-squares fit.

### Sources and provenance

https://doi.org/10.1021/ac00023a016;https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Comparison with [specProc::ds + predict 0.9.0](https://cran.r-project.org/web/packages/specProc/refman/specProc.html).

Matched paired standards, fit_intercept=True, ridge=0; use all singular values above specProc's relative tolerance 1e-8.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)