# `pp_msc` — Multiplicative scatter correction (MSC)

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_msc_*`

## Description

Correct each spectrum for additive baseline and multiplicative scatter relative to a reference.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI:** [`n4m_transform_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L90) · [`n4m_transform_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L91) · [`n4m_transform_msc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L92) · [`n4m_transform_msc_get_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L109) · [`n4m_transform_msc_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L97) · [`n4m_transform_msc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L101) · [`n4m_transform_msc_reference_size`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L107) · [`n4m_transform_msc_set_reference`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L111) · [`n4m_transform_msc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L94). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MSC()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7240).

```python
from n4m.roles import MSC

model = MSC()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_msc()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1845).

```r
library(n4m)
spec <- n4m_msc()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.msc');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`MSC.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7806).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.MSC();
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
let id = "preprocessing.scatter.msc";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Geladi, MacDougall & Martens (1985), *Linearization and Scatter-Correction for Near-Infrared Reflectance Spectra of Meat*, Applied Spectroscopy 39(3), 491–500, https://doi.org/10.1366/0003702854248656.

### Mathematical principle

Fit stores the training mean reference $r$. Each row is fit as $x_i=a_i+b_i r+e_i$ by ordinary least squares and corrected to $(x_i-a_i)/b_i$, removing row-wise additive and multiplicative scatter.

### Appropriate uses

Diffuse-reflectance calibration where particle size or path length mainly changes offset and scale.

### Limits and validation

A flat or poorly resolved training reference, a constant spectrum or a numerically zero slope prevents correction. Fit the reference inside each training fold. Scatter correction can remove chemical variation correlated with the reference.

### Implementation

Large offsets reduce precision. In a recorded comparison with a +500 offset and reference standard deviation 0.19, deviations from a QR fit were about 6e-8 for prospectr 0.2.8 and 8e-11 for Methods.

### Sources and provenance

https://doi.org/10.1366/0003702854248656; https://CRAN.R-project.org/package=prospectr; https://CRAN.R-project.org/package=pls; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/msc.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)