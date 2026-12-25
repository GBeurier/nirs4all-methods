# `pp_frac_to_pct` — Fraction-to-percent signal conversion

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_fraction_to_percent_*`

## Description

Convert fractional reflectance/transmittance to percent.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_fraction_to_percent_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L45) · [`n4m_transform_fraction_to_percent_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L47) · [`n4m_transform_fraction_to_percent_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L49). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FractionToPercent()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7056).

```python
from n4m.roles import FractionToPercent

model = FractionToPercent()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_fraction_to_percent()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1807).

```r
library(n4m)
spec <- n4m_fraction_to_percent()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.fraction_to_percent');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`FractionToPercent.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7685).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FractionToPercent();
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
let id = "preprocessing.signal_conversion.fraction_to_percent";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: percent is exactly the conventional unit conversion $x_{\%}=100x$.

### Mathematical principle

Every matrix element is multiplied by 100; no statistics are learned and spectral shape is unchanged.

### Appropriate uses

Converting fractional reflectance or transmittance to percent units for interfaces or models that explicitly require that scale.

### Limits and validation

This operation does not infer the signal type and will silently produce wrong units if the input is already a percent or absorbance value.

### Implementation

`n4m.transform.signal_conversion.FractionToPercent` uses `n4m_transform_fraction_to_percent_*`; the element-wise kernel is in `signal_conversion/fraction_to_percent.c`. External-reference parity (project 1.5.2, parity/spectral_conversions): astropy.units percent conversion, identical.

The ABI-2 implementation is the `n4m_transform_fraction_to_percent_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/fraction_to_percent.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)