# `pp_pct_to_frac` — Percent-to-fraction signal conversion

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_percent_to_fraction_*`

## Description

Convert percent reflectance/transmittance to fraction.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_percent_to_fraction_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L35) · [`n4m_transform_percent_to_fraction_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L37) · [`n4m_transform_percent_to_fraction_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L39). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PercentToFraction()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7117).

```python
from n4m.roles import PercentToFraction

model = PercentToFraction()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_percent_to_fraction()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1833).

```r
library(n4m)
spec <- n4m_percent_to_fraction()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.percent_to_fraction');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`PercentToFraction.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7781).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PercentToFraction();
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
let id = "preprocessing.signal_conversion.percent_to_fraction";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: this is exactly the unit conversion $x=x_{\%}/100$.

### Mathematical principle

Every element is divided by 100 without estimating statistics or changing spectral shape.

### Appropriate uses

Converting percent reflectance or transmittance to the fractional scale required by absorbance and Kubelka–Munk transforms.

### Limits and validation

The operator does not detect current units; applying it to fractional or absorbance data silently creates an invalid scale.

### Implementation

`n4m.transform.signal_conversion.PercentToFraction` calls `n4m_transform_percent_to_fraction_*`; the kernel is `signal_conversion/percent_to_fraction.c`. External-reference parity (project 1.5.2, parity/spectral_conversions): astropy.units percent conversion within 2e-16 relative.

The ABI-2 implementation is the `n4m_transform_percent_to_fraction_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/percent_to_fraction.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)