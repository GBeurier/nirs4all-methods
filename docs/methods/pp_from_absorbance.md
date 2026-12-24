# `pp_from_absorbance` — Absorbance-to-reflectance/transmittance conversion

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_from_absorbance_*`

## Description

R = 10**(-A), optionally returned as percent.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `is_percent` | `bool` | `false` | Interpret the supplied or returned reflectance according to the percentage convention for this conversion. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_from_absorbance_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L25) · [`n4m_transform_from_absorbance_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L27) · [`n4m_transform_from_absorbance_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L29). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FromAbsorbance(*, is_percent=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6852).

```python
from n4m.roles import FromAbsorbance

model = FromAbsorbance()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_from_absorbance(is_percent = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1783).

```r
library(n4m)
spec <- n4m_from_absorbance()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.from_absorbance');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`FromAbsorbance.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7498).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FromAbsorbance();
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
let id = "preprocessing.signal_conversion.from_absorbance";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen Flüssigkeiten*, Annalen der Physik 162, 78–88, https://doi.org/10.1002/andp.18521620505.

### Mathematical principle

The inverse base-10 absorbance relation is applied element-wise: $R=10^{-A}$ (or $T=10^{-A}$). With `is_percent`, the result is additionally multiplied by 100.

### Appropriate uses

Returning log-transformed spectra to fractional or percent reflectance/transmittance units.

### Limits and validation

The formula cannot distinguish reflectance from transmittance and assumes base-10 absorbance. Large negative or positive values can overflow or underflow.

### Implementation

`n4m.transform.signal_conversion.FromAbsorbance` wraps `n4m_transform_from_absorbance_*`; the power transform is in `signal_conversion/from_absorbance.c`. External-reference parity (project 1.5.2, parity/spectral_conversions): photobiology `A2T` within 2e-15 relative.

The ABI-2 implementation is the `n4m_transform_from_absorbance_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1002/andp.18521620505; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/from_absorbance.c

## Qualification

Primary reference: chemotools.physics.IntensityConversion (absorbance to transmittance) 0.0.0+c7a53094c3.
Fractional transmittance. Finite absorbance and fractional output.

[Package source or manual](https://chemotools.org/methods/generated/chemotools.physics.IntensityConversion.html)

Direct fit_transform with the documented input_unit and output_unit.

- Secondary: Octave power 10.3.0 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: base::^ 4.3.3 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: numpy power 2.4.6 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

Three seeded 5 × 8 arrays per direction.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Three of three pass in this direction; maximum absolute 1.11023e-16 and relative 4.28483e-16.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_absorbance`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)