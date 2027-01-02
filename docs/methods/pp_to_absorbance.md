# `pp_to_absorbance` — Reflectance/transmittance-to-absorbance conversion

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_to_absorbance_*`

## Description

Convert reflectance or transmittance to $A=-\log_{10}R$ with a floor at `epsilon` by default.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `is_percent` | `bool` | `false` | Divide the input by 100 before conversion. |
| `epsilon` | `double` | `1e-10` | Positive lower bound in fractional units. Zero selects the unfloored transform. Minimum `0.0`. |
| `clip_negative` | `bool` | `true` | False rejects nonpositive fractions and disables the floor. Above-unit fractions still produce negative absorbance. |

## API and bindings

**C ABI:** [`n4m_transform_to_absorbance_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L14) · [`n4m_transform_to_absorbance_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L17) · [`n4m_transform_to_absorbance_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/signal_conversion.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ToAbsorbance(*, is_percent=False, epsilon=1e-10, clip_negative=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7523).

```python
from n4m.roles import ToAbsorbance

model = ToAbsorbance()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_to_absorbance(is_percent = FALSE, epsilon = 1e-10, clip_negative = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1903).

```r
library(n4m)
spec <- n4m_to_absorbance()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.signal_conversion.to_absorbance');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`ToAbsorbance.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8157).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ToAbsorbance();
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
let id = "preprocessing.signal_conversion.to_absorbance";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen Flüssigkeiten*, Annalen der Physik 162(5), 78–88, https://doi.org/10.1002/andp.18521620505.

### Mathematical principle

Divide percentages by 100 first. For fractional reflectance or transmittance $R$, compute $A=-\log_{10}R$. With `clip_negative=True`, raise values below `epsilon` to that floor when it is positive. With `clip_negative=False`, apply no floor and reject zero or negative values.

### Appropriate uses

Converting reflectance or transmittance into a log scale closer to additive optical density before calibration.

### Limits and validation

The default floor hides nonpositive measurements. With clipping enabled and `epsilon=0`, zero gives positive infinity and negative inputs give NaN. Values above 1 yield negative absorbance.

### Implementation

The default lower bound of 1e-10 limits absorbance to 10. Set `clip_negative=False` to retain very small positive fractions.

### Sources and provenance

https://doi.org/10.1002/andp.18521620505; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/to_absorbance.c

## Qualification

Comparison with [chemotools.physics.IntensityConversion (transmittance to absorbance) 0.0.0+c7a53094c3](https://chemotools.org/methods/generated/chemotools.physics.IntensityConversion.html).

The comparison used positive fractional transmittance with an inactive floor or `epsilon=0`.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)