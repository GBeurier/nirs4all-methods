# `pp_localized_msc` — Localized moving-window multiplicative scatter correction

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_localized_msc_*`

## Description

Make scatter correction adapt to local wavelength-dependent baseline and gain variation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_size` | `int` | `32` | The interior window has `2 * (window_size // 2) + 1` channels. The default 32 gives 33. At the ends the window is shortened. Minimum `1`. |
| `reference` | `double_array` | `[]` | Spectrum against which the local additive and multiplicative scatter are estimated. |
| `eps` | `double` | `1e-12` | Relative threshold for flat windows and weak correlation. Minimum `0.0`. |
| `slope_guard` | `enum` | `"eps_floor"` | Use relative thresholds with `eps_floor`. With `none`, use the reciprocal slope directly and replace a nonfinite reciprocal by zero. Values are `eps_floor`, `none`. |
| `preset` | `enum` | `"none"` | `preset="psnv"` sets `slope_guard=none` (PSNV toolbox `pmsc.m`, revision fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc). Values are `none`, `psnv`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `psnv` | psnv toolbox pmsc.m (Octave) | `slope_guard=none` | — |

## API and bindings

**C ABI:** [`n4m_transform_localized_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L304) · [`n4m_transform_localized_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L307) · [`n4m_transform_localized_msc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L309) · [`n4m_transform_localized_msc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L314) · [`n4m_transform_localized_msc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L311). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LocalizedMSC(*, window_size=32, reference=(), eps=1e-12, slope_guard='eps_floor', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6954).

```python
from n4m.roles import LocalizedMSC

model = LocalizedMSC()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_localized_msc(window_size = 32L, reference = c(), eps = 1e-12, slope_guard = "eps_floor", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1799).

```r
library(n4m)
spec <- n4m_localized_msc()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.localized_msc');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`LocalizedMSC.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7576).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.LocalizedMSC();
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
let id = "preprocessing.scatter.localized_msc";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single paper canonically defines this implementation. It is a moving-window extension of Geladi, MacDougall & Martens (1985), https://doi.org/10.1366/0003702854248656.

### Mathematical principle

At each wavelength, a local window is regressed on the corresponding reference window to obtain an intercept and slope; the center value is corrected by those local coefficients. The fitted reference is either supplied or learned from the training mean.

### Appropriate uses

Correcting scatter whose offset or gain changes gradually across the wavelength axis.

### Limits and validation

The default returns the reference mean in a window if either spectrum is flat or the absolute correlation is at most `eps`. A window counts as flat when its centred Euclidean norm is at most `eps` times its uncentred norm. Small windows can distort broad bands.

### Implementation

The `psnv` preset uses the reciprocal slope without the relative checks. An infinite or undefined reciprocal gives the local reference mean.

### Sources and provenance

https://doi.org/10.1366/0003702854248656; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Comparison with [PSNV pmsc fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/Matlab/pmsc.m).

The comparison used `preset="psnv"` and `window_size=5` with a supplied reference.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)