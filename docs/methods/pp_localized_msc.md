# `pp_localized_msc` — Localized moving-window multiplicative scatter correction

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_localized_msc_*`

## Description

Feature-wise MSC using a moving local wavelength window.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_size` | `int` | `32` | Sets the radius of the moving regression to the integer half-width. The two endpoints and the centre are included when available. Minimum `1`. |
| `reference` | `double_array` | `[]` | Spectrum against which the local additive and multiplicative scatter are estimated. |
| `eps` | `double` | `1e-12` | Small positive floor guarding correction in near-degenerate spectra or windows. Minimum `0.0`. |
| `slope_guard` | `enum` | `"eps_floor"` | The default `eps_floor` uses `eps` to guard the slope computation. With `none`, PSNV's `pmsc.m` uses the exact inverse slope and maps a non-finite inverse slope to the local reference mean. Values are `eps_floor`, `none`. |
| `preset` | `enum` | `"none"` | `preset="psnv"` sets `slope_guard=none` (PSNV toolbox `pmsc.m`, revision fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc). Values are `none`, `psnv`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `psnv` | psnv toolbox pmsc.m (Octave) | `slope_guard=none` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_localized_msc_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L304) · [`n4m_transform_localized_msc_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L307) · [`n4m_transform_localized_msc_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L309) · [`n4m_transform_localized_msc_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L314) · [`n4m_transform_localized_msc_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L311). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LocalizedMSC(*, window_size=32, reference=(), eps=1e-12, slope_guard='eps_floor', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6727).

```python
from n4m.roles import LocalizedMSC

model = LocalizedMSC()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_localized_msc(window_size = 32L, reference = c(), eps = 1e-12, slope_guard = "eps_floor", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1753).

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

**JavaScript / WASM (source-verified):** [`LocalizedMSC.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7365).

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

Local regressions become unstable in flat windows or with small windows; `eps` only guards degeneracy. Moving coefficients can distort broad bands and require a stable reference.

### Implementation

`n4m.transform.scatter.LocalizedMSC` wraps `n4m_transform_localized_msc_*`; the local regressions are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_localized_msc_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702854248656; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: PSNV pmsc fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc.
Centered overlapping windows truncated at the edges, with a supplied frozen calibration reference.

[Package source or manual](https://github.com/dalcannon/PSNV-project/blob/fdb0a0847f46b8e02da1f629a661fdcf73cb2fdc/Matlab/pmsc.m)

Use preset=psnv and window_size=5. 3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.3376e-12 and relative 5.53063e-12.

Three campaign spectral widths, including uneven segments for the nonoverlapping operations.
All transformed held-out channels, including edge windows.

3/3 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.3376e-12 and relative 5.53063e-12.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)