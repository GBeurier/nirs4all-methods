# `pp_savgol` — Savitzky–Golay smoothing and differentiation

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_savitzky_golay_*`

## Description

scipy.signal.savgol_filter parity.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `window_length` | `int` | `5` | Number of channels in each local polynomial fit. Minimum `1`. |
| `polyorder` | `int` | `2` | Degree of the polynomial fitted within each moving window. Minimum `0`. |
| `deriv` | `int` | `0` | Derivative order of the fitted polynomial, with zero returning the smoothed intensity. Minimum `0`. |
| `delta` | `double` | `1.0` | Spacing between adjacent spectral channels in axis units. |
| `mode` | `enum` | `"mirror"` | Boundary extension or edge-fit convention for incomplete windows. Values are `mirror`, `constant`, `nearest`, `wrap`, `interp`. |
| `cval` | `double` | `0.0` | Intensity substituted outside the spectrum in constant-padding mode. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_savitzky_golay_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L76) · [`n4m_transform_savitzky_golay_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L83) · [`n4m_transform_savitzky_golay_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L84). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SavitzkyGolay(*, window_length=5, polyorder=2, deriv=0, delta=1, mode='mirror', cval=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6099).

```python
from n4m.roles import SavitzkyGolay

model = SavitzkyGolay()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_savitzky_golay(window_length = 5L, polyorder = 2L, deriv = 0L, delta = 1.0, mode = "mirror", cval = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1603).

```r
library(n4m)
spec <- n4m_savitzky_golay()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.derivatives.savitzky_golay');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`SavitzkyGolay.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6616).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SavitzkyGolay();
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
let id = "preprocessing.derivatives.savitzky_golay";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Savitzky & Golay (1964), *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*, Analytical Chemistry 36, 1627–1639, https://doi.org/10.1021/ac60214a047.

### Mathematical principle

In every positive odd or even window, a polynomial of degree `polyorder` is fit by least squares. Coefficients use the center `(window_length - 1) / 2`, which is half-integer for even windows. All modes use SciPy's convolution alignment with integer offset `window_length // 2`. The `interp` mode fills the first and last `window_length // 2` outputs by polynomial edge fits; derivatives are scaled by `delta`.

### Appropriate uses

Denoising while preserving polynomial peak shape, or estimating smoothed first and second derivatives.

### Limits and validation

Require `window_length >= 1`, `0 <= polyorder < window_length`, and `deriv >= 0`. Spacing must be nonzero for `deriv > 0`; `delta=0` is accepted when `deriv=0` because smoothing does not use spacing. Nonempty signals require at least `window_length` columns in every mode. A flat spectrum comes back exactly, with derivatives of 0. Derivatives amplify noise, large windows merge narrow bands, and edge modes produce different boundary values. Prefer an odd window: with an even one, as in SciPy, each value away from the edges is read half a band further on (0.5 too high on a slope of 1 per band).

### Implementation

`n4m.transform.smoothing.SavitzkyGolay` wraps `n4m_transform_savitzky_golay_*`; coefficient generation and modes are in `preprocessing/derivatives/savitzky_golay.c`.

The ABI-2 implementation is the `n4m_transform_savitzky_golay_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1021/ac60214a047; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/savitzky_golay.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)