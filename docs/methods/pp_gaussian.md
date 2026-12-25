# `pp_gaussian` — Gaussian smoothing and derivative filtering

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_gaussian_*`

## Description

SciPy-compatible 1-D Gaussian filter along the wavelength axis.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `sigma` | `double` | `1.0` | Gaussian standard deviation in channel units. Minimum `0.0`. |
| `order` | `int` | `0` | Gaussian derivative order, with zero returning smoothed intensity. Minimum `0`. |
| `mode` | `enum` | `"reflect"` | Extension convention for wavelengths outside the measured grid. Values are `reflect`, `constant`, `nearest`, `mirror`, `wrap`. |
| `cval` | `double` | `0.0` | Intensity assigned outside the grid when constant padding is selected. |
| `truncate` | `double` | `4.0` | Maximum Gaussian support expressed in standard deviations before rounding to channels. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_gaussian_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L158) · [`n4m_transform_gaussian_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L163) · [`n4m_transform_gaussian_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/smoothing.h#L164). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Gaussian(*, sigma=1, order=0, mode='reflect', cval=0, truncate=4)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7019).

```python
from n4m.roles import Gaussian

model = Gaussian()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_gaussian(sigma = 1.0, order = 0L, mode = "reflect", cval = 0.0, truncate = 4.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1825).

```r
library(n4m)
spec <- n4m_gaussian()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.smoothing.gaussian');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`Gaussian.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7724).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Gaussian();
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
let id = "preprocessing.smoothing.gaussian";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical spectroscopic paper: this is discrete Gaussian convolution. The public reference behaviour is SciPy `gaussian_filter1d`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html.

### Mathematical principle

A truncated discrete Gaussian of standard deviation `sigma` is convolved along each spectrum; positive `order` uses the corresponding derivative-of-Gaussian kernel. Boundary samples follow the selected extension mode and `cval`.

### Appropriate uses

Low-pass denoising, or smoothed derivative estimation, with a continuously tunable spectral scale.

### Limits and validation

Smoothing broadens narrow bands and derivative orders amplify noise. `sigma` is in channel units, so unequal wavelength grids require resampling; boundary mode affects edge bands.

### Implementation

`n4m.transform.smoothing.Gaussian` calls `n4m_transform_gaussian_*`; kernel generation and boundary handling are in `preprocessing/smoothing/gaussian.c`.

The ABI-2 implementation is the `n4m_transform_gaussian_*` lifecycle in libn4m.

### Sources and provenance

https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/smoothing/gaussian.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)