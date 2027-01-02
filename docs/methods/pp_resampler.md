# `pp_resampler` — Wavelength-grid resampler

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_resampler_*`

## Description

Put spectra acquired on different wavelength grids onto a common target grid.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `target_wavelengths` | `double_array` | `[]` | Explicit output grid. Leave empty to generate a grid from the settings or retain the implicit target grid. |
| `method` | `enum` | `"linear"` | Linear (equivalent to slinear), nearest, cubic, quadratic or zero-order hold with the left sample at each interval. Values are `linear`, `nearest`, `cubic`, `quadratic`, `zero`. |
| `crop_min` | `double` | `0.0` | Lower coordinate bound used when cropping is enabled. |
| `crop_max` | `double` | `0.0` | Upper coordinate bound used when cropping is enabled. |
| `use_crop` | `bool` | `false` | Restrict the source wavelength range used by the interpolator. |
| `fill_value` | `double` | `0.0` | Value assigned outside the available wavelength range when neither extrapolating nor rejecting. |
| `bounds_error` | `bool` | `false` | Reject a target outside the source range, taking precedence over the extrapolation switch. |
| `extrapolate` | `bool` | `false` | Continue the interpolation rule outside the available wavelength range. |
| `tgt_min` | `double` | `0.0` | First wavelength of the generated target grid. |
| `tgt_step` | `double` | `1.0` | Wavelength spacing of the generated target grid. |
| `tgt_n` | `int` | `0` | Number of generated positions. Set the origin and step in the same units as the source axis. Minimum `0`. |
| `axis_unit` | `enum` (optional) | `"unspecified"` | Unit used to interpret wavelength coordinates and explicit grid settings. Values are `unspecified`, `nm`, `um`, `cm-1`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_transform_resampler_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L13) · [`n4m_transform_resampler_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L21) · [`n4m_transform_resampler_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L22) · [`n4m_transform_resampler_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L25) · [`n4m_transform_resampler_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L27) · [`n4m_transform_resampler_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L29). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Resampler(*, target_wavelengths=(), method='linear', crop_min=0, crop_max=0, use_crop=False, fill_value=0, bounds_error=False, extrapolate=False, tgt_min=0, tgt_step=1, tgt_n=0, axis_unit=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6667).

```python
from n4m.roles import Resampler

model = Resampler()
model.fit(X_train, axis=axis)
transformed = model.transform(X_new)
```

Use one sample per row. List wavelengths in column order. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_resampler(target_wavelengths = c(), method = "linear", crop_min = 0.0, crop_max = 0.0, use_crop = FALSE, fill_value = 0.0, bounds_error = FALSE, extrapolate = FALSE, tgt_min = 0.0, tgt_step = 1.0, tgt_n = 0L, axis_unit = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1721).

```r
library(n4m)
spec <- n4m_resampler(target_wavelengths = new_wavelengths)
fit <- n4m_estimator_fit(spec, X_train, axis = wavelengths)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm. Choose new wavelengths inside the measured range.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.resampling.resampler');
step.params = struct('target_wavelengths', new_wavelengths);
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('axis', wavelengths));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply increasing wavelengths in nm. Choose new wavelengths inside the measured range.

**JavaScript / WASM (source-verified):** [`Resampler.fit(X_train, undefined, { axis })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7211).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Resampler();
let transformed;
try {
  model.fit(X_train, undefined, { axis });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.resampling.resampler";
let inputs = FitInputs::new(x).axis(&wavelengths);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

For the interpolation rules see [SciPy 1.17.1 interp1d](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html).

### Mathematical principle

Interpolate each spectrum on the target grid using linear, nearest, zero-order, quadratic or cubic interpolation. Supply target positions or generate them from `tgt_min`, `tgt_step` and `tgt_n`. With no target grid, keep the available source positions.

### Appropriate uses

Harmonizing spectra acquired on different physical wavelength grids before transfer or modeling.

### Limits and validation

Outside the source range the default silently writes zero. This is a fill value, not a measurement. Keep the target inside the available range, choose a fill value or set `bounds_error=True`. Specifying only `tgt_n` creates positions 0, 1, 2, … and can give an entire row of zeros on a wavelength axis.

### Implementation

The source axis must be strictly increasing or decreasing. Quadratic interpolation needs at least three source positions after cropping. Cubic interpolation needs at least four.

### Sources and provenance

https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/resampler.c

## Qualification

Comparison with [scipy.interpolate.interp1d 1.17.1](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html).

The comparison covered linear, nearest and cubic interpolation on increasing axes, including nearest-neighbour ties and explicit fill values.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)