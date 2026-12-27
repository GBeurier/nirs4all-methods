# `pp_resampler` — Wavelength-grid resampler

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_resampler_*`

## Description

Interpolate spectra from a fitted source wavelength grid to a target grid.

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
| `tgt_n` | `int` | `0` | Number of positions on the generated target grid. Minimum `0`. |
| `axis_unit` | `enum` (optional) | `"unspecified"` | Unit used to interpret wavelength coordinates and explicit grid settings. Values are `unspecified`, `nm`, `um`, `cm-1`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_resampler_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L13) · [`n4m_transform_resampler_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L21) · [`n4m_transform_resampler_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L22) · [`n4m_transform_resampler_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L25) · [`n4m_transform_resampler_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L27) · [`n4m_transform_resampler_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L29). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Resampler(*, target_wavelengths=(), method='linear', crop_min=0, crop_max=0, use_crop=False, fill_value=0, bounds_error=False, extrapolate=False, tgt_min=0, tgt_step=1, tgt_n=0, axis_unit=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6482).

```python
from n4m.roles import Resampler

model = Resampler()
model.fit(X_train, axis=axis)
transformed = model.transform(X_new)
```

Use one sample per row. List wavelengths in column order. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_resampler(target_wavelengths = c(), method = "linear", crop_min = 0.0, crop_max = 0.0, use_crop = FALSE, fill_value = 0.0, bounds_error = FALSE, extrapolate = FALSE, tgt_min = 0.0, tgt_step = 1.0, tgt_n = 0L, axis_unit = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1685).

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

**JavaScript / WASM (source-verified):** [`Resampler.fit(X_train, undefined, { axis })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7036).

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

No single canonical paper: the supported linear, nearest, and not-a-knot cubic interpolants follow SciPy interpolation semantics documented at https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html.

### Mathematical principle

Fit stores a strictly increasing or strictly decreasing source wavelength grid, optional crop indices, and target bracketing. Transform evaluates each row on configured target wavelengths by linear, nearest, or not-a-knot cubic interpolation, with explicit fill/extrapolation rules.

### Appropriate uses

Harmonizing spectra acquired on different physical wavelength grids before transfer or modeling.

### Limits and validation

Both grids must be ordered and represent the same physical coordinate. Extrapolation is poorly constrained; cubic interpolation can overshoot and resampling introduces correlated errors.

### Implementation

`n4m.transform.resampling.Resampler` wraps `n4m_transform_resampler_*`; cached brackets and all three interpolation paths are in `resampling/resampler.c`. External-reference parity (project 1.5.2, parity/spectral_conversions): scipy `interp1d` (linear, nearest) identical and `CubicSpline` (not-a-knot) within 3e-15 relative.

The ABI-2 implementation is the `n4m_transform_resampler_*` lifecycle in libn4m.

### Sources and provenance

https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/resampler.c

## Qualification

Primary reference: scipy.interpolate.interp1d 1.17.1.
Linear, nearest and not-a-knot cubic interpolation on explicit ascending physical axes. The bounds probes cover exact nearest ties and explicit fill.

[Package source or manual](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html)

Stock interp1d along channels. The related SDK operator is binding evidence.

Linear, nearest and cubic on irregular nm, µm and cm⁻¹ grids.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Nine of nine pass; linear and nearest exact. Cubic maximum absolute 4.44089e-16 and relative 5.65113e-15. Midpoint and explicit fill probes are exact.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_resampler`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)