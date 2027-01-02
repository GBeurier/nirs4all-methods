# `aug_spline_curve_simplify` — Curve-control cubic-spline simplification

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_curve_simplification_*`

## Description

Test how a calibration responds when spectra are reconstructed from fewer spline control points.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `spline_points` | `int` | `-1` | Automatic sampling uses $\lfloor p/4\rfloor$ points for $p$ channels, with a minimum of four in uniform mode. Uniform positions are truncated to integer indices. |
| `uniform` | `bool` | `false` | Keep evenly spaced control points rather than drawing their locations. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_spline_curve_simplification_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L78) · [`n4m_augmentation_spline_curve_simplification_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L73) · [`n4m_augmentation_spline_curve_simplification_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SplineCurveSimplification(*, spline_points=-1, uniform=False, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2472).

```python
from n4m.roles import SplineCurveSimplification

X_aug = SplineCurveSimplification().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spline_curve_simplification(spline_points = -1L, uniform = FALSE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L927).

```r
library(n4m)
spec <- n4m_spline_curve_simplification()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.splines.spline_curve_simplification', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`SplineCurveSimplification.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2566).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.SplineCurveSimplification().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.splines.spline_curve_simplification";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper defines this particular choice of cubic spline controls.

### Mathematical principle

Choose equally spaced positions or sample channels without replacement and add both endpoints. Remove duplicate indices. If fewer than four distinct controls remain or interpolation fails, return the original spectrum.

From $p$ original channels, keep the requested number of control abscissae and intensities. Interpolate through those pairs with a not-a-knot cubic, then evaluate the interpolant at all $p$ positions to reconstruct the row.

### Appropriate uses

Test how a calibration responds when spectra are reconstructed from fewer spline control points.

### Limits and validation

The distinction from x simplification is only the uniform-index deduplication rule. It is not a geometry-aware arc-length simplifier despite the name.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/splines/spline_curve_simplification.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_curve_simplification.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)