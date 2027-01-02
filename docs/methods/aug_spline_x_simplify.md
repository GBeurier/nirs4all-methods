# `aug_spline_x_simplify` — Cubic-spline reconstruction from sparse x controls

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_x_simplification_*`

## Description

Test the effect of simplifying wavelength coordinates before reconstructing spectral intensities.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `spline_points` | `int` | `-1` | Automatic sampling uses $\lfloor p/4\rfloor$ points for $p$ channels, with a minimum of four in uniform mode. Uniform positions are truncated to integer indices. |
| `uniform` | `bool` | `false` | Keep evenly spaced control points rather than drawing their locations. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_spline_x_simplification_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L63) · [`n4m_augmentation_spline_x_simplification_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L58) · [`n4m_augmentation_spline_x_simplification_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L66). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SplineXSimplification(*, spline_points=-1, uniform=False, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2547).

```python
from n4m.roles import SplineXSimplification

X_aug = SplineXSimplification().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spline_x_simplification(spline_points = -1L, uniform = FALSE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L935).

```r
library(n4m)
spec <- n4m_spline_x_simplification()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.splines.spline_x_simplification', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`SplineXSimplification.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2659).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.SplineXSimplification().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.splines.spline_x_simplification";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper defines this augmentation heuristic. It uses a classical interpolating B-spline but the choice of controls is implementation-specific.

### Mathematical principle

Keep uniformly spaced channel indices or sample indices without replacement using PCG64. In nonuniform mode, insert the first and last indices, then sort and deduplicate, so the number of controls can differ from `spline_points`. Fit an interpolating not-a-knot cubic B-spline and evaluate it at all original channels. With fewer than four controls or a failed spline fit, return the original spectrum.

Build the spline from retained pairs $(j,x_j)$ of channel index and intensity. Evaluate it at the full set of channel positions after simplifying the coordinate controls.

### Appropriate uses

Test the effect of simplifying wavelength coordinates before reconstructing spectral intensities.

### Limits and validation

Testing robustness to reduced effective spectral resolution and sparse sampling.

Fine features between controls are irrecoverable and cubic interpolation may overshoot. Uniform mode retains repeated indices.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/splines/spline_x_simplification.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_simplify_common.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)