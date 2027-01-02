# `aug_spline_x_perturb` — Spline-based x-axis perturbation

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_x_perturbations_*`

## Description

Simulate small, smoothly linked deviations in the placement of wavelength channels.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `spline_degree` | `int` | `3` | Spline degree from one to five. Cubic interpolation is the default. Minimum `1`. Maximum `5`. |
| `perturbation_density` | `double` | `0.05` | Relative number of anchors used for wavelength perturbation. Minimum `0.0`. |
| `perturbation_range_min` | `double` | `-0.1` | Minimum displacement of a wavelength anchor. |
| `perturbation_range_max` | `double` | `0.1` | Maximum displacement of a wavelength anchor. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_spline_x_perturbations_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L33) · [`n4m_augmentation_spline_x_perturbations_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L26) · [`n4m_augmentation_spline_x_perturbations_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L36). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SplineXPerturbations(*, spline_degree=3, perturbation_density=0.05, perturbation_range_min=-0.1, perturbation_range_max=0.1, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2519).

```python
from n4m.roles import SplineXPerturbations

X_aug = SplineXPerturbations().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spline_x_perturbations(spline_degree = 3L, perturbation_density = 0.05, perturbation_range_min = -0.1, perturbation_range_max = 0.1, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L929).

```r
library(n4m)
spec <- n4m_spline_x_perturbations()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.splines.spline_x_perturbations', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`SplineXPerturbations.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2627).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.SplineXPerturbations().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.splines.spline_x_perturbations";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper defines this random perturbation of spline knots.

### Mathematical principle

Interpolate a wavelength perturbation field and evaluate the spectral spline using that field.

Fit an interpolating B-spline of degree $k$ to each row. Set the number of equally spaced perturbation anchors to $\max[2,\operatorname{round}((p+k+1)d)]$, where d is `perturbation_density`; draw an offset at each anchor from `perturbation_range_min` to `perturbation_range_max`, linearly interpolate those offsets onto the spline knot vector, perturb the knots, and evaluate the altered spline on the original channel grid.

### Appropriate uses

Simulate small, smoothly linked deviations in the placement of wavelength channels.

### Limits and validation

Robustness to sparse wavelength-registration errors with smooth interpolation between points.

Degrees 1 through 5 are available. Rows shorter than degree plus one are copied unchanged. Perturbed knots can become poorly ordered at excessive ranges; cubic evaluation can overshoot, and channel coordinates rather than physical wavelengths drive this API.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/splines/spline_x_perturbations.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_x_perturbations.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)