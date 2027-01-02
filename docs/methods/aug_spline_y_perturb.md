# `aug_spline_y_perturb` — Smooth additive spline perturbation

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_y_perturbations_*`

## Description

Add smooth baseline changes that remain correlated across nearby wavelengths.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `spline_points` | `int` | `-1` | Requested number of spline controls, with a minimum of four. The automatic count is $\max(4,\lfloor p/2\rfloor)$ for $p$ channels. |
| `perturbation_intensity` | `double` | `0.005` | Scale of the additive spline perturbation relative to the data maximum. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_spline_y_perturbations_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L48) · [`n4m_augmentation_spline_y_perturbations_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L43) · [`n4m_augmentation_spline_y_perturbations_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L51). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SplineYPerturbations(*, spline_points=-1, perturbation_intensity=0.005, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2569).

```python
from n4m.roles import SplineYPerturbations

X_aug = SplineYPerturbations().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spline_y_perturbations(spline_points = -1L, perturbation_intensity = 0.005, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L941).

```r
library(n4m)
spec <- n4m_spline_y_perturbations()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.splines.spline_y_perturbations', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`SplineYPerturbations.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2689).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.SplineYPerturbations().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.splines.spline_y_perturbations";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No publication canonically defines this control-point noise augmenter. Its random-control construction is specified by the native source.

### Mathematical principle

Construct a smooth additive perturbation from sampled spline controls.

Let $v=|\max(X)|$ times `perturbation_intensity` and draw one batch-shared baseline from $U(-v,v)$. For every row, draw y offsets at `spline_points` controls (automatic count $\max(4,\lfloor p/2\rfloor)$) from the interval $[-v,v]$ shifted by that baseline, fit a not-a-knot cubic curve on [0,p], evaluate it on channels 0 through p-1, and add that curve to the row.

### Appropriate uses

Add smooth baseline changes that remain correlated across nearby wavelengths.

### Limits and validation

The largest value across the whole input sets the size. If that maximum is zero, nothing changes. Cubic interpolation can overshoot the sampled controls. Changes around 2.2 times the absolute value of the largest entry times `perturbation_intensity` are possible.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/splines/spline_y_perturbations.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_y_perturbations.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)