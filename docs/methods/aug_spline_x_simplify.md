# `aug_spline_x_simplify` — Cubic-spline reconstruction from sparse x controls

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spline_x_simplification_*`

## Description

Simplify each spectrum via a cubic B-spline through a random control
subset on the x-axis (nirs4all ``Spline_X_Simplification``). ``spline_points
<= 0`` selects the reference default of n_features // 4. Mirrors the
reference defaults (``uniform=False``).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `spline_points` | `int` | `-1` | Requested number of controls before endpoint insertion and deduplication in nonuniform mode. The automatic count is $\lfloor p/4\rfloor$ for $p$ channels. |
| `uniform` | `bool` | `false` | Keep evenly spaced control points rather than drawing their locations. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_spline_x_simplification_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L63) · [`n4m_augmentation_spline_x_simplification_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L58) · [`n4m_augmentation_spline_x_simplification_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/splines.h#L66). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SplineXSimplification(*, spline_points=-1, uniform=False, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2553).

```python
from n4m.roles import SplineXSimplification

X_aug = SplineXSimplification().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spline_x_simplification(spline_points = -1L, uniform = FALSE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L921).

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

**JavaScript / WASM (source-verified):** [`SplineXSimplification.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2665).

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

No canonical paper defines this augmentation heuristic. It uses a classical interpolating B-spline but the control subset and parity rules are implementation-specific.

### Mathematical principle

Keep `spline_points` channel/value controls (default $p/4$), selected uniformly or by PCG64 sampling without replacement. Fit an interpolating not-a-knot cubic B-spline through those controls and evaluate it at all original channels.

### Appropriate uses

Testing robustness to reduced effective spectral resolution and sparse sampling.

### Limits and validation

Fine features between controls are irrecoverable and cubic interpolation may overshoot. This x variant does not apply the curve variant's final `unique` step in uniform mode.

### Implementation

Python role API `n4m.augmentation.splines.SplineXSimplificationAugmenter`; ABI 2 family `n4m_augmentation_spline_x_simplification_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_spline_x_simplification_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_simplify_common.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)