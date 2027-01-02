# `aug_magnitude_warp` — Smooth multiplicative magnitude warp

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_magnitude_warp_*`

## Description

Simulate smoothly varying detector sensitivity by multiplying spectra by wavelength-dependent gains.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_control_points` | `int` | `5` | Number of equally spaced gain controls. Use at least two. |
| `gain_lo` | `double` | `0.9` | Lower edge of the range of multiplicative gains. |
| `gain_hi` | `double` | `1.1` | Upper edge of the range of multiplicative gains. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_magnitude_warp_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L78) · [`n4m_augmentation_magnitude_warp_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L72) · [`n4m_augmentation_magnitude_warp_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MagnitudeWarp(*, n_control_points=5, gain_lo=0.9, gain_hi=1.1, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2419).

```python
from n4m.roles import MagnitudeWarp

X_aug = MagnitudeWarp().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_magnitude_warp(n_control_points = 5L, gain_lo = 0.9, gain_hi = 1.1, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L907).

```r
library(n4m)
spec <- n4m_magnitude_warp()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.spectral.magnitude_warp', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`MagnitudeWarp.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2499).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.MagnitudeWarp().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.spectral.magnitude_warp";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No paper is canonical for this exact spectral warp. The current native linear interpolation path is the normative algorithm.

### Mathematical principle

At equally spaced control wavelengths draw gains from $U(\text{gain_lo},\text{gain_hi})$, linearly interpolate a gain field $g_i(\lambda)$, and return $X'_i(\lambda)=g_i(\lambda)X_i(\lambda)$. `n_control_points` controls the field's spatial frequency.

For control values $g_k$ drawn across the axis, let $g(\lambda)$ be the linearly interpolated gain at wavelength $\lambda$. Transform each intensity to $g(\lambda)x(\lambda)$.

### Appropriate uses

Simulate smoothly varying detector sensitivity by multiplying spectra by wavelength-dependent gains.

### Limits and validation

Use to test wavelength-dependent gains. Linear interpolation stays between neighbouring control values. Negative gains can reverse the signal.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/spectral/magnitude_warp.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/magnitude_warp.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)