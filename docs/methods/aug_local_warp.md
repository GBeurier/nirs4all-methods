# `aug_local_warp` — Piecewise-linear local wavelength warp

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_local_warp_*`

## Description

Random local wavelength warping.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_control_points` | `int` | `5` | Number of regularly placed anchors defining the smooth distortion. Minimum `1`. |
| `max_shift` | `double` | `1.0` | Maximum magnitude of the wavelength displacement at a control point. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `distribution` | `enum` | `"uniform"` | Law of the random draws. The parameters of the other law are not used. Values are `uniform`, `normal`. |
| `shift_std` | `double` | `0.5` | Standard deviation of the normal shifts of the control points, in the unit of the axis. Minimum `0.0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_local_warp_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L41) · [`n4m_augmentation_local_warp_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L35) · [`n4m_augmentation_local_warp_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L44). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LocalWarp(*, n_control_points=5, max_shift=1, seed=None, distribution='uniform', shift_std=0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2597).

```python
from n4m.roles import LocalWarp

X_aug = LocalWarp().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_local_warp(n_control_points = 5L, max_shift = 1.0, seed = NULL, distribution = "uniform", shift_std = 0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L933).

```r
library(n4m)
spec <- n4m_local_warp()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.wavelength.local_warp', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`LocalWarp.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2729).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.LocalWarp().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.wavelength.local_warp";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No paper is canonical for this exact local-warp heuristic. The native source, rather than the historical cubic Python variant, defines the shipped behavior.

### Mathematical principle

Choose `n_control_points` equally spaced wavelengths, draw their shifts from $U(-m,m)$ where $m$ is `max_shift`, linearly interpolate the shift field $s_i(\lambda)$, and compute $X'_i(\lambda)=X_i(\lambda-s_i(\lambda))$ by linear interpolation. With `distribution=normal`, the shifts are normal with mean zero and standard deviation `shift_std`.

### Appropriate uses

Robustness to smooth, non-uniform wavelength calibration distortions.

### Limits and validation

The current C implementation uses piecewise-linear control interpolation; it deliberately differs from the older cubic `splrep/splev` oracle. Large shifts can fold the query grid or create endpoint plateaus.

### Implementation

Python role API `n4m.augmentation.wavelength.LocalWarpAugmenter`; ABI 2 family `n4m_augmentation_local_warp_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_local_warp_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/wavelength/local_warp.h

## Qualification

No published implementation verified.

- Secondary: numpy.random.Generator normal control points and numpy.interp 2.4.6 (`equivalent-on-domain`). distribution=normal with the same PCG64 seed and a wavelength axis.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)