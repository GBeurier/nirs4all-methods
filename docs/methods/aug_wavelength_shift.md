# `aug_wavelength_shift` — Rigid wavelength-axis shift

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_wavelength_shift_*`

## Description

Random spectral shift with linear interpolation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `shift_lo` | `double` | `-1.0` | Lower bound of the wavelength shift distribution. |
| `shift_hi` | `double` | `1.0` | Upper bound of the wavelength shift distribution. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `distribution` | `enum` | `"uniform"` | Law of the random draws. The parameters of the other law are not used. Values are `uniform`, `normal`. |
| `shift_mean` | `double` | `0.0` | Mean of the normal shifts, in the unit of the axis. |
| `shift_std` | `double` | `0.5` | Standard deviation of the normal shifts, in the unit of the axis. Minimum `0.0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_wavelength_shift_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L20) · [`n4m_augmentation_wavelength_shift_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L15) · [`n4m_augmentation_wavelength_shift_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L23). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WavelengthShift(*, shift_lo=-1, shift_hi=1, seed=None, distribution='uniform', shift_mean=0, shift_std=0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2631).

```python
from n4m.roles import WavelengthShift

X_aug = WavelengthShift().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_wavelength_shift(shift_lo = -1.0, shift_hi = 1.0, seed = NULL, distribution = "uniform", shift_mean = 0.0, shift_std = 0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L939).

```r
library(n4m)
spec <- n4m_wavelength_shift()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.wavelength.wavelength_shift', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`WavelengthShift.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2767).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.WavelengthShift().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.wavelength.wavelength_shift";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No unique paper defines this interpolation augmenter. It is an internal model of wavelength-registration uncertainty.

### Mathematical principle

For each spectrum draw $s_i\sim U(\text{shift_lo},\text{shift_hi})$ and evaluate $X'_i(\lambda_j)=X_i(\lambda_j-s_i)$ by linear interpolation. Outside the measured interval, endpoint values are held as in `numpy.interp`. With `distribution=normal`, $s_i$ is normal with mean `shift_mean` and standard deviation `shift_std`.

### Appropriate uses

Robustness to small calibration offsets in the wavelength axis.

### Limits and validation

Interpolation smooths sharp features and clamps beyond the endpoints. If no wavelength array is supplied, shift units are channel indices rather than nm.

### Implementation

Python role API `n4m.augmentation.wavelength.WavelengthShift`; ABI 2 family `n4m_augmentation_wavelength_shift_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_wavelength_shift_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/wavelength/wavelength_shift.h

## Qualification

No published implementation verified.

- Secondary: numpy.random.Generator normal shifts and numpy.interp 2.4.6 (`equivalent-on-domain`). distribution=normal with the same PCG64 seed and a wavelength axis.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)