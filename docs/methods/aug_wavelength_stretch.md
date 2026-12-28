# `aug_wavelength_stretch` — Wavelength-axis stretch about its center

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_wavelength_stretch_*`

## Description

Random wavelength-axis stretching.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `stretch_lo` | `double` | `0.99` | Lower bound of the wavelength stretch distribution. |
| `stretch_hi` | `double` | `1.01` | Upper bound of the wavelength stretching factor. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `distribution` | `enum` | `"uniform"` | Law of the random draws. The parameters of the other law are not used. Values are `uniform`, `normal`. |
| `stretch_mean` | `double` | `1.0` | Mean of the normal stretch factors. |
| `stretch_std` | `double` | `0.005` | Standard deviation of the normal stretch factors. A factor of zero or less is refused. Minimum `0.0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_wavelength_stretch_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L30) · [`n4m_augmentation_wavelength_stretch_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L25) · [`n4m_augmentation_wavelength_stretch_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/wavelength.h#L33). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WavelengthStretch(*, stretch_lo=0.99, stretch_hi=1.01, seed=None, distribution='uniform', stretch_mean=1, stretch_std=0.005)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2668).

```python
from n4m.roles import WavelengthStretch

X_aug = WavelengthStretch().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_wavelength_stretch(stretch_lo = 0.99, stretch_hi = 1.01, seed = NULL, distribution = "uniform", stretch_mean = 1.0, stretch_std = 0.005)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L951).

```r
library(n4m)
spec <- n4m_wavelength_stretch()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.wavelength.wavelength_stretch', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`WavelengthStretch.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2806).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.WavelengthStretch().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.wavelength.wavelength_stretch";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical publication specifies this augmenter; it is a wavelength-scale calibration heuristic whose exact interpolation is defined by the source.

### Mathematical principle

With axis center $\bar\lambda$, draw $f_i\sim U(\text{stretch_lo},\text{stretch_hi})$ and evaluate $X'_i(\lambda_j)=X_i(\bar\lambda+(\lambda_j-\bar\lambda)/f_i)$ using linear interpolation. Factors above one broaden the coordinate scale. With `distribution=normal`, $f_i$ is normal with mean `stretch_mean` and standard deviation `stretch_std`, and a factor of zero or less is refused.

### Appropriate uses

Simulating small wavelength-scale expansion or compression across instruments.

### Limits and validation

The deformation is globally affine and cannot represent local calibration error. Endpoint clamping and the implicit unit grid apply as for wavelength shift.

### Implementation

Python role API `n4m.augmentation.wavelength.WavelengthStretch`; ABI 2 family `n4m_augmentation_wavelength_stretch_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_wavelength_stretch_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/wavelength/wavelength_stretch.h

## Qualification

No published implementation verified.

- Secondary: numpy.random.Generator normal factors and numpy.interp 2.4.6 (`equivalent-on-domain`). distribution=normal with the same PCG64 seed and a wavelength axis.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)