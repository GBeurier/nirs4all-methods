# `aug_moisture` — Water-activity and moisture-band perturbation

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_moisture_*`

## Description

Simulate water-related displacement and amplitude changes in the main near-infrared water bands.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `water_activity_delta` | `double` | `0.0` | Fixed change in water activity before bounding to the physical unit interval. |
| `use_aw_range` | `bool` | `false` | Draw a change in water activity independently for each spectrum. |
| `aw_low` | `double` | `0.0` | Lower bound on drawn activity changes. |
| `aw_high` | `double` | `1.0` | Upper bound on drawn activity changes. |
| `reference_water_activity` | `double` | `0.5` | Nominal water activity from which perturbations are measured. |
| `free_water_fraction` | `double` | `0.3` | Multiplier on the sigmoid fraction of free relative to bound water. |
| `bound_water_shift` | `double` | `25.0` | Shift in nm per unit increase in bound fraction at the first band. |
| `moisture_content` | `double` | `0.1` | Moisture fraction controlling the intensity perturbation relative to ten percent. |
| `enable_shift` | `bool` | `true` | Include displacement of the spectral bands. |
| `enable_intensity` | `bool` | `true` | Include changes to band intensities. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_moisture_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L40) · [`n4m_augmentation_moisture_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L29) · [`n4m_augmentation_moisture_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L43). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Moisture(*, water_activity_delta=0, use_aw_range=False, aw_low=0, aw_high=1, reference_water_activity=0.5, free_water_fraction=0.3, bound_water_shift=25, moisture_content=0.1, enable_shift=True, enable_intensity=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1645).

```python
from n4m.roles import Moisture

X_aug = Moisture().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_moisture(water_activity_delta = 0.0, use_aw_range = FALSE, aw_low = 0.0, aw_high = 1.0, reference_water_activity = 0.5, free_water_fraction = 0.3, bound_water_shift = 25.0, moisture_content = 0.1, enable_shift = TRUE, enable_intensity = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L773).

```r
library(n4m)
spec <- n4m_moisture(water_activity_delta = 0.1)
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('water_activity_delta', 0.1);
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.environmental.moisture', X_train, params, [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`Moisture.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1652).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.Moisture().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.environmental.moisture";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

No canonical paper specifies this combined sigmoid/free-bound-water model. It is an internal heuristic with source-defined 1435 and 1930 wavelength bands.

### Mathematical principle

Add the fixed or uniformly sampled activity change to the reference activity. Clip both reference and perturbed activities to [0, 1]. Only a change in bound fraction moves the water bands. Intensity depends separately on moisture content.

For activity $a$ use $B(a)=1-f_0/(1+e^{-8(a-0.5)})$, with $f_0$ given by `free_water_fraction`. Set $d$ to `bound_water_shift` times $B(a)-B(a_{ref})$. Apply successive local shifts of $d$ and $0.8d$ nm at 1435 and 1930 nm, with Gaussian widths 50 and 40 nm. Ignore shifts below 0.01 nm in magnitude. At these centres add unit-height Gaussians of widths 40 and 35 nm scaled by $(m-0.10)|\bar x|$ for moisture fraction $m$ and shifted row mean $\bar x$.

### Appropriate uses

Simulate water-related displacement and amplitude changes in the main near-infrared water bands.

### Limits and validation

Supply finite, strictly increasing wavelengths in nm. The band constants have no verified experimental source. The defaults leave the spectrum unchanged. Large shifts can reverse the local sampling order.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/environmental/moisture.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/environmental/moisture.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)