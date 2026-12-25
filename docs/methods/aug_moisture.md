# `aug_moisture` — Water-activity and moisture-band perturbation

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_moisture_*`

## Description

Water activity and moisture-content spectral perturbation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `water_activity_delta` | `double` | `0.0` | Fixed change in water activity before bounding to the physical unit interval. |
| `use_aw_range` | `bool` | `false` | Draw a change in water activity independently for each spectrum. |
| `aw_low` | `double` | `0.0` | Lower bound on drawn activity changes. |
| `aw_high` | `double` | `1.0` | Upper bound on drawn activity changes. |
| `reference_water_activity` | `double` | `0.5` | Nominal water activity from which perturbations are measured. |
| `free_water_fraction` | `double` | `0.3` | Multiplier on the sigmoid fraction of free relative to bound water. |
| `bound_water_shift` | `double` | `25.0` | Wavelength shift for the fully bound-water case at the first water band. |
| `moisture_content` | `double` | `0.1` | Moisture fraction controlling the intensity perturbation relative to ten percent. |
| `enable_shift` | `bool` | `true` | Include displacement of the spectral bands. |
| `enable_intensity` | `bool` | `true` | Include changes to band intensities. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_moisture_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L40) · [`n4m_augmentation_moisture_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L29) · [`n4m_augmentation_moisture_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L43). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Moisture(*, water_activity_delta=0, use_aw_range=False, aw_low=0, aw_high=1, reference_water_activity=0.5, free_water_fraction=0.3, bound_water_shift=25, moisture_content=0.1, enable_shift=True, enable_intensity=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1615).

```python
from n4m.roles import Moisture

X_aug = Moisture().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_moisture(water_activity_delta = 0.0, use_aw_range = FALSE, aw_low = 0.0, aw_high = 1.0, reference_water_activity = 0.5, free_water_fraction = 0.3, bound_water_shift = 25.0, moisture_content = 0.1, enable_shift = TRUE, enable_intensity = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L747).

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

**JavaScript / WASM (source-verified):** [`Moisture.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1634).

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

Set water activity $a_w=\operatorname{clip}(a_{ref}+\Delta a,0,1)$, with fixed or uniformly drawn $\Delta a$. A sigmoid allocates free versus bound water. Bound fraction shifts windows around 1435 and 1930; optional intensity adds Gaussian band profiles scaled by `moisture_content/0.10 - 1` and the row mean magnitude.

### Appropriate uses

Sensitivity studies for water-band displacement and amplitude changes in moist materials.

### Limits and validation

Band centers assume compatible wavelength units and coverage. The model is qualitative, not a calibration from water activity or moisture percentage to absorbance.

### Implementation

Python role API `n4m.augmentation.instrument.MoistureAugmenter`; ABI 2 family `n4m_augmentation_moisture_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_moisture_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/environmental/moisture.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)