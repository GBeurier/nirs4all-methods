# `aug_temperature` — Region-specific temperature perturbation heuristic

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_temperature_*`

## Description

Explore how temperature changes may shift, broaden and rescale near-infrared bands.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `temperature_delta` | `double` | `5.0` | Fixed temperature change in degrees Celsius. Explicit zero leaves spectra unchanged. |
| `use_temp_range` | `bool` | `false` | Draw the change in temperature separately for each spectrum. |
| `temp_low` | `double` | `-5.0` | Lower bound on sampled temperature change in degrees Celsius. |
| `temp_high` | `double` | `5.0` | Upper bound on sampled temperature change in degrees Celsius. |
| `enable_shift` | `bool` | `true` | Include displacement of the spectral bands. |
| `enable_intensity` | `bool` | `true` | Include changes to band intensities. |
| `enable_broadening` | `bool` | `true` | Apply extra Gaussian broadening when the temperature change calls for it. |
| `region_specific` | `bool` | `true` | Use separate coefficients for known band regions instead of a uniform average. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_temperature_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L21) · [`n4m_augmentation_temperature_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L13) · [`n4m_augmentation_temperature_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L24). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Temperature(*, temperature_delta=5, use_temp_range=False, temp_low=-5, temp_high=5, enable_shift=True, enable_intensity=True, enable_broadening=True, region_specific=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1694).

```python
from n4m.roles import Temperature

X_aug = Temperature().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_temperature(temperature_delta = 5.0, use_temp_range = FALSE, temp_low = -5.0, temp_high = 5.0, enable_shift = TRUE, enable_intensity = TRUE, enable_broadening = TRUE, region_specific = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L789).

```r
library(n4m)
spec <- n4m_temperature(temperature_delta = 3)
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('temperature_delta', 3);
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.environmental.temperature', X_train, params, [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`Temperature.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1702).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.Temperature().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.environmental.temperature";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

No publication canonically defines the six coefficient presets used here. This is an internal phenomenological model; source coefficients and regions are normative.

### Mathematical principle

Use fixed `temperature_delta` or draw one from `temp_low`–`temp_high`. In six built-in O–H/C–H/N–H/water regions, sigmoid windows blend coefficient-scaled wavelength shift, intensity change, and Gaussian broadening. With `region_specific=False`, averages of those coefficients act over the full axis.

For a change $D$ in °C, the three coefficients $a,b,c$ give a shift $aD$ nm and gain $1+bD$. Only warming adds blur. For a region of width $W$ nm the added variance is $(W/4)^2[(1+cD)^2-1]$ in nm². Divide by the squared local wavelength step to obtain channel variance. Weight shifts, gain changes and added variances by smooth regional windows and divide by the larger of one and the sum of weights. Overlapping regions thus share the effect.

| Region | Range (nm) | Shift (nm/°C) | Intensity (per °C) | Broadening (per °C) |
|---|---:|---:|---:|---:|
| O–H first overtone | 1400–1520 | −0.30 | −0.002 | 0.001 |
| O–H combination | 1900–2000 | −0.40 | −0.003 | 0.0012 |
| C–H first overtone | 1650–1780 | −0.05 | −0.0005 | 0.0008 |
| N–H first overtone | 1490–1560 | −0.20 | −0.0015 | 0.001 |
| Free water | 1380–1420 | −0.10 | 0.003 | 0.0008 |
| Bound water | 1440–1500 | −0.35 | −0.004 | 0.0015 |

### Appropriate uses

Explore how temperature changes may shift, broaden and rescale near-infrared bands.

### Limits and validation

Supply finite, strictly increasing wavelengths in nm. Use these coefficients for sensitivity studies. The default +5 °C is a typical, unpublished setting for absorbance spectra. An axis far from the modeled bands may show no effect. Enable range sampling to draw from −5 to +5 °C by default.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/environmental/temperature.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/environmental/temperature.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)