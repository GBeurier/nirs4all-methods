# `aug_particle_size` — Particle-size and path-length scatter heuristic

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_particle_size_*`

## Description

Stress-test powder calibrations against particle-size-dependent scatter and optical path length.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `mean_size_um` | `double` | `50.0` | Mean of the normal particle-size model in micrometres. |
| `size_variation_um` | `double` | `15.0` | Standard deviation in micrometres of the normal particle-size model. Minimum `0.0`. |
| `use_size_range` | `bool` | `false` | Sample sizes uniformly instead of drawing them from the normal size model. |
| `size_range_low_um` | `double` | `5.0` | Lower bound of particle size in the uniform model. |
| `size_range_high_um` | `double` | `500.0` | Upper bound of particle size in the uniform model. |
| `reference_size_um` | `double` | `50.0` | Reference particle size in micrometres used to compute relative scatter. |
| `wavelength_exponent` | `double` | `1.5` | Controls how rapidly the baseline scatter falls with increasing wavelength. |
| `size_effect_strength` | `double` | `0.1` | Amplitude multiplier for size-dependent scatter and correlated noise. |
| `include_path_length` | `bool` | `true` | Apply the particle-size-dependent optical path-length gain. |
| `path_length_sensitivity` | `double` | `0.5` | Changes the slope of optical gain against log relative particle size. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_particle_size_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L39) · [`n4m_augmentation_particle_size_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L30) · [`n4m_augmentation_particle_size_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L42). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ParticleSize(*, mean_size_um=50, size_variation_um=15, use_size_range=False, size_range_low_um=5, size_range_high_um=500, reference_size_um=50, wavelength_exponent=1.5, size_effect_strength=0.1, include_path_length=True, path_length_sensitivity=0.5, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2178).

```python
from n4m.roles import ParticleSize

X_aug = ParticleSize().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_particle_size(mean_size_um = 50.0, size_variation_um = 15.0, use_size_range = FALSE, size_range_low_um = 5.0, size_range_high_um = 500.0, reference_size_um = 50.0, wavelength_exponent = 1.5, size_effect_strength = 0.1, include_path_length = TRUE, path_length_sensitivity = 0.5, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L855).

```r
library(n4m)
spec <- n4m_particle_size()
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.scattering.particle_size', X_train, struct(), [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`ParticleSize.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2237).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.ParticleSize().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.scattering.particle_size";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

No single paper defines this simulator. It is physically motivated by diffuse scattering but uses an explicit empirical power law documented in the source, not a Mie or Kubelka–Munk solver.

### Mathematical principle

Draw a particle size and use its ratio to the reference size to control a wavelength-dependent baseline. Path-length scaling is optional, and the smoothed noise term is applied independently of that switch.

For particle size $d$ and reference size $d_0$, let $r=d/d_0$, $w_j=\operatorname{clip}(\lambda_j/1500,0.1,10)^{-e}$ at wavelength $\lambda_j$ and $s_0=a(\operatorname{clip}(r,0.1,10)^{-1/2}-1)$, with exponent $e$ and strength $a$. Add $s_0(w_j-\bar w)$, where $\bar w$ is the wavelength-factor mean. Only the baseline calculation clips the size ratio to [0.1, 10]. When enabled, multiply the spectrum including this baseline by $\operatorname{clip}(1+h\log r,0.7,1.5)$ with path-length sensitivity $h$. Then independently add Gaussian-filtered noise of input standard deviation $0.005a$ and smoothing width three channels.

### Appropriate uses

Stress-test powder calibrations against particle-size-dependent scatter and optical path length.

### Limits and validation

Supply finite, strictly increasing wavelengths in nm and particle sizes in micrometres. The coefficients have no verified experimental source.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/scattering/particle_size.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/particle_size.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)