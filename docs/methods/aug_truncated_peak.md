# `aug_truncated_peak` — Off-range Gaussian peak tails

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_truncated_peak_*`

## Description

Add the observable tail of a peak whose centre lies outside the measured spectral range.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `peak_probability` | `double` | `0.5` | Probability of drawing a peak at each enabled edge. Minimum `0.0`. Maximum `1.0`. |
| `amplitude_min` | `double` | `0.01` | Lower bound on the drawn perturbation amplitude in intensity units. |
| `amplitude_max` | `double` | `0.1` | Upper bound on the drawn perturbation amplitude in intensity units. |
| `width_min` | `double` | `50.0` | Positive lower bound on the Gaussian standard deviation in axis units. |
| `width_max` | `double` | `200.0` | Positive upper bound, at least width_min. |
| `left_edge` | `bool` | `true` | Allow peaks outside the lower end of the wavelength range. |
| `right_edge` | `bool` | `true` | Allow peaks outside the upper end of the wavelength range. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_truncated_peak_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L108) · [`n4m_augmentation_truncated_peak_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L100) · [`n4m_augmentation_truncated_peak_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/instrument.h#L113). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`TruncatedPeak(*, peak_probability=0.5, amplitude_min=0.01, amplitude_max=0.1, width_min=50, width_max=200, left_edge=True, right_edge=True, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1605).

```python
from n4m.roles import TruncatedPeak

X_aug = TruncatedPeak().augment(X_train, axis=axis)
```

Use one sample per row. List wavelengths in column order.

**R (source-verified):** [`n4m_truncated_peak(peak_probability = 0.5, amplitude_min = 0.01, amplitude_max = 0.1, width_min = 50.0, width_max = 200.0, left_edge = TRUE, right_edge = TRUE, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L767).

```r
library(n4m)
spec <- n4m_truncated_peak()
augmented <- n4m_augment(spec, X_train, axis = wavelengths)
```

Use training spectra only. Supply increasing wavelengths in nm.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
aux = struct('axis', wavelengths);
result = n4m.procedure('augmentation.edge_artifacts.truncated_peak', X_train, struct(), [], [], aux);
```

Use training spectra only. Supply increasing wavelengths in nm.

**JavaScript / WASM (source-verified):** [`TruncatedPeak.augment(X_train, axis)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1601).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.TruncatedPeak().augment(X_train, axis);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. List wavelengths in column order.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.edge_artifacts.truncated_peak";
let inputs = FitInputs::new(x).axis(&wavelengths);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Give wavelengths in nm in column order.

## Explanations

### Bibliographic source

No canonical paper defines this artifact generator. It is an internal model of bands whose centers lie just outside the measured interval.

### Mathematical principle

Test each enabled edge independently for a peak. Its centre lies 0.5–1.5 Gaussian standard deviations outside that boundary.

At wavelength $\lambda_j$, each realised peak contributes $A\exp[-(\lambda_j-\mu)^2/(2\sigma^2)]$, where $A$ is its amplitude, $\sigma$ is its width in the units of the axis and $\mu$ is its centre.

### Appropriate uses

Add the observable tail of a peak whose centre lies outside the measured spectral range.

### Limits and validation

Supply a finite axis in increasing or decreasing order. Use positive widths in the units of the axis. The maximum visible fraction of each peak is exp(−1/8), about 88%.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/edge_artifacts/truncated_peak.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/truncated_peak.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)