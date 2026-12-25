# `aug_dead_band` — Random noisy detector dead bands

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_dead_band_*`

## Description

Simulate dead spectral detector bands.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_bands` | `int` | `1` | Number of contiguous wavelength regions eligible for the spectral perturbation. Minimum `0`. |
| `width_low` | `int` | `5` | Low end of the range of defective band widths in channels. Minimum `1`. |
| `width_high` | `int` | `10` | Upper width bound in channels for a faulty band. Minimum `1`. |
| `noise_std` | `double` | `0.05` | Standard deviation of intensities sampled inside a failed band. Minimum `0.0`. |
| `probability` | `double` | `0.0` | Probability of generating the dead-band perturbation. Minimum `0.0`. Maximum `1.0`. |
| `variation_scope` | `enum` | `"sample"` | Draw a separate perturbation for each spectrum or share it across the batch. Values are `sample`, `batch`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_dead_band_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L105) · [`n4m_augmentation_dead_band_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L98) · [`n4m_augmentation_dead_band_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L108). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DeadBand(*, n_bands=1, width_low=5, width_high=10, noise_std=0.05, probability=0, variation_scope='sample', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1982).

```python
from n4m.roles import DeadBand

X_aug = DeadBand().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_dead_band(n_bands = 1L, width_low = 5L, width_high = 10L, noise_std = 0.05, probability = 0.0, variation_scope = "sample", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L811).

```r
library(n4m)
spec <- n4m_dead_band()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.scattering.dead_band', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`DeadBand.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2034).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.DeadBand().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.scattering.dead_band";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper defines this simulator. The number, width, probability, and replacement-noise rules are implementation-specific.

### Mathematical principle

With `probability`, select `n_bands`; sample each integer width and start, and replace the slice by independent $N(0,\text{noise_std}^2)$ values. Per-sample scope draws locations for each row; batch scope shares locations but still draws independent row noise.

### Appropriate uses

Stress-testing models against failed or unusable contiguous detector regions.

### Limits and validation

Replacement is centered at zero rather than the local baseline. At the default `probability=0`, the operator is a no-op. Overlapping bands may reduce affected coverage.

### Implementation

Python role API `n4m.augmentation.scattering.DeadBandAugmenter`; ABI 2 family `n4m_augmentation_dead_band_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_dead_band_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/dead_band.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)