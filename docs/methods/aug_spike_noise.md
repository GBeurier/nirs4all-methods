# `aug_spike_noise` — Sparse impulsive spike injection

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_spike_noise_*`

## Description

Stress-test a calibration against isolated channel spikes from acquisition faults.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_spikes_min` | `int` | `1` | Minimum number of spike events drawn for a row. Minimum `0`. |
| `n_spikes_max` | `int` | `3` | Maximum number of spike events drawn for a row. Minimum `0`. |
| `amplitude_min` | `double` | `-0.1` | Lower bound on the drawn perturbation amplitude in intensity units. |
| `amplitude_max` | `double` | `0.1` | Upper bound on the drawn perturbation amplitude in intensity units. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_spike_noise_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L41) · [`n4m_augmentation_spike_noise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L35) · [`n4m_augmentation_spike_noise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SpikeNoise(*, n_spikes_min=1, n_spikes_max=3, amplitude_min=-0.1, amplitude_max=0.1, seed=None, variation_scope='sample')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1929).

```python
from n4m.roles import SpikeNoise

X_aug = SpikeNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_spike_noise(n_spikes_min = 1L, n_spikes_max = 3L, amplitude_min = -0.1, amplitude_max = 0.1, seed = NULL, variation_scope = "sample")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L831).

```r
library(n4m)
spec <- n4m_spike_noise()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.noise.spike_noise', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`SpikeNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1960).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.SpikeNoise().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.noise.spike_noise";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical paper defines this exact spike simulator. It is an internal artifact model; the implementation source is the normative specification.

### Mathematical principle

For each row, an integer count $K_i$ is drawn uniformly from [`n_spikes_min`, `n_spikes_max`].

Candidate channel indices and amplitudes $a\sim U(a_{min},a_{max})$ are drawn, indices are sorted and deduplicated, and $X'_{i,j}=X_{i,j}+a$ at the retained locations.

Two spikes on the same channel count once. Sort the distinct channel indices and assign one amplitude to each.

### Appropriate uses

Stress-test a calibration against isolated channel spikes from acquisition faults.

### Limits and validation

Stress-testing models against isolated cosmic-ray, electronic, or acquisition spikes.

Coincident candidate indices reduce the realized spike count. Spikes affect one channel each and therefore do not model finite-width peaks or correlated glitches.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/noise/spike_noise.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/spike_noise.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)