# `aug_hetero_noise` — Signal-dependent heteroscedastic noise

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_hetero_noise_*`

## Description

Simulate detector noise that grows with the absolute intensity of each channel.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `noise_base` | `double` | `0.001` | Standard deviation of the additive noise at zero intensity. Minimum `0.0`. |
| `noise_signal_dep` | `double` | `0.01` | Change in noise standard deviation per unit increase in absolute intensity. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_hetero_noise_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L50) · [`n4m_augmentation_hetero_noise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L45) · [`n4m_augmentation_hetero_noise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L49). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`HeteroNoise(*, noise_base=0.001, noise_signal_dep=0.01, seed=None, variation_scope='sample')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1867).

```python
from n4m.roles import HeteroNoise

X_aug = HeteroNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_hetero_noise(noise_base = 0.001, noise_signal_dep = 0.01, seed = NULL, variation_scope = "sample")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L811).

```r
library(n4m)
spec <- n4m_hetero_noise()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.noise.hetero_noise', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`HeteroNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1890).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.HeteroNoise().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.noise.hetero_noise";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No single publication defines this affine noise law. It is an internal measurement-noise heuristic documented by the native implementation.

### Mathematical principle

Add Gaussian noise whose standard deviation is an affine function of absolute intensity.

At a channel with intensity $x$, return $x'=x+(b+c|x|)Z$, where $Z\sim N(0,1)$, $b$ is the baseline scale and $c$ the signal-dependent coefficient. The conditional variance is $(b+c|x|)^2$.

### Appropriate uses

Simulate detector noise that grows with the absolute intensity of each channel.

### Limits and validation

Use when measurement noise increases with signal level. Estimate the two scales from replicate measurements if a quantitative detector model is needed.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/noise/hetero_noise.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/hetero_noise.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)