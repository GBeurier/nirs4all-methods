# `aug_hetero_noise` — Signal-dependent heteroscedastic noise

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_hetero_noise_*`

## Description

Noise whose standard deviation depends on signal magnitude.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `noise_base` | `double` | `0.001` | Standard deviation of the additive noise at zero intensity. Minimum `0.0`. |
| `noise_signal_dep` | `double` | `0.01` | Change in noise standard deviation per unit increase in absolute intensity. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_hetero_noise_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L50) · [`n4m_augmentation_hetero_noise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L45) · [`n4m_augmentation_hetero_noise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L49). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`HeteroNoise(*, noise_base=0.001, noise_signal_dep=0.01, seed=None, variation_scope='sample')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1788).

```python
from n4m.roles import HeteroNoise

X_aug = HeteroNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_hetero_noise(noise_base = 0.001, noise_signal_dep = 0.01, seed = NULL, variation_scope = "sample")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L775).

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

**JavaScript / WASM (source-verified):** [`HeteroNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1820).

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

At cell $(i,j)$ the noise scale is $s_{ij}=b+c|X_{ij}|$, where $b$ is `noise_base` and $c$ is `noise_signal_dep`; the output is $X'_{ij}=X_{ij}+s_{ij}Z_{ij}$ with $Z_{ij}\sim\mathcal N(0,1)$.

### Appropriate uses

Simulating instruments whose absolute noise increases with signal magnitude.

### Limits and validation

The affine variance law is phenomenological, independent across channels, and can yield a negative scale if parameters are chosen outside their intended non-negative range. It is not a calibrated photon-counting model.

### Implementation

Python role API `n4m.augmentation.noise.HeteroscedasticNoiseAugmenter`; ABI 2 family `n4m_augmentation_hetero_noise_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_hetero_noise_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/hetero_noise.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)