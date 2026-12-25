# `aug_batch_effect` — Offset, slope, and gain batch effects

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_batch_effect_*`

## Description

Random offset, slope and gain batch effects.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `offset_std` | `double` | `0.0` | Standard deviation of the acquisition-level additive offset. Minimum `0.0`. |
| `slope_std` | `double` | `0.0` | Standard deviation of the additive tilt over the normalized wavelength span. Minimum `0.0`. |
| `gain_std` | `double` | `0.0` | Standard deviation of the spectrum-wide gain around one. Minimum `0.0`. |
| `variation_scope` | `enum` | `"sample"` | Draw perturbations independently by sample or share them across the batch. Values are `sample`, `batch`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_batch_effect_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L72) · [`n4m_augmentation_batch_effect_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L66) · [`n4m_augmentation_batch_effect_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L75). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BatchEffect(*, offset_std=0, slope_std=0, gain_std=0, variation_scope='sample', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1948).

```python
from n4m.roles import BatchEffect

X_aug = BatchEffect().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_batch_effect(offset_std = 0.0, slope_std = 0.0, gain_std = 0.0, variation_scope = "sample", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L805).

```r
library(n4m)
spec <- n4m_batch_effect()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.scattering.batch_effect', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`BatchEffect.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1994).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.BatchEffect().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.scattering.batch_effect";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical publication defines this three-component simulator. It is an internal instrument/session perturbation model related to affine spectral augmentation.

### Mathematical principle

On centered normalized wavelength $t_j$, draw $a\sim N(0,\sigma_a^2)$, $b\sim N(0,\sigma_b^2)$ and $g\sim N(1,\sigma_g^2)$, then $X'_{ij}=gX_{ij}+a+bt_j$. `variation_scope=0` draws a tuple per row; scope 1 shares one tuple across the batch.

### Appropriate uses

Simulating acquisition-session or instrument-to-instrument affine shifts.

### Limits and validation

Zero defaults make this a no-op until standard deviations are set. A shared batch draw models one batch only and does not attach batch labels.

### Implementation

Python role API `n4m.augmentation.scattering.BatchEffectAugmenter`; ABI 2 family `n4m_augmentation_batch_effect_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_batch_effect_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/batch_effect.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)