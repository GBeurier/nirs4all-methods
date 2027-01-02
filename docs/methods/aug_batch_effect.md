# `aug_batch_effect` — Offset, slope, and gain batch effects

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_batch_effect_*`

## Description

Simulate additive baseline and multiplicative changes shared by acquisition sessions or varying by specimen.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `offset_std` | `double` | `0.02` | Standard deviation of the acquisition-level additive offset. Minimum `0.0`. |
| `slope_std` | `double` | `0.01` | Standard deviation of the additive tilt over the normalized wavelength span. Minimum `0.0`. |
| `gain_std` | `double` | `0.03` | Standard deviation of the spectrum-wide gain around one. Minimum `0.0`. |
| `variation_scope` | `enum` | `"sample"` | Draw perturbations independently by sample or share them across the batch. Values are `sample`, `batch`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_batch_effect_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L72) · [`n4m_augmentation_batch_effect_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L66) · [`n4m_augmentation_batch_effect_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/scattering.h#L75). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BatchEffect(*, offset_std=0.02, slope_std=0.01, gain_std=0.03, variation_scope='sample', seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2027).

```python
from n4m.roles import BatchEffect

X_aug = BatchEffect().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_batch_effect(offset_std = 0.02, slope_std = 0.01, gain_std = 0.03, variation_scope = "sample", seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L849).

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

**JavaScript / WASM (source-verified):** [`BatchEffect.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2063).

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

For `variation_scope="sample"`, draw a separate offset, slope and gain for each row. With `variation_scope="batch"`, share all three draws across rows.

At wavelength $\lambda_j$, form $u_j=(\lambda_j-\bar\lambda)/(\lambda_{\max}-\lambda_{\min})$ when the span is positive. Apply $x'_j=(1+g)x_j+a+bu_j$ with independent centred normal gain deviation $g$, offset $a$ and slope $b$. Draw once per sample or share one draw across the batch. A zero deviation removes the corresponding effect.

### Appropriate uses

Simulate additive baseline and multiplicative changes shared by acquisition sessions or varying by specimen.

### Limits and validation

Simulating acquisition-session or instrument-to-instrument affine shifts.

The default offset, slope and gain deviations (0.02, 0.01 and 0.03) are typical, unpublished settings for absorbance spectra. Set all three to zero for an exact copy. A shared batch draw models one batch only and does not attach batch labels.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/scattering/batch_effect.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/batch_effect.h


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)