# `aug_rotate_translate` — Random hinged rotation-and-translation pattern

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_rotate_translate_*`

## Description

Random rotate/translate spectral augmentation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `p_range` | `double` | `2.0` | Sets the magnitude of the sampled slopes per unit normalized channel coordinate. |
| `y_factor` | `double` | `3.0` | Divisor of the spectrum's maximum when setting the upper hinge-height bound. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_rotate_translate_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L40) · [`n4m_augmentation_rotate_translate_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L35) · [`n4m_augmentation_rotate_translate_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L43). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RotateTranslate(*, p_range=2, y_factor=3, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1926).

```python
from n4m.roles import RotateTranslate

X_aug = RotateTranslate().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_rotate_translate(p_range = 2.0, y_factor = 3.0, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L799).

```r
library(n4m)
spec <- n4m_rotate_translate()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.random.rotate_translate', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`RotateTranslate.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1959).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.RotateTranslate().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.random.rotate_translate";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No canonical publication defines this piecewise-linear augmenter. Its exact hinge construction and scaling are internal nirs4all behavior.

### Mathematical principle

On a normalized channel axis, the engine samples a hinge and constructs two linear slopes meeting there. The resulting rotation/translation pattern is scaled by each row's standard deviation and by `p_range`/`y_factor`, then added to the spectrum.

### Appropriate uses

Perturbing global tilt and offset while allowing different left/right slopes.

### Limits and validation

This is a geometric heuristic rather than a literal coordinate rotation. Its amplitude vanishes for constant rows and depends on the row's scale.

### Implementation

Python role API `n4m.augmentation.mixup.RotateTranslateAugmenter`; ABI 2 family `n4m_augmentation_rotate_translate_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_rotate_translate_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/random/rotate_translate.h

## Qualification

No published implementation verified.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)