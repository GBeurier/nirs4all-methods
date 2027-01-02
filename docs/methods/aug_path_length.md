# `aug_path_length` — Multiplicative path-length perturbation

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_path_length_*`

## Description

Simulate the change in overall spectral intensity caused by a longer or shorter optical path.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `path_length_std` | `double` | `0.05` | Standard deviation of the multiplicative path-length factor before flooring. Minimum `0.0`. |
| `min_path_length` | `double` | `0.1` | Nonnegative lower bound on the factor. The default is 0.1 and zero is allowed. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_path_length_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L40) · [`n4m_augmentation_path_length_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L35) · [`n4m_augmentation_path_length_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/drift.h#L39). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PathLength(*, path_length_std=0.05, min_path_length=0.1, seed=None, variation_scope='sample')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1384).

```python
from n4m.roles import PathLength

X_aug = PathLength().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_path_length(path_length_std = 0.05, min_path_length = 0.1, seed = NULL, variation_scope = "sample")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L731).

```r
library(n4m)
spec <- n4m_path_length()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.drift.path_length', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`PathLength.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1371).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.PathLength().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.drift.path_length";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

There is no paper canonical to this random simulator. Its physical motivation is the multiplicative path-length/scatter term treated by Martens & Stark (1991), DOI 10.1016/0731-7085(91)80188-F (https://doi.org/10.1016/0731-7085(91)80188-F).

### Mathematical principle

Apply a single nonnegative optical path-length factor across each spectrum.

For row $i$, draw $L_i=1+sZ_i$ with `path_length_std` $s$ and $Z_i\sim\mathcal N(0,1)$, clamp $L_i$ below by `min_path_length`, and return $X'_{ij}=L_iX_{ij}$.

### Appropriate uses

Simulate the change in overall spectral intensity caused by a longer or shorter optical path.

### Limits and validation

Training against moderate sample-thickness or optical path-length variability.

Every wavelength receives the same factor, so wavelength-dependent scattering and additive baselines are absent. The lower clamp makes the factor distribution non-Gaussian when variability is large.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/drift/path_length.c`. No published implementation was verified for this procedure.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/drift/path_length.h; https://doi.org/10.1016/0731-7085(91)80188-F


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)