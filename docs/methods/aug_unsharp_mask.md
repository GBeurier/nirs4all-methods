# `aug_unsharp_mask` — Unsharp spectral masking

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_unsharp_mask_*`

## Description

Random unsharp spectral mask.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `amount_lo` | `double` | `0.1` | Lower bound on the high-frequency residual multiplier. |
| `amount_hi` | `double` | `0.5` | Upper bound on the weight of the added high-frequency residual. |
| `sigma` | `double` | `1.0` | Gaussian smoothing standard deviation in channel units. Minimum `0.0`. |
| `kernel_width` | `int` | `11` | Number of channels spanned by the Gaussian smoothing kernel. Minimum `1`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_unsharp_mask_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L67) · [`n4m_augmentation_unsharp_mask_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L62) · [`n4m_augmentation_unsharp_mask_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L70). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`UnsharpMask(*, amount_lo=0.1, amount_hi=0.5, sigma=1, kernel_width=11, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2365).

```python
from n4m.roles import UnsharpMask

X_aug = UnsharpMask().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_unsharp_mask(amount_lo = 0.1, amount_hi = 0.5, sigma = 1.0, kernel_width = 11L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L877).

```r
library(n4m)
spec <- n4m_unsharp_mask()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.spectral.unsharp_mask', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`UnsharpMask.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2465).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.UnsharpMask().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.spectral.unsharp_mask";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Unsharp masking is a classical signal/image sharpening construction, but no single NIR paper defines this stochastic parameterization; source code is normative.

### Mathematical principle

Build a Gaussian-smoothed row $S_i=G_{\sigma,w}*X_i$, draw $a_i\sim U(\text{amount_lo},\text{amount_hi})$, and compute $X'_i=X_i+a_i(X_i-S_i)$. `sigma` and odd `kernel_width` set the low-pass scale; `amount_*` controls sharpening.

### Appropriate uses

Varying apparent spectral resolution and sensitivity to narrow bands during training.

### Limits and validation

Sharpening amplifies high-frequency noise and can create overshoot. Reflect padding changes behavior near the first and last wavelengths.

### Implementation

Python role API `n4m.augmentation.spectral.UnsharpMask`; ABI 2 family `n4m_augmentation_unsharp_mask_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_unsharp_mask_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/unsharp_mask.h

## Qualification

Primary reference: skimage.filters.unsharp_mask 0.25.2.
Float64 spectra processed row by row with fixed amount and preserve_range=True. Map native sigma to radius and set kernel_width to 2*round(4*sigma)+1 for the tested integer radii.

3 cases, maximum absolute 8.88e-16 and relative 1.20e-14.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_unsharp_mask`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)