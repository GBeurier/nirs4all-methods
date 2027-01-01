# `aug_unsharp_mask` — Unsharp spectral masking

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_unsharp_mask_*`

## Description

Enhance some spectra's fine-scale detail to simulate differences in apparent band sharpness.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `amount_lo` | `double` | `0.1` | Lower bound on the high-frequency residual multiplier. |
| `amount_hi` | `double` | `0.5` | Upper bound on the weight of the added high-frequency residual. |
| `sigma` | `double` | `1.0` | Gaussian standard deviation in channels. It must be greater than zero. |
| `kernel_width` | `int` | `11` | Number of channels spanned by the Gaussian smoothing kernel. Minimum `1`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_unsharp_mask_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L67) · [`n4m_augmentation_unsharp_mask_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L62) · [`n4m_augmentation_unsharp_mask_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L70). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`UnsharpMask(*, amount_lo=0.1, amount_hi=0.5, sigma=1, kernel_width=11, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2444).

```python
from n4m.roles import UnsharpMask

X_aug = UnsharpMask().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_unsharp_mask(amount_lo = 0.1, amount_hi = 0.5, sigma = 1.0, kernel_width = 11L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L903).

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

**JavaScript / WASM (source-verified):** [`UnsharpMask.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2534).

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

Amplify fine-scale detail by adding a portion of the residual from Gaussian smoothing.

Build a Gaussian-smoothed row $S_i=G_{\sigma,w}*X_i$, draw $a_i\sim U(\text{amount_lo},\text{amount_hi})$, and compute $X'_i=X_i+a_i(X_i-S_i)$. `sigma` and odd `kernel_width` set the low-pass scale; `amount_*` controls sharpening.

### Appropriate uses

Enhance some spectra's fine-scale detail to simulate differences in apparent band sharpness.

### Limits and validation

Varying apparent spectral resolution and sensitivity to narrow bands during training.

Sharpening amplifies high-frequency noise and can create overshoot. Reflection repeats each edge value.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/spectral/unsharp_mask.c`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/unsharp_mask.h

## Qualification

Comparison with [skimage.filters.unsharp_mask 0.25.2](https://scikit-image.org/docs/0.25.x/api/skimage.filters.html#skimage.filters.unsharp_mask).

The check processes double-precision spectra row by row with a fixed amount and `preserve_range=True`. For the integer radii tested, the kernel width is $2\,\mathrm{round}(4\sigma)+1$.

`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_unsharp_mask`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)