# `aug_gauss_jitter` — Random Gaussian smoothing jitter

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_gauss_jitter_*`

## Description

Gaussian smoothing jitter.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `sigma_lo` | `double` | `0.5` | Minimum Gaussian standard deviation in channel units. Minimum `0.0`. |
| `sigma_hi` | `double` | `1.5` | Maximum Gaussian standard deviation in channel units. Minimum `0.0`. |
| `kernel_width` | `int` | `9` | Number of channels spanned by the Gaussian smoothing kernel. Minimum `1`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_gauss_jitter_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L57) · [`n4m_augmentation_gauss_jitter_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L52) · [`n4m_augmentation_gauss_jitter_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/spectral.h#L60). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GaussJitter(*, sigma_lo=0.5, sigma_hi=1.5, kernel_width=9, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L2290).

```python
from n4m.roles import GaussJitter

X_aug = GaussJitter().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_gauss_jitter(sigma_lo = 0.5, sigma_hi = 1.5, kernel_width = 9L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L859).

```r
library(n4m)
spec <- n4m_gauss_jitter()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.spectral.gauss_jitter', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`GaussJitter.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L2363).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.GaussJitter().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.spectral.gauss_jitter";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

No unique paper defines randomizing the smoothing width. The operator is a stochastic Gaussian convolution whose source defines boundary behavior.

### Mathematical principle

For each spectrum draw $s_i\sim U(\text{sigma_lo},\text{sigma_hi})$, build the normalized odd-width kernel $k(t)\propto\exp[-t^2/(2s_i^2)]$, and convolve along wavelength with reflect padding. `kernel_width` truncates the Gaussian.

### Appropriate uses

Robustness to small variations in spectral resolution or smoothing strength.

### Limits and validation

This is smoothing, despite the name “jitter”; it adds no random residual noise. Finite kernel width and reflected boundaries affect edge bands.

### Implementation

Python role API `n4m.augmentation.spectral.GaussianJitter`; ABI 2 family `n4m_augmentation_gauss_jitter_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_gauss_jitter_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/gauss_jitter.h

## Qualification

Primary reference: torchvision.transforms.v2.GaussianBlur 0.25.0+cpu.
One float64 spectrum per invocation with a horizontal odd-width kernel, reflection without repeating endpoints, and Torch's recorded sigma. Native replay uses sigma_lo=sigma_hi for each row.

2 cases, maximum absolute 3.33e-16 and relative 7.27e-15.
`benchmarks/cross_binding/tests/test_published_spectral_augmentation.py:test_gauss_jitter`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)