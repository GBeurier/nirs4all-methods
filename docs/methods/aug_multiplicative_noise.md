# `aug_multiplicative_noise` — Per-spectrum multiplicative gain noise

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_multiplicative_noise_*`

## Description

Apply per-element multiplicative Gaussian noise.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `sigma_gain` | `double` | `0.01` | Standard deviation of the spectrum-wide gain around one. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |
| `per_wavelength` | `bool` | `false` | Draw one gain per wavelength instead of a scalar gain. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_multiplicative_noise_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L31) · [`n4m_augmentation_multiplicative_noise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L25) · [`n4m_augmentation_multiplicative_noise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L29). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MultiplicativeNoise(*, sigma_gain=0.01, seed=None, variation_scope='sample', per_wavelength=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1819).

```python
from n4m.roles import MultiplicativeNoise

X_aug = MultiplicativeNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_multiplicative_noise(sigma_gain = 0.01, seed = NULL, variation_scope = "sample", per_wavelength = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L781).

```r
library(n4m)
spec <- n4m_multiplicative_noise()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.noise.multiplicative_noise', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`MultiplicativeNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1854).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.MultiplicativeNoise().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.noise.multiplicative_noise";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

Iwana, B. K. & Uchida, S. (2021). *An empirical survey of data augmentation for time series classification with neural networks*. PLOS ONE 16(7), e0254841. https://doi.org/10.1371/journal.pone.0254841.

### Mathematical principle

One draw is made per row: $g_i=1+\sigma_g Z_i$, $Z_i\sim\mathcal N(0,1)$, then $X'_{ij}=g_iX_{ij}$ for every wavelength. `sigma_gain` controls relative gain variation, so all channels in a spectrum move together.

### Appropriate uses

Simulating sample-wise optical gain, concentration scale, or path-length changes.

### Limits and validation

The public operator implements per-sample gain only: it does not draw an independent gain at every wavelength and does not constrain $g_i$ to be positive. Large `sigma_gain` can invert a spectrum.

### Implementation

Python role API `n4m.augmentation.noise.MultiplicativeNoise`; ABI 2 family `n4m_augmentation_multiplicative_noise_{create,apply,destroy}`.

The ABI-2 implementation is the `n4m_augmentation_multiplicative_noise_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/multiplicative_noise.h; https://arxiv.org/abs/1710.01927

## Qualification

Primary reference: time_series_augmentation.scaling 656318d18c0945080c969ce2bf839760880b8d30.
One channel per spectrum, equivalent to one Gaussian gain per row.

atol 1e-12 + rtol 1e-10 elementwise; row indices compare exactly.
`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_multiplicative_noise_published_draws`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)