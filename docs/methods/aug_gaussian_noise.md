# `aug_gaussian_noise` — Gaussian additive noise scaled to each spectrum

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_gaussian_noise_*`

## Description

Add Gaussian noise scaled to the amplitude variation of each spectrum.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `sigma` | `double` | `0.01` | Noise standard deviation as a fraction of the spectrum's population standard deviation. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |
| `smoothing_kernel_width` | `double` | `0.0` | Gaussian standard deviation in channels for reflected convolution of the noise before scaling. Zero disables smoothing. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_gaussian_noise_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L21) · [`n4m_augmentation_gaussian_noise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L16) · [`n4m_augmentation_gaussian_noise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GaussianNoise(*, sigma=0.01, seed=None, variation_scope='sample', smoothing_kernel_width=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1836).

```python
from n4m.roles import GaussianNoise

X_aug = GaussianNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_gaussian_noise(sigma = 0.01, seed = NULL, variation_scope = "sample", smoothing_kernel_width = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L803).

```r
library(n4m)
spec <- n4m_gaussian_noise()
augmented <- n4m_augment(spec, X_train)
```

Use training spectra only.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('augmentation.noise.gaussian_noise', X_train);
```

Use training spectra only.

**JavaScript / WASM (source-verified):** [`GaussianNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1857).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const X_aug = new n4m.GaussianNoise().augment(X_train);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "augmentation.noise.gaussian_noise";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let augmented = result.double_matrix("X")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

## Explanations

### Bibliographic source

There is no single canonical paper for additive-noise augmentation. Bjerrum, Glahder & Skov (2017), *Data Augmentation of Spectral Data for CNN Based Deep Chemometrics*, arXiv:1710.01927 (https://arxiv.org/abs/1710.01927), is a spectroscopy-specific precedent for perturbing spectra during training.

### Mathematical principle

Without smoothing, the noise is independent across channels. Gaussian smoothing correlates neighbouring channels and reduces the standard deviation. Away from the edges, widths of 1, 3 and 10 channels give about 0.53, 0.31 and 0.17 times the unsmoothed standard deviation.

For a spectrum $x$ of $p$ channels with mean $\bar x$, set $s_x^2=p^{-1}\sum_j(x_j-\bar x)^2$ and before smoothing return $x'_j=x_j+\sigma s_x Z_j$, with independent $Z_j\sim N(0,1)$.

### Appropriate uses

Add Gaussian noise scaled to the amplitude variation of each spectrum.

### Limits and validation

Use to probe white measurement noise whose magnitude follows the dynamic range of each spectrum. This model leaves flat calibration spectra unchanged.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/noise/gaussian_noise.c`.

For normalized smoothing weights, the noise standard deviation is multiplied by the square root of the sum of squared weights away from the edges.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/gaussian_noise.h; https://arxiv.org/abs/1710.01927


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)