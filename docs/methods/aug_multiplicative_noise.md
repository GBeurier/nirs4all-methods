# `aug_multiplicative_noise` — Per-spectrum multiplicative gain noise

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_multiplicative_noise_*`

## Description

Simulate optical gain changes across spectra or wavelengths.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `sigma_gain` | `double` | `0.01` | Standard deviation of the spectrum-wide gain around one. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |
| `per_wavelength` | `bool` | `false` | Draw one gain per wavelength instead of a scalar gain. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI:** [`n4m_augmentation_multiplicative_noise_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L31) · [`n4m_augmentation_multiplicative_noise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L25) · [`n4m_augmentation_multiplicative_noise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L29). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`MultiplicativeNoise(*, sigma_gain=0.01, seed=None, variation_scope='sample', per_wavelength=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1898).

```python
from n4m.roles import MultiplicativeNoise

X_aug = MultiplicativeNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_multiplicative_noise(sigma_gain = 0.01, seed = NULL, variation_scope = "sample", per_wavelength = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L815).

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

**JavaScript / WASM (source-verified):** [`MultiplicativeNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1923).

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

Draw one gain per spectrum by default. With `per_wavelength=True`, draw a gain for each value. With batch scope, all rows share the scalar or vector of gains.

For each gain draw $Z\sim N(0,1)$ and multiply the corresponding intensities by $1+\sigma_gZ$.

### Appropriate uses

Simulate optical gain changes across spectra or wavelengths.

### Limits and validation

Use a shared gain across wavelengths to model changes in optical path length. Large gain deviations can invert intensities.

### Implementation

The calculation is implemented in `cpp/src/core/augmentation/noise/multiplicative_noise.c`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/multiplicative_noise.h; https://arxiv.org/abs/1710.01927

## Qualification

Comparison with time_series_augmentation.scaling 656318d18c0945080c969ce2bf839760880b8d30.

The comparison is limited to one channel per spectrum. In this case each spectrum receives a single Gaussian gain.

`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_multiplicative_noise_published_draws`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)