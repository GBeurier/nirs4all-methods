# `aug_gaussian_noise` — Gaussian additive noise scaled to each spectrum

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_gaussian_noise_*`

## Description

Add IID Gaussian noise to each element of ``X``.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `sigma` | `double` | `0.01` | Noise standard deviation as a fraction of the spectrum's population standard deviation. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `variation_scope` | `enum` | `"sample"` | Draw independently per spectrum or share one random realization across the batch. Values are `sample`, `batch`. |
| `smoothing_kernel_width` | `double` | `0.0` | Gaussian standard deviation in channels for reflected convolution of the noise before scaling. Zero disables smoothing. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_gaussian_noise_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L21) · [`n4m_augmentation_gaussian_noise_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L16) · [`n4m_augmentation_gaussian_noise_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/noise.h#L20). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GaussianNoise(*, sigma=0.01, seed=None, variation_scope='sample', smoothing_kernel_width=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1842).

```python
from n4m.roles import GaussianNoise

X_aug = GaussianNoise().augment(X_train)
```

Use one sample per row.

**R (source-verified):** [`n4m_gaussian_noise(sigma = 0.01, seed = NULL, variation_scope = "sample", smoothing_kernel_width = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L789).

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

**JavaScript / WASM (source-verified):** [`GaussianNoise.augment(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1863).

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

For row $i$, the implementation computes the population standard deviation $s_i=\operatorname{std}(X_{i,:},\mathrm{ddof}=0)$ and returns $X'_{ij}=X_{ij}+\sigma s_i Z_{ij}$ with independent $Z_{ij}\sim\mathcal N(0,1)$. Thus `sigma` is a fraction of each spectrum's own spread; it is not an absolute noise standard deviation. `seed` or the supplied PCG64 stream fixes the draw sequence: one row-major block of standard normals, as `numpy.random.default_rng(seed).normal(0, 1, (n, p))`. The optional `draws` input replaces it with one recorded record of $np$ standard normals.

### Appropriate uses

Training-time robustness to approximately white detector or read noise when noise magnitude should follow the dynamic range of each spectrum.

### Limits and validation

Noise is independent across wavelengths and samples, with no smoothing or wavelength-dependent variance. Constant rows have $s_i=0$ and are unchanged; do not describe this operator as fixed-variance IID noise.

### Implementation

Python role API `n4m.augmentation.noise.GaussianAdditiveNoise`; ABI 2 family `n4m_augmentation_gaussian_noise_{create,apply,destroy}`. The formula is in `cpp/src/core/augmentation/noise/gaussian_noise.c`.

Equivalent secondary reference (an ecosystem implementation, so not an independent primary): `GaussianAdditiveNoise` of the nirs4all Python package 1.6.1 (`variation_scope = 'sample'`, no smoothing), whose numpy `Generator.normal` call is recorded and replayed through `draws`: 3 cells (20x50, 7x120, 40x31; `sigma` 0.01 to 0.2) agree to 1.1e-16 absolute, inside atol 1e-12 + rtol 1e-10. Re-run: `python -m benchmarks.cross_binding.qualify_draws_published --library build/dev-release/cpp/src/libn4m.so --out <dir> --only augmentation.noise.gaussian_noise`.

The ABI-2 implementation is the `n4m_augmentation_gaussian_noise_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/gaussian_noise.h; https://arxiv.org/abs/1710.01927

## Qualification

No published implementation verified for per-row standard-deviation-scaled Gaussian noise with this profile.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)