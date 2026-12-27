# `pp_fck_static` — Static fractional convolutional-kernel bank

_Group_: **Feature extraction** · _C ABI_: `n4m_transform_fck_static_*`

## Description

Static fractional convolutional kernel bank transformer.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `kernel_size` | `int` (required) | `—` | Number of channels in the filter, odd with the gaussian kernel. Minimum `3`. |
| `alphas` | `double_array` (required) | `—` | Fractional orders evaluated by the spectral filter bank. |
| `sigmas` | `double_array` (required) | `—` | Factors scaling the filter coordinate in each convolution branch. With grunwald_letnikov, the step between two channels. |
| `additional_kernel_sizes` | `int_array` | `[]` | Additional widths after kernel_size, odd with the gaussian kernel, evaluated for each order and coordinate scale. Supports share a center, or their last channel with grunwald_letnikov. |
| `mode` | `enum` | `"nearest"` | Boundary convention as in scipy.ndimage.convolve1d. Constant uses zero. Values are `nearest`, `reflect`, `mirror`, `constant`, `wrap`. |
| `sigma` | `double` | `3.0` | Positive standard deviation of the common Gaussian envelope in scaled index units. Only for the gaussian kernel. Minimum `0`. |
| `kernel` | `enum` | `"gaussian"` | Family of the kernels. gaussian is the original bank of this package. grunwald_letnikov has the weights of the published fractional derivative. Values are `gaussian`, `grunwald_letnikov`. |
| `preset` | `enum` | `"none"` | Conventions of a package. differint gives the values of its function GL when kernel_size is the number of channels and this number is even. Values are `none`, `differint`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `differint` | Function GL of differint 1.0.0, with kernel_size equal to the number of channels, which is even. GL convolves without padding, so the end of the spectrum enters its first channels | `kernel=grunwald_letnikov`, `mode=wrap` | — |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_fck_static_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/specialized.h#L26) · [`n4m_transform_fck_static_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/specialized.h#L31) · [`n4m_transform_fck_static_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/specialized.h#L35) · [`n4m_transform_fck_static_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/specialized.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FCKStaticTransformer(*, kernel_size=None, alphas=None, sigmas=None, additional_kernel_sizes=(), mode='nearest', sigma=3, kernel='gaussian', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7353).

```python
from n4m.roles import FCKStaticTransformer

model = FCKStaticTransformer(
    kernel_size=5,
    alphas=[0.0, 1.0],
    sigmas=[1.0, 2.0],
)
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_fck_static(kernel_size = NULL, alphas = NULL, sigmas = NULL, additional_kernel_sizes = c(), mode = "nearest", sigma = 3.0, kernel = "gaussian", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1877).

```r
library(n4m)
spec <- n4m_fck_static(kernel_size = 5, alphas = c(1), sigmas = c(2))
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.specialized.fck_static');
step.params = struct('kernel_size', 5, 'alphas', [1], 'sigmas', [2]);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`FCKStaticTransformer.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8034).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FCKStaticTransformer({
  kernel_size: 5,
  alphas: [0.0, 1.0],
  sigmas: [1.0, 2.0],
});
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "preprocessing.specialized.fck_static";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_int("kernel_size", 5)?;
params.set_double_array("alphas", &[0.0, 1.0])?;
params.set_double_array("sigmas", &[1.0, 2.0])?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper uniquely defines this n4m operator. It is an implementation-specific bank of fractional convolutional kernels; its generated kernel equation and fixed $\sigma=3$ are defined by `fck_kernel.h` and `fck_static.c`. The Grünwald-Letnikov weights are those of Lubich, C. (1986). Discretized fractional calculus. SIAM Journal on Mathematical Analysis 17(3), 704-719. [DOI](https://doi.org/10.1137/0517050). On NIR spectra: Schmitt, J. M. (1998). Fractional derivative analysis of diffuse reflectance spectra. Applied Spectroscopy 52(6), 840-846. [DOI](https://doi.org/10.1366/0003702981944580).

### Mathematical principle

At construction, one length-`kernel_size` kernel is generated for every Cartesian pair of fractional order `alpha` and scale. Each row is convolved with all kernels, and the bands are concatenated into `n_kernels * n_features` outputs. With `kernel="grunwald_letnikov"`, the weight of the channel $k$ places before is $(-1)^k\binom{\alpha}{k}/h^\alpha$, where $h$ is the step between two channels (`sigmas`): the fractional derivative of order $\alpha$.

### Appropriate uses

Fixed multiscale, fractional-order feature expansion before a linear or sparse model.

### Limits and validation

Output dimensionality grows multiplicatively with the kernel bank. Edge clamping and the fixed kernel parameterization may not suit every wavelength grid; it is not a learned convolutional model. The Grünwald-Letnikov kernels need equally spaced channels and raise the noise as a finite difference does.

### Implementation

`n4m.transform.specialized.FCKStaticTransformer` calls `n4m_transform_fck_static_*`; kernel construction and convolution are in `preprocessing/specialized/fck_static.c`.

The ABI-2 implementation is the `n4m_transform_fck_static_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/specialized/fck_static.c; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/common/fck_kernel.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_grunwald_letnikov.py

## Qualification

The primary reference uses scipy.ndimage.convolve1d (fractional filter bank) (composed stock primitives).

Three binary64 input shapes, including single-channel spectra and spectra shorter than the kernel, with constants, ramps, an edge impulse and seeded random rows. Three kernel sizes and varied scales cover orders on both sides of the 0.1 switch and at the switch.
Complete transformed spectra with bands flattened in fractional-order-major, scale-minor order.

Absolute tolerance 2e-12 and relative tolerance 2e-11.
`bindings/python/tests/test_catalog_preprocessing_references.py:test_fck_static_spatial_kernel_bank`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)