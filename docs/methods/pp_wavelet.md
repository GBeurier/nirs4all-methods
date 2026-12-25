# `pp_wavelet` — Single-level discrete wavelet coefficient transform

_Group_: **Augmentation** · _C ABI_: `n4m_transform_wavelet_*`

## Description

Single-level DWT coefficient transform.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `family` | `enum` | `"haar"` | Filter family. The db2 filter is the four-tap Daubechies wavelet with two vanishing moments. Values are `haar`, `db4`, `sym4`, `coif1`, `db2`. |
| `mode` | `enum` | `"periodization"` | Boundary extension. Reflect mirrors about the endpoint sample while symmetric repeats it. Values are `periodization`, `symmetric`, `zero`, `reflect`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_wavelet_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L48) · [`n4m_transform_wavelet_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L51) · [`n4m_transform_wavelet_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L52) · [`n4m_transform_wavelet_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L55). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Wavelet(*, family='haar', mode='periodization')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7238).

```python
from n4m.roles import Wavelet

model = Wavelet()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wavelet(family = "haar", mode = "periodization")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1875).

```r
library(n4m)
spec <- n4m_wavelet()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.wavelets.wavelet');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`Wavelet.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7977).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Wavelet();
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
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.wavelets.wavelet";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Mallat (1989), *A theory for multiresolution signal decomposition: the wavelet representation*, IEEE TPAMI 11, 674–693, https://doi.org/10.1109/34.192463.

### Mathematical principle

A one-level analysis filter bank convolves each spectrum with the selected wavelet's low-pass and high-pass filters and downsamples by two. Approximation coefficients are concatenated with detail coefficients; the configured extension mode determines edge samples.

### Appropriate uses

Separating coarse spectral shape from fine-scale detail or supplying wavelet-domain features to a model.

### Limits and validation

The coefficients are shift-sensitive and their length/order depend on wavelet family, boundary mode, and input width. They are not on the original wavelength grid.

### Implementation

`n4m.transform.wavelet.Wavelet` wraps `n4m_transform_wavelet_*`; orchestration is in `preprocessing/wavelets/wavelet.c` and shared filters are in `wavelet_kernels.c`.

The ABI-2 implementation is the `n4m_transform_wavelet_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1109/34.192463; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet.c; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/common/wavelet_kernels.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)