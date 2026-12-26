# `pp_haar` — Single-level Haar discrete wavelet transform

_Group_: **Augmentation** · _C ABI_: `n4m_transform_haar_*`

## Description

Single-level Haar DWT coefficient transform.

## Parameters

This operation has no declared tuning parameters.

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_haar_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L59) · [`n4m_transform_haar_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L60) · [`n4m_transform_haar_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L61) · [`n4m_transform_haar_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/wavelet.h#L63). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Haar()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7436).

```python
from n4m.roles import Haar

model = Haar()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_haar()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1899).

```r
library(n4m)
spec <- n4m_haar()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.wavelets.haar');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`Haar.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8132).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Haar();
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
let id = "preprocessing.wavelets.haar";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Haar (1910), *Zur Theorie der orthogonalen Funktionensysteme*, Mathematische Annalen 69, 331–371, https://doi.org/10.1007/BF01456326.

### Mathematical principle

Adjacent sample pairs are projected onto the Haar scaling and wavelet filters, producing approximation $(x_{2j}+x_{2j+1})/\sqrt2$ and detail $(x_{2j}-x_{2j+1})/\sqrt2$ coefficients under the configured endpoint convention.

### Appropriate uses

Compact separation of coarse spectral shape and one-channel-scale detail.

### Limits and validation

Haar is discontinuous and shift-sensitive; it can represent smooth bands less efficiently than longer wavelets. Odd-length boundary behaviour must be considered.

### Implementation

`n4m.transform.wavelet.Haar` wraps `n4m_transform_haar_*`; the single-level native transform is in `preprocessing/wavelets/haar.c`.

The ABI-2 implementation is the `n4m_transform_haar_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1007/BF01456326; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/haar.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)