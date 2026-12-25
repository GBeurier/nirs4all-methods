# `pp_resample` — Fixed-length normalized-axis resampling

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_resample_transformer_*`

## Description

Resize spectra to a fixed column count.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `num_samples` | `int` (required) | `—` | Number of samples on the normalized output grid. Minimum `-1`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_resample_transformer_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L46) · [`n4m_transform_resample_transformer_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L48) · [`n4m_transform_resample_transformer_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L49) · [`n4m_transform_resample_transformer_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L51). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ResampleTransformer(*, num_samples=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6424).

```python
from n4m.roles import ResampleTransformer

model = ResampleTransformer(num_samples=8)
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_resample_transformer(num_samples = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1669).

```r
library(n4m)
spec <- n4m_resample_transformer(num_samples = 10)
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.resampling.resample_transformer');
step.params = struct('num_samples', 10);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`ResampleTransformer.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6954).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ResampleTransformer({ num_samples: 8 });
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
let id = "preprocessing.resampling.resample_transformer";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_int("num_samples", 8)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No unique canonical paper: this is piecewise-linear interpolation on normalized sample positions, matching SciPy `interp1d(kind='linear')`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html.

### Mathematical principle

For an input of width $p$ and requested width $q$, source and destination coordinates are `linspace(0,1,p)` and `linspace(0,1,q)`. Each row is linearly interpolated; equal width is an exact copy and `-1` is identity.

### Appropriate uses

Making variable-width or differently sampled spectra a common feature length when physical wavelength coordinates are unavailable.

### Limits and validation

Normalized positions assume matching endpoints and uniform semantic coverage. The operator ignores actual wavelengths and linear interpolation can smooth narrow bands.

### Implementation

`n4m.transform.resampling.ResampleTransformer` uses `n4m_transform_resample_transformer_*`; the linspace and interpolation arithmetic are in `resampling/resample_transformer.c`.

The ABI-2 implementation is the `n4m_transform_resample_transformer_*` lifecycle in libn4m.

### Sources and provenance

https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/resample_transformer.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)