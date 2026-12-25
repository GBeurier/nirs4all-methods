# `pp_crop` — Wavelength-column cropping

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_crop_*`

## Description

Slice wavelength columns in the half-open interval ``[start, end)``.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `start` | `int` (required) | `—` | Initial channel boundary of the retained wavelength interval. Minimum `0`. |
| `end` | `int` (required) | `—` | Upper channel boundary of the retained grid interval. Minimum `-1`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_crop_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L35) · [`n4m_transform_crop_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L37) · [`n4m_transform_crop_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L38) · [`n4m_transform_crop_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CropTransformer(*, start=None, end=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6226).

```python
from n4m.roles import CropTransformer

model = CropTransformer(start=2, end=10)
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_crop(start = NULL, end = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1635).

```r
library(n4m)
spec <- n4m_crop(start = 1, end = 10)
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.resampling.crop');
step.params = struct('start', 1, 'end', 10);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`CropTransformer.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6773).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CropTransformer({ start: 2, end: 10 });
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
let id = "preprocessing.resampling.crop";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_int("start", 2)?;
params.set_int("end", 10)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: cropping is an indexing operation, defined here by Python's half-open slice convention `[start, end)`.

### Mathematical principle

For every row the transform copies columns $j$ satisfying $\mathrm{start}\le j<\mathrm{end}$. It changes feature count without interpolation or wavelength-aware lookup.

### Appropriate uses

Restricting a model to a known spectral region or removing detector edge bands.

### Limits and validation

Indices are positions, not physical wavelengths; grids must already be consistent. Cropping can discard predictive bands and changes downstream feature alignment.

### Implementation

`n4m.transform.resampling.CropTransformer` wraps `n4m_transform_crop_*`; the copy and bounds checks are in `preprocessing/resampling/crop.c`.

The ABI-2 implementation is the `n4m_transform_crop_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/crop.c

## Qualification

Primary reference: numpy.ndarray.__getitem__ 1.26.4.
Three starts and endpoints, including oversized and omitted endpoints, on three widths.

[Package source or manual](https://numpy.org/doc/1.26/user/basics.indexing.html)

Half-open column slice; end=-1 maps to an omitted endpoint. 9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.

Three starts and endpoints, including oversized and omitted endpoints, on three widths.
Entire output matrix.

9/9 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)