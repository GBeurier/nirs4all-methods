# `pp_crop` — Wavelength-column cropping

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_crop_*`

## Description

Retain a contiguous set of measured channels for calibration or inspection.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `start` | `int` | `0` | Inclusive lower index. Add the width to each negative bound, then clamp both bounds to the interval from zero to the width. Empty slices fail. |
| `end` | `int` | `2147483647` | Exclusive upper index. Omit it to keep the last channel. In the five role APIs, −1 excludes that channel. The low-level C create function retains its historical −1 sentinel. |

## API and bindings

**C ABI:** [`n4m_transform_crop_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L35) · [`n4m_transform_crop_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L37) · [`n4m_transform_crop_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L38) · [`n4m_transform_crop_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CropTransformer(*, start=0, end=2147483647)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6828).

```python
from n4m.roles import CropTransformer

model = CropTransformer()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_crop(start = 0L, end = 2147483647L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1737).

```r
library(n4m)
spec <- n4m_crop()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.resampling.crop');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`CropTransformer.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7287).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CropTransformer();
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
let id = "preprocessing.resampling.crop";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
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

The upper endpoint is excluded. Negative positions count from the end. Empty slices fail.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/crop.c

## Qualification

Comparison with [numpy.ndarray.__getitem__ 1.26.4](https://numpy.org/doc/1.26/user/basics.indexing.html).

Three starts and endpoints, including oversized and omitted endpoints, on three widths.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)