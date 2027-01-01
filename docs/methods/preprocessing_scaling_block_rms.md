# `block_rms` — n4m.transform.scaling.block_rms

_Namespace_: **`n4m.transform.scaling`** · _Fully-qualified_: `n4m.transform.scaling.block_rms` · _Catalog id_: `preprocessing.scaling.block_rms`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`BlockRms()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6673).

```python
from n4m.roles import BlockRms

model = BlockRms()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_block_rms()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1713).

```r
library(n4m)
spec <- n4m_block_rms()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scaling.block_rms');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`BlockRms.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7194).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BlockRms();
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
let id = "preprocessing.scaling.block_rms";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

The divisor is implementation-specific. Divide the Frobenius norm of the calibration matrix by the square root of the number of rows.

### Mathematical principle

Use one scale for the entire block. It is the root mean square of the row lengths, $\sqrt p$ times the root mean square of the individual values for $p$ columns. Divide every row by that scale without centring. An all-zero block uses scale 1.

### Appropriate uses

Balancing source magnitudes before early feature fusion or a multiblock model when a single training-fitted scale per source is intended. Apply it after explicitly chosen source preprocessing and inside each training scope; holdout rows never contribute to the fitted scalar.

### Limits and validation

Use finite data. The fit fails if the scale is too large to represent. Subsequent column standardization can cancel this scaling.

### Implementation

A scaled sum of squares avoids squaring large intensities directly.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/block_rms_adapter.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/preprocessing.scaling.block_rms.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

Comparison with numpy.linalg.norm (block RMS).


_See also_: [methods index](index.md).