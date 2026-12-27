# `row_l2_normalize` — n4m.transform.scaling.row_l2_normalize

_Namespace_: **`n4m.transform.scaling`** · _Fully-qualified_: `n4m.transform.scaling.row_l2_normalize` · _Catalog id_: `preprocessing.scaling.row_l2_normalize`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`RowL2Normalize()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6613).

```python
from n4m.roles import RowL2Normalize

model = RowL2Normalize()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_row_l2_normalize()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1715).

```r
library(n4m)
spec <- n4m_row_l2_normalize()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scaling.row_l2_normalize');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`RowL2Normalize.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7179).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RowL2Normalize();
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
let id = "preprocessing.scaling.row_l2_normalize";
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

No single canonical paper is asserted for this elementary Euclidean normalization. The implementation-specific finite-input, zero-row and portable-width-state contract is defined by the native source and analytic contract tests linked below.

### Mathematical principle

For each row x, return x/sqrt(sum_j x_j^2) when the row is nonzero; preserve a zero row unchanged. Compute s=max_j abs(x_j), then u_j=x_j/s and return u_j/sqrt(sum_j u_j^2). The scaled calculation avoids forming an overflowing or underflowing unscaled squared norm. Every row is independent of other batch rows and of the rows used for fitting.

### Appropriate uses

Normalizing finite spectra to unit Euclidean length before similarity comparisons or native role pipelines when absolute spectral magnitude should be removed.

### Limits and validation

Only L2 normalization is supported; there are no order, L1 or axis parameters. Fit and transform refuse NaN and infinity rather than imputing or propagating them. Zero rows stay zero and have no unit direction. Fit retains input width only and transform requires that width; empty dimensions follow the shared native estimator boundary. Large and small finite rows require scaled arithmetic rather than naive sum-of-squares.

### Implementation

The native preprocessing.scaling.row_l2_normalize transformer is exposed as RowL2Normalize through generated Python and JS adapters and as n4m_row_l2_normalize in R. Its kernel accepts explicit input and output strides. The shared n4m_estimator_* lifecycle and WTD1 width state supply fit, transform and N4ME replay without new C symbols. Available since project 1.3.16; ABI 2.22.0 is unchanged. Existing Normalize remains a distinct column-wise operation.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/row_l2_normalize.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_estimator.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_row_l2_normalize.mjs

## Catalog note

Row-wise Euclidean normalization through the shared n4m_estimator_* role API, available since project 1.3.16 with ABI 2.22.0 unchanged. No parameters or dedicated C exports. Fit records input width only; each nonzero row is divided by its own L2 norm using scaled arithmetic. Zero rows are unchanged. Fit and transform refuse NaN and infinity. Distinct from the existing column-wise Normalize; no host numerical fallback.


_See also_: [methods index](index.md).