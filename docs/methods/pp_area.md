# `pp_area` — Area normalization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_area_normalization_*`

## Description

Reduce overall intensity variation by scaling a spectrum to its integrated signal.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `method` | `enum` | `"sum"` | Define spectral area by a signed sum, absolute intensities or trapezoidal integration. Values are `sum`, `abs_sum`, `trapz`. |

## API and bindings

**C ABI:** [`n4m_transform_area_normalization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L65) · [`n4m_transform_area_normalization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L67) · [`n4m_transform_area_normalization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L68). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AreaNormalization(*, method='sum')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7088).

```python
from n4m.roles import AreaNormalization

model = AreaNormalization()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_area_normalization(method = "sum")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1809).

```r
library(n4m)
spec <- n4m_area_normalization()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.area_normalization');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`AreaNormalization.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7640).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AreaNormalization();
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
let id = "preprocessing.scatter.area_normalization";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical paper: total-area normalization is a direct normalization rule. The exact sum, absolute-sum, and trapezoidal definitions are specified by the implementation source.

### Mathematical principle

For the signed sum or unit-spacing trapezoidal area $a$, leave the spectrum unchanged when $|a|\le 10^{-10}\sum_j|x_j|$. Otherwise divide by $a$. For the absolute sum, divide by $\sum_j|x_j|$ unless the row is zero.

### Appropriate uses

Comparing spectra on a common integrated-intensity scale when total signal varies but relative band shape is meaningful.

### Limits and validation

Signed sums can cancel and all modes couple every wavelength to one scalar. Normalization removes absolute concentration or path-length information.

### Implementation

The trapezoidal rule gives the two endpoints half weight. A one-channel spectrum has zero trapezoidal area.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/area_normalization.c

## Qualification

Comparison with [mdatools::prep.norm 0.16.0](https://github.com/cran/mdatools/blob/0.16.0/R/prep.R).

The comparison covered signed and absolute sums for rows without cancellation or zero denominators.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)