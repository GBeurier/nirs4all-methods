# `pp_area` — Area normalization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_area_normalization_*`

## Description

Per-row area normalisation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `method` | `enum` | `"sum"` | Define spectral area by a signed sum, absolute intensities or trapezoidal integration. Values are `sum`, `abs_sum`, `trapz`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_area_normalization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L65) · [`n4m_transform_area_normalization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L67) · [`n4m_transform_area_normalization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L68). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AreaNormalization(*, method='sum')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6486).

```python
from n4m.roles import AreaNormalization

model = AreaNormalization()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_area_normalization(method = "sum")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1707).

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

**JavaScript / WASM (source-verified):** [`AreaNormalization.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7126).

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

Each spectrum $x_i$ is divided by a scalar area $a_i$: the signed sum, the sum of absolute values, or the unit-spacing trapezoidal integral. The implementation uses $a_i=1$ when $|a_i|<10^{-10}$ to avoid division by a near-zero area.

### Appropriate uses

Comparing spectra on a common integrated-intensity scale when total signal varies but relative band shape is meaningful.

### Limits and validation

Signed sums can cancel and all modes couple every wavelength to one scalar. Normalization removes absolute concentration or path-length information.

### Implementation

`n4m.transform.scatter.AreaNormalization` uses `n4m_transform_area_normalization_*`; `area_normalization.c` implements all three row-wise denominators.

The ABI-2 implementation is the `n4m_transform_area_normalization_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/area_normalization.c

## Qualification

Primary reference: mdatools::prep.norm 0.16.0.
Signed-sum and absolute-sum profiles with finite nonzero denominators above the native area floor.

[Package source or manual](https://github.com/cran/mdatools/blob/0.16.0/R/prep.R)

method=sum maps to type=sum; method=abs_sum maps to type=area. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.08167e-17 and relative 5.95377e-16.

- Secondary: ml-spectra-processing xNormed 14.35.1 (`equivalent-on-domain`). Normalize each positive spectrum to unit sum.

- Secondary: Octave sum 10.3.0 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: base::rowSums 4.3.3 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

- Secondary: numpy sum 2.4.6 (`equivalent-on-domain`). Positive spectra on a uniform grid, row-wise operation.

Three designs and both sum modes on the nondegenerate campaign query rows.
Entire normalized spectra.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 2.08167e-17 and relative 5.95377e-16.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)