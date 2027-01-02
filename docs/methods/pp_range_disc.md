# `pp_range_disc` — Fixed-edge range discretization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_range_discretizer_*`

## Description

Assign continuous spectral or reference values to explicit numeric intervals.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `edges` | `double_array` (required) | `—` | Increasing boundaries. A value equal to a boundary goes to the upper interval. |

## API and bindings

**C ABI:** [`n4m_transform_range_discretizer_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L73) · [`n4m_transform_range_discretizer_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L76) · [`n4m_transform_range_discretizer_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L77). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RangeDiscretizer(*, edges=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6720).

```python
from n4m.roles import RangeDiscretizer

model = RangeDiscretizer(edges=[0.25, 0.5, 0.75])
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_range_discretizer(edges = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1717).

```r
library(n4m)
spec <- n4m_range_discretizer(edges = c(0, 0.5, 1))
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.resampling.range_discretizer');
step.params = struct('edges', [0 0.5 1]);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`RangeDiscretizer.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7204).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RangeDiscretizer({ edges: [0.25, 0.5, 0.75] });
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
let id = "preprocessing.resampling.range_discretizer";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("edges", &[0.25, 0.5, 0.75])?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: this is scalar quantization against user-supplied ordered edges, equivalent in concept to `numpy.digitize`: https://numpy.org/doc/stable/reference/generated/numpy.digitize.html.

### Mathematical principle

Every value is replaced by the integer index of the interval delimited by the stored monotonic numeric edges. Unlike k-bin discretization, no distribution statistics are learned from $X$.

### Appropriate uses

Applying domain-defined concentration or intensity bands consistently across datasets.

### Limits and validation

A value equal to an edge enters the upper interval. All columns use the same edges and lose within-bin variation.

### Implementation

Count the edges less than or equal to each input. A value below every edge has index zero.

### Sources and provenance

https://numpy.org/doc/stable/reference/generated/numpy.digitize.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/range_discretizer.c

## Qualification

Comparison with [numpy.digitize 1.26.4](https://numpy.org/doc/1.26/reference/generated/numpy.digitize.html).

Exact edges and adjacent representable values on three fixture widths.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)