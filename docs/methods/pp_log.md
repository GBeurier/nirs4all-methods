# `pp_log` — Element-wise logarithmic transform

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_log_transform_*`

## Description

Element-wise logarithm with optional fit-time auto-offset.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `base` | `double` | `0.0` | Logarithm base, with zero selecting the natural logarithm. Minimum `0.0`. |
| `offset` | `double` | `0.0` | Constant added to all intensities before taking the logarithm. |
| `auto_offset` | `bool` | `true` | If the minimum after the supplied offset is nonpositive, increase the offset so the shifted calibration minimum is `min_value`. |
| `min_value` | `double` | `1e-08` | Positive replacement for nonpositive log arguments after applying the offset. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_log_transform_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L59) · [`n4m_transform_log_transform_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L62) · [`n4m_transform_log_transform_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L49) · [`n4m_transform_log_transform_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L65) · [`n4m_transform_log_transform_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scaling.h#L67). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LogTransform(*, base=0, offset=0, auto_offset=True, min_value=1e-08)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6569).

```python
from n4m.roles import LogTransform

model = LogTransform()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_log_transform(base = 0.0, offset = 0.0, auto_offset = TRUE, min_value = 1e-08)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1703).

```r
library(n4m)
spec <- n4m_log_transform()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scaling.log_transform');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`LogTransform.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7123).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.LogTransform();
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
let id = "preprocessing.scaling.log_transform";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical paper: this is the mathematical logarithm with an implementation-defined offset policy.

### Mathematical principle

Transform evaluates $\log_b(x+c)$, using the natural logarithm when `base=0`. With `auto_offset`, fit chooses an offset that moves the training minimum to at least `min_value`; the same offset is reused on later data.

### Appropriate uses

Compressing right-skewed positive intensities or expressing multiplicative changes on an additive scale.

### Limits and validation

Nonpositive shifted values are invalid. A data-derived offset changes interpretation and must be fit without leakage; logs are not interchangeable with physical absorbance unless the correct sign and base are used.

### Implementation

`n4m.transform.scaling.LogTransform` uses `n4m_transform_log_transform_*`; offset fitting and base conversion are in `preprocessing/scaling/log_transform.c`.

The ABI-2 implementation is the `n4m_transform_log_transform_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/log_transform.c

## Qualification

The primary reference uses numpy.log (fitted offset) (composed stock primitives).

- Secondary: Octave log 10.3.0 (`equivalent-on-domain`). Positive intensities with zero offset and natural logarithms.

- Secondary: base::log 4.3.3 (`equivalent-on-domain`). Positive intensities with zero offset and natural logarithms.

- Secondary: ml-matrix Matrix.log 6.15.1 (`equivalent-on-domain`). Positive intensities with zero offset and natural logarithms.

Calibration minimum −2 and floor 0.5 yield shift 2.5 before transforming held-out entries.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_log_transform_learns_one_offset_and_guards_held_out_values`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)