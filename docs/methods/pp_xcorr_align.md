# `pp_xcorr_align` — Whole-spectrum cross-correlation alignment

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_xcorr_align_*`

## Description

Whole-spectrum integer shift chosen by maximum correlation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `reference` | `double_array` | `[]` | Spectrum defining the alignment target. An empty reference uses the calibration mean. |
| `max_shift` | `int` | `5` | Maximum searched displacement from the original channel positions. Minimum `0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_xcorr_align_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L15) · [`n4m_transform_xcorr_align_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L18) · [`n4m_transform_xcorr_align_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L19) · [`n4m_transform_xcorr_align_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L24) · [`n4m_transform_xcorr_align_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/alignment.h#L21). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CrossCorrelationAlignment(*, reference=(), max_shift=5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5475).

```python
from n4m.roles import CrossCorrelationAlignment

model = CrossCorrelationAlignment()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_xcorr_align(reference = c(), max_shift = 5L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1489).

```r
library(n4m)
spec <- n4m_xcorr_align()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.alignment.xcorr_align');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`CrossCorrelationAlignment.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5946).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CrossCorrelationAlignment();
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
let id = "preprocessing.alignment.xcorr_align";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical paper defines this bounded implementation. It applies the standard discrete cross-correlation lag estimator; the source defines padding and tie behaviour.

### Mathematical principle

For each row, every integer lag in `[-max_shift,max_shift]` is evaluated by the centered dot product with the fitted reference. The best lag is applied to the whole spectrum using edge-replicated samples.

### Appropriate uses

Correcting one global channel offset per spectrum before comparison or calibration.

### Limits and validation

It cannot model local stretching, and amplitude/shape changes can move the correlation maximum. Edge replication affects shifted ends; weak or periodic spectra can have ambiguous lags.

### Implementation

`n4m.transform.alignment.CrossCorrelationAlignment` wraps `n4m_transform_xcorr_align_*`; reference fitting and lag search are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_xcorr_align_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp#L798-L900

## Qualification

The primary reference uses scipy.signal.correlate (composed stock primitives).

One-bin translation with a unique correlation maximum.
Exact aligned reference spectrum.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_catalog_linear_profiles.py:test_xcorr_realigns_unique_one_bin_shift`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)