# `moments` — n4m.lowlevel.moments.moments

_Namespace_: **`n4m.lowlevel.moments`** · _Fully-qualified_: `n4m.lowlevel.moments.moments` · _Catalog id_: `utilities.moments`

## API surface

**C ABI:** [`n4m_lowlevel_moments_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h#L13) · [`n4m_lowlevel_moments_subset_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h#L13) · [`n4m_lowlevel_moments_subtract`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h#L14). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Moments()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10269).

```python
from n4m.roles import Moments

result = Moments().run(X, y)
```

Use one sample per row. Put the corresponding measured responses in y.

**R (source-verified):** [`n4m_moments()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2245).

```r
library(n4m)
spec <- n4m_moments()
result <- n4m_run(spec, X, y = y)
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('utilities.moments', X, struct(), [], y);
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Moments.run(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10485).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.Moments().run(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "utilities.moments";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let cxx = result.double_matrix("cxx")?;
let cxy = result.double_matrix("cxy")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

**Python function:** [`moments(X, y, *, row_indices=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L800). Import it with `from n4m.lowlevel.moments import moments`. It has the parameters of this signature and not those of the table.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

No single canonical paper defines the ABI utility surface; it implements standard first- and second-moment sufficient statistics used by linear-model updates.

### Mathematical principle

Accumulate quantities such as sample count, feature sums, cross-products, and response cross-products so compatible linear fits can be computed or updated without retaining every original row.

### Appropriate uses

Auditable aggregation and replay of moment-compatible linear calibration calculations.

### Limits and validation

Subtracting held-out raw moments and then centring gives the training moments up to rounding. Large offsets can cause a loss of precision. Subtract the same fixed constant from each batch before accumulation. Combine batches only when the feature definitions and preprocessing agree.

### Implementation

`n4m.lowlevel.moments`; C ABI symbols in the `n4m_lowlevel_moments_*` family.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/lowlevel/moments.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h

## Qualification

The primary reference uses NumPy raw and centered cross-products (composed stock primitives).

Centered XX, XY and YY subtract the respective outer products of column sums divided by sample count. Raw moments add over disjoint subsets.

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_centered_moments_follow_raw_moments_and_raw_moments_are_additive`

## Catalog note

Return raw and centred sums of products of X and Y. Subtract held-out raw moments before centring. Large offsets can amplify rounding errors.

_Timing benchmark_: `benchmarks/cross_binding/bench_moment_sweep_timing.py`


_See also_: [methods index](index.md).