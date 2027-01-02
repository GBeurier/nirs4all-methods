# `linear_stack_compress` — n4m.ensemble.linear_stack_compress

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.linear_stack_compress` · _Catalog id_: `aom_pop.linear_stack_compress`

## API surface

**C ABI:** [`n4m_ensemble_linear_stack_compress`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L162). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LinearStackCompress(*, base_intercepts=None, meta_weights=None, meta_intercept=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L924).

```python
from n4m.roles import LinearStackCompress

result = LinearStackCompress(
    base_intercepts=base_intercepts,
    meta_weights=meta_weights,
    meta_intercept=meta_intercept,
).run(coefficients)
```

Use the base coefficient columns and intercepts, then the fitted meta weights and intercept.

**R (source-verified):** [`n4m_linear_stack_compress(base_intercepts = NULL, meta_weights = NULL, meta_intercept = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L681).

```r
library(n4m)
spec <- n4m_linear_stack_compress(
  base_intercepts = base_intercepts,
  meta_weights = meta_weights,
  meta_intercept = meta_intercept
)
result <- n4m_run(spec, base_coefficients)
```

For one target, supply features by base outputs, one intercept and weight per base output and the final intercept.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct( ...
    'base_intercepts', base_intercepts, ...
    'meta_weights', meta_weights, ...
    'meta_intercept', meta_intercept);
result = n4m.procedure('aom_pop.linear_stack_compress', base_coefficients, params);
```

For one target, supply features by base outputs, one intercept and weight per base output and the final intercept.

**JavaScript / WASM (source-verified):** [`LinearStackCompress.run(coefficients)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L907).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.LinearStackCompress({
  base_intercepts,
  meta_weights,
  meta_intercept,
}).run(coefficients);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use the base coefficient columns and intercepts, then the fitted meta weights and intercept.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "aom_pop.linear_stack_compress";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("base_intercepts", &base_intercepts)?;
params.set_double_array("meta_weights", &meta_weights)?;
params.set_double_array("meta_intercept", &meta_intercept)?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let coefficients = result.double_matrix("coefficients")?;
let intercept = result.double_matrix("intercept")?;
```

Represent matrices with n4m::MatrixRef. x contains the fitted base coefficients. Supply the base intercepts, meta weights and meta intercept.

**Python function:** [`compress_linear_stack(base_coefficients, base_intercepts, meta_weights, meta_intercept)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py#L39). Import it with `from n4m.ensemble import compress_linear_stack`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `base_intercepts` | `double_array` (required) | `—` | Intercepts from the fitted base calibrations, aligned with the columns of the base coefficient matrix. |
| `meta_weights` | `double_array` (required) | `—` | Coefficients applied to the base predictions by the fitted linear meta-model. |
| `meta_intercept` | `double_array` (required) | `—` | Additive intercept of the fitted linear meta-model. |

## Explanations

### Bibliographic source

Affine composition of linear predictors. See https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h.

### Mathematical principle

Given base coefficient columns B, base intercepts b, meta weights w, and a meta intercept c, compute the deployment predictor with coefficients B w and intercept b w + c, preserving every output column without refitting.

If the base predictions are $xB+b^\top$ for input row $x$, base coefficients $B$ and intercept vector $b$, and the meta-model has weight vector $w$ and intercept $c$, the combined coefficients are $Bw$ and the intercept is $b^\top w+c$.

### Appropriate uses

Collapse a fitted affine stack into one linear calibration with an intercept.

Collapsing an already fitted fully affine stack into one portable coefficient matrix and intercept vector for lower-cost replay.

Every preprocessing and base predictor must already be affine in the supplied input coordinates. The operation performs no fitting, validation, or leakage check and cannot compress nonlinear or sample-adaptive transformations.

### Limits and validation

Every preprocessing and base predictor must already be affine in the supplied input coordinates. The operation performs no fitting, validation, or leakage check and cannot compress nonlinear or sample-adaptive transformations.

### Implementation

`n4m.ensemble.compress_linear_stack`; C ABI `n4m_ensemble_linear_stack_compress`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/linear_stack.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_linear_stack.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py

## Qualification

Comparison with NumPy affine matrix product.

## Catalog note

The composed predictor supports multiple outputs. All component models must be affine.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_calibration_contract.py`


_See also_: [methods index](index.md).