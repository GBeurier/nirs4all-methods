# `linear_ridge_grid` — n4m.ensemble.linear_ridge_grid

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.linear_ridge_grid` · _Catalog id_: `aom_pop.linear_ridge_grid`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`LinearRidgeGrid()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L917).

```python
from n4m.roles import LinearRidgeGrid

result = LinearRidgeGrid().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_linear_ridge_grid()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L657).

```r
library(n4m)
spec <- n4m_linear_ridge_grid()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('aom_pop.linear_ridge_grid', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`LinearRidgeGrid.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L883).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.LinearRidgeGrid().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "aom_pop.linear_ridge_grid";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let alphas = result.double_matrix("alphas")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

Original Methods Linear Ridge Stack penalty grid. https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py

### Mathematical principle

Sum the population variances of the raw training columns (1 when all columns are constant), and multiply it by 50 logarithmically spaced values from `1e-6` to `1e6`.

### Appropriate uses

Construct a fold-local grid for the prescribed raw or out-of-fold training rows.

### Limits and validation

The caller supplies the training partition. The grid depends on the units and scales of its features, and the procedure refuses nonfinite input.

### Implementation

Generic role `aom_pop.linear_ridge_grid` through `n4m_procedure_run` and the public procedure bindings.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_calibration.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp

## Qualification

The primary reference uses NumPy population variance and logspace (composed stock primitives).

## Catalog note

Fit-scope preparation on raw feature rows or aligned meta OOF rows, with O(p) workspace. Caller declares the training cohort.


_See also_: [methods index](index.md).