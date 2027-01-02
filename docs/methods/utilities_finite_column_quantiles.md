# `finite_column_quantiles` — n4m.utilities.finite_column_quantiles

_Namespace_: **`n4m.utilities`** · _Fully-qualified_: `n4m.utilities.finite_column_quantiles` · _Catalog id_: `utilities.finite_column_quantiles`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`FiniteColumnQuantiles(*, probabilities=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10234).

```python
from n4m.roles import FiniteColumnQuantiles

result = FiniteColumnQuantiles(probabilities=[0.25, 0.5, 0.75]).run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_finite_column_quantiles(probabilities = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2233).

```r
library(n4m)
spec <- n4m_finite_column_quantiles(probabilities = c(0.5))
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('probabilities', [0.5]);
result = n4m.procedure('utilities.finite_column_quantiles', X, params);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`FiniteColumnQuantiles.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10436).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.FiniteColumnQuantiles({ probabilities: [0.25, 0.5, 0.75] }).run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "utilities.finite_column_quantiles";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_double_array("probabilities", &[0.25, 0.5, 0.75])?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let quantiles = result.double_matrix("quantiles")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `probabilities` | `double_array` (required) | `—` | Quantile probabilities requested independently for each wavelength. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

The primary comparison uses NumPy 1.26.4 nanquantile(method='linear') on columns where NaN is the only nonfinite value. On two 40-row designs the counts agree exactly and the maximum absolute quantile error is 1.39e-17. See https://numpy.org/doc/1.26/reference/generated/numpy.nanquantile.html.

### Mathematical principle

For each column of X, collect and sort only finite observations. With n finite values sorted as v[0], ..., v[n-1], compute h=(n-1)*p, i=floor(h) and f=h-i for each requested probability p. Return v[i]+f*(v[i+1]-v[i]) when interpolation is needed; exact nodes use v[i] directly. Probabilities zero and one return the minimum and maximum, respectively, and a singleton returns its sole finite value for every p. Preserve caller probability order and duplicates. A column with no finite values returns NaN for every p.

### Appropriate uses

Computing descriptive per-channel summaries of incomplete numerical matrices while reporting the finite sample count for each channel. If summaries inform a learned threshold or preprocessing choice, callers must restrict their inputs to the appropriate training scope.

### Limits and validation

X must be an F64 matrix with positive row and column counts. The required probabilities parameter is a non-empty double array of finite values in [0,1]; the Python constructor's None default does not supply probabilities. NaN and both infinities in X are excluded rather than imputed, so columns may summarize different populations. No weighting, fitted state, uncertainty interval or statistical coverage guarantee is provided. The public C test covers signed infinities, empty columns and endpoint interpolation separately.

### Implementation

The registered utilities.finite_column_quantiles procedure calls run_finite_column_quantiles in cpp/src/core/estimator/procedures.cpp through the shared n4m_procedure_run ABI in cpp/include/n4m/estimator.h. It reads X using explicit row and column strides and returns quantiles as an F64 matrix of shape (number of probabilities, number of columns), plus finite_counts as an int64 vector with one entry per column. Python exposes n4m.roles.FiniteColumnQuantiles(probabilities=...).run(X) through the generic native procedure transport without recomputing quantiles.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/utilities.finite_column_quantiles.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_finite_column_quantiles.c

## Catalog note

Per-column type-7 quantiles of finite X entries only. Required non-empty probabilities in [0,1], in caller order. Outputs: quantiles (probabilities x columns, F64), finite_counts (one int64 per column). Empty finite columns return NaN and count zero. No fitted state or imputation.


_See also_: [methods index](index.md).