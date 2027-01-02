# `snv` — n4m.metrics.preflight.snv

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.snv` · _Catalog id_: `diagnostics.preflight_snv`

## API surface

**C ABI:** [`n4m_preflight_snv_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L371). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PreflightSNV()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3453).

```python
from n4m.roles import PreflightSNV

result = PreflightSNV().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_preflight_snv()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1137).

```r
library(n4m)
spec <- n4m_preflight_snv()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.preflight_snv', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`PreflightSNV.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3628).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PreflightSNV().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.preflight_snv";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let snv = result.double_matrix("snv")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

This operation has no declared tuning parameters.

## Explanations

### Bibliographic source

Barnes, Dhanoa and Lister (1989), Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra. https://doi.org/10.1366/0003702894202201.

### Mathematical principle

Center each spectrum and divide by its population standard deviation. The variance divisor is the number of channels $p$. Implementations using the sample standard deviation divide by $p-1$. By default each row yields a normalized spectrum and a rounding error bound. With consecutive group codes starting at zero, the procedure averages normalized spectra within each group and returns one bound per group. For a nonconstant spectrum $x$ of width $p$, use $z_j=(x_j-\bar x)/\sqrt{\sum_i(x_i-\bar x)^2/p}$.

### Appropriate uses

Compare spectral shapes across repeated scans with different baselines and amplitudes.

### Limits and validation

Absolute intensity information is lost. Inspect near-constant rows and the reported error bounds before comparing groups.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Reduce additive and multiplicative scatter before comparing replicate spectra.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

The primary reference uses scipy.stats.zscore (composed stock primitives).

## Catalog note

Generic procedure for n4m_preflight_snv_compute.


_See also_: [methods index](index.md).