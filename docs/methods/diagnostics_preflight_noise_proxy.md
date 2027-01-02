# `noise_proxy` — n4m.metrics.preflight.noise_proxy

_Namespace_: **`n4m.metrics.preflight`** · _Fully-qualified_: `n4m.metrics.preflight.noise_proxy` · _Catalog id_: `diagnostics.preflight_noise_proxy`

## API surface

**C ABI:** [`n4m_preflight_noise_proxy_compute`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L349). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PreflightNoiseProxy(*, valid_mask=(), window_length=None, polyorder=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3396).

```python
from n4m.roles import PreflightNoiseProxy

result = PreflightNoiseProxy(window_length=7, polyorder=2).run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_preflight_noise_proxy(valid_mask = c(), window_length = NULL, polyorder = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1119).

```r
library(n4m)
spec <- n4m_preflight_noise_proxy(window_length = 5, polyorder = 2)
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct('window_length', 5, 'polyorder', 2);
result = n4m.procedure('diagnostics.preflight_noise_proxy', X, params);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`PreflightNoiseProxy.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3556).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PreflightNoiseProxy({ window_length: 7, polyorder: 2 }).run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.preflight_noise_proxy";
let inputs = FitInputs::new(x);
let mut params = Params::new(&ctx, id)?;
params.set_int("window_length", 7)?;
params.set_int("polyorder", 2)?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let band_noise = result.double_matrix("band_noise")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `valid_mask` | `int_array` | `[]` | Cell indicators defining which windows contain usable values. Minimum `0`. Maximum `1`. |
| `window_length` | `int` (required) | `—` | Odd number of bands in each local smoothing window. Minimum `3`. Maximum `1001`. |
| `polyorder` | `int` (required) | `—` | Degree of the polynomial used to smooth each window. Minimum `0`. Maximum `10`. |

## Explanations

### Bibliographic source

Savitzky and Golay (1964), Smoothing and Differentiation of Data by Simplified Least Squares Procedures. https://doi.org/10.1021/ac60214a047

### Mathematical principle

Subtract a local polynomial smooth and normalize the residual root mean square by the gain of the residual filter. With smoothing weights $w$ and center impulse $e$, the noise gain is $\lVert e-w\rVert_2$. Only complete windows contribute.

### Appropriate uses

Compare instrument noise on equally spaced spectral bands where the signal is locally smooth.

### Limits and validation

The gain correction assumes independent noise across channels. Smoothing or positive correlation can lower the estimate. Sharp spectral peaks also produce large residuals. Band counts distinguish missing estimates at the edges from low noise.

### Implementation

The generic procedure calls the same native kernel as the dedicated Preflight operation. Estimate high-frequency residual variation at each usable wavelength.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

## Qualification

The primary reference uses scipy.signal.savgol_coeffs + numpy.linalg.norm (composed stock primitives).
Pooled noise and gain for the seven-point quadratic Savitzky–Golay residual.

## Catalog note

Generic procedure for n4m_preflight_noise_proxy_compute.


_See also_: [methods index](index.md).