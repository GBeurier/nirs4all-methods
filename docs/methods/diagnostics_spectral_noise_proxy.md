# `spectral_noise_proxy` — n4m.diagnostics.spectral_noise_proxy

_Namespace_: **`n4m.diagnostics`** · _Fully-qualified_: `n4m.diagnostics.spectral_noise_proxy` · _Catalog id_: `diagnostics.spectral_noise_proxy`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`SpectralNoiseProxy(*, valid_mask=())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3441).

```python
from n4m.roles import SpectralNoiseProxy

result = SpectralNoiseProxy().run(X)
```

Use one sample per row.

**R (source-verified):** [`n4m_spectral_noise_proxy(valid_mask = c())`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1139).

```r
library(n4m)
spec <- n4m_spectral_noise_proxy()
result <- n4m_run(spec, X)
```

Use one row per sample and one column per feature.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.spectral_noise_proxy', X);
```

Use one row per sample and one column per feature.

**JavaScript / WASM (source-verified):** [`SpectralNoiseProxy.run(X)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3663).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.SpectralNoiseProxy().run(X);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.spectral_noise_proxy";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let noise_sigma_values = result.double_matrix("noise_sigma_values")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `valid_mask` | `int_array` | `[]` | Eligibility mask marking values that contribute to spectral statistics. Minimum `0`. Maximum `1`. |

## Explanations

### Bibliographic source

A declared noise proxy under an approximately smooth signal, using normal-scaled MAD. SciPy documents the median absolute deviation definition used by the independent oracle: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html.

### Mathematical principle

For each row, median absolute deviation of index-space second differences is multiplied by 1.4826/sqrt(6). The sqrt(6) removes variance inflation for independent equal-variance white noise under differencing twice. Native summaries expose mean absolute amplitude, amplitude/noise and 20log10 of that positive finite ratio. Bandwise ratios divide each interior feature's absolute valid mean by its across-row second-difference MAD scale; native outputs retain their finite minimum, median and first minimum index.

### Appropriate uses

Describing high-frequency variation on an explicitly declared index-grid protocol and comparing that same protocol on identical populations and masks.

### Limits and validation

Smoothing and correlated noise can lower the estimate. In a test with a five-point filter the noise SD was 1.59 and the estimate was 0.63, about 2.5 times too low. Smooth signal structure, correlated/heteroscedastic noise and nonuniform physical sampling can invalidate an instrumental interpretation. This is not instrument SNR and is distinct from the existing SG residual/noise-gain estimator. Zero estimated noise does not create an infinite or arbitrarily large finite ratio.

### Implementation

One mask-aware native procedure with per-row sparse availability and native global median/noise ratio and bandwise summaries. Independent NumPy reductions validate normalization, dB, masks and bandwise aggregation; no MAD or percentile is recomputed by a binding.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

## Qualification

The primary reference uses NumPy second differences and Gaussian MAD normalization (composed stock primitives).

The row [0,0,-1,-2,-2] has second differences [-1,0,1] and noise estimate 1.4826/sqrt(6).

Exact discrete results and the declared floating-point budget.
`bindings/python/tests/test_s17b_analytic_witnesses.py:test_second_difference_noise_for_three_known_residuals`

## Catalog note

Versioned descriptive protocol with native global and bandwise aggregates and explicit availability; see docs/intrinsic_diagnostics_contract.v1.json.


_See also_: [methods index](index.md).