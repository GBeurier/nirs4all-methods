# `pp_weighted_snv` — Weighted standard normal variate

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_weighted_snv_*`

## Description

Weighted standard normal variate normalization.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `weights` | `double_array` | `[]` | Nonnegative wavelength weights for estimating the spectral mean and variance. |
| `ddof` | `int` | `0` | Degrees of freedom adjustment applied to the within-spectrum variance. Minimum `0`. |
| `eps` | `double` | `1e-12` | Small positive floor guarding correction in near-degenerate spectra or windows. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_weighted_snv_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L171) · [`n4m_transform_weighted_snv_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L174) · [`n4m_transform_weighted_snv_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L175) · [`n4m_transform_weighted_snv_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L180) · [`n4m_transform_weighted_snv_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L177). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WeightedSNV(*, weights=(), ddof=0, eps=1e-12)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6994).

```python
from n4m.roles import WeightedSNV

model = WeightedSNV()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_weighted_snv(weights = c(), ddof = 0L, eps = 1e-12)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1797).

```r
library(n4m)
spec <- n4m_weighted_snv(weights = channel_weights)
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply a positive weight for each channel.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.weighted_snv');
step.params = struct('weights', channel_weights);
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply a positive weight for each channel.

**JavaScript / WASM (source-verified):** [`WeightedSNV.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7619).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WeightedSNV();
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
let id = "preprocessing.scatter.weighted_snv";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical paper defines this exact weighted estimator. It generalizes the SNV transform of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201.

### Mathematical principle

Fit validates and normalizes supplied nonnegative wavelength weights, or uses uniform weights. For every row it computes weighted mean and variance, applies the configured `ddof` correction, floors variance by `eps`, and standardizes all wavelengths with that weighted location and scale.

### Appropriate uses

Reducing scatter while making trusted or diagnostically useful wavelength regions dominate the normalization statistics.

### Limits and validation

Weights require scientific justification and can bias the whole row statistic toward a small band. Negative/zero-total weights are invalid, and normalization can remove absolute amplitude information.

### Implementation

`n4m.transform.scatter.WeightedSNV` uses `n4m_transform_weighted_snv_*`; normalized weights and weighted moments are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_weighted_snv_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp#L526-L635

## Qualification

No published implementation verified. nirapi weighted_SNV and MBA-GUI VSN use different weighted moments. A closed-form unequal-weight witness covers the native formula.

- Secondary: prospectr::standardNormalVariate 0.2.8 (`equivalent-on-domain`). Parameter subdomain: uniform weights and ddof=1, rows with variance above eps. The weighted moments reduce to the row mean and the n-1 sample variance. Unequal weights are outside.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)