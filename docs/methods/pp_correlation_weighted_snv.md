# `correlation_weighted_snv` — n4m.transform.scatter.correlation_weighted_snv

_Namespace_: **`n4m.transform.scatter`** · _Fully-qualified_: `n4m.transform.scatter.correlation_weighted_snv` · _Catalog id_: `preprocessing.scatter.correlation_weighted_snv`

## API surface

**C ABI:** [`n4m_transform_vsn_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L185) · [`n4m_transform_vsn_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L186) · [`n4m_transform_vsn_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L187) · [`n4m_transform_vsn_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L192) · [`n4m_transform_vsn_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/scatter.h#L189). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CorrelationWeightedSNV(*, eps=1e-12)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6863).

```python
from n4m.roles import CorrelationWeightedSNV

model = CorrelationWeightedSNV()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_correlation_weighted_snv(eps = 1e-12)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1775).

```r
library(n4m)
spec <- n4m_correlation_weighted_snv()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.scatter.correlation_weighted_snv');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`CorrelationWeightedSNV.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7460).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CorrelationWeightedSNV();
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
let id = "preprocessing.scatter.correlation_weighted_snv";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `eps` | `double` | `1e-12` | Minimum raw weight and relative lower bound on standard deviation as a fraction of weighted root mean square intensity. Minimum `0.0`. |

## Explanations

### Bibliographic source

This is an original Methods weighting variant. The use of data-derived weights is motivated by Rabatel, G., Marini, F., Walczak, B. and Roger, J.-M. (2020). *VSN: Variable sorting for normalization*. Journal of Chemometrics 34(2), e3164. [DOI](https://doi.org/10.1002/cem.3164).

### Mathematical principle

Compute each wavelength's absolute Pearson correlation with the calibration spectra's row means, then floor and normalize the weights. Weighted SNV estimates the center and scale separately for each input spectrum.

For calibration row means $m_i$, take $v_j=\max(\epsilon,|\operatorname{corr}(X_{:j},m)|)$ and normalize $w_j=v_j/\sum_k v_k$. Use $\epsilon$ when either vector has centred sum of squares at most $10^{-24}$ times its uncentred sum of squares. For each new row set $\mu=\sum_j w_jx_j$, $v=\sum_j w_j(x_j-\mu)^2$ and $q=\sum_j w_jx_j^2$. Divide $x_j-\mu$ by $\sqrt{\max(v,\epsilon^2q)}$. With positive $\epsilon$, a zero divisor becomes 1.

### Appropriate uses

Standardize each spectrum with greater weight on wavelengths that track spectral mean intensity across calibration samples.

Use when sensitivity to global brightness is a plausible scatter marker. Learn the weights on calibration folds and inspect the regions with large weights, since chemistry and batch shifts can also produce intensity correlations.

### Limits and validation

If every raw weight is zero the fit fails. This can occur with `eps=0` and constant training row means.

### Implementation

Fit the wavelength weights within each training fold. Each new spectrum uses those weights to compute its own mean and scale.

### Sources and provenance

https://doi.org/10.1002/cem.3164; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Comparison with numpy.corrcoef+numpy.average (correlation-weighted SNV).


_See also_: [methods index](index.md).