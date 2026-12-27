# `pp_direct_standardization` — Direct standardization (DS)

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_direct_standardization_*`

## Description

Direct standardization transfer map between paired instruments.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fit_intercept` | `bool` | `true` | Fit an additive shift between the paired source and target spectra. |
| `ridge` | `double` | `0.0` | Nonnegative squared-coefficient penalty stabilizing the transfer regression. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L219) · [`n4m_domain_adaptation_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L221) · [`n4m_domain_adaptation_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L223) · [`n4m_domain_adaptation_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L229) · [`n4m_domain_adaptation_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L226). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`DirectStandardization(*, fit_intercept=True, ridge=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7365).

```python
from n4m.roles import DirectStandardization

model = DirectStandardization()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_direct_standardization(fit_intercept = TRUE, ridge = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1875).

```r
library(n4m)
spec <- n4m_direct_standardization()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.transfer.direct_standardization');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`DirectStandardization.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8031).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.DirectStandardization();
let transformed;
try {
  model.fit(X_train, undefined, { XTarget: X_target });
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.transfer.direct_standardization";
let inputs = FitInputs::new(x).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991), *Multivariate instrument standardization*, Analytical Chemistry 63(23), 2750–2756, https://doi.org/10.1021/ac00023a016.

### Mathematical principle

Using n paired source and target spectra, DS fits a global affine map $X_s F+\mathbf{1}a\approx X_t$. Without ridge, F is the minimum-norm least-squares solution $F=X_{s,c}^{+}X_{t,c}$ on column-centred rows, with $a=\bar x_t-F^\top\bar x_s$; the pseudo-inverse keeps the singular values above max(n, p)·eps·‖X_s‖ (X_s before centring, whose rounding they would otherwise fit), so with n − 1 ≤ p channels the map is the minimum-norm one, as in the published DS. With `fit_intercept=false` the rows are not centred. With `ridge > 0` the normal equations are regularized, including the intercept coefficient.

### Appropriate uses

Transferring a calibration between instruments or measurement conditions when representative paired standards are available.

### Limits and validation

It requires paired samples and assumes one global linear relation. With many wavelengths the map can overfit unless regularized; extrapolation beyond transfer standards is unsafe. Methods releases before 1.7.0 returned an arbitrary exact fit, not the minimum-norm map, when n − 1 ≤ p.

### Implementation

`n4m.domain_adaptation.standardization.DirectStandardization` and the generic role wrap `n4m_domain_adaptation_direct_standardization_*`; the SVD-based fit is in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_domain_adaptation_direct_standardization_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1021/ac00023a016;https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

Primary reference: specProc::ds + predict 0.9.0.
Matched paired standards, fit_intercept=True, ridge=0; use all singular values above specProc's relative tolerance 1e-8.

[Package source or manual](https://cran.r-project.org/web/packages/specProc/refman/specProc.html)

R 4.3.3, direct package fit and S3 predict on held-out source rows.

32 transfer pairs and five held-out source rows, with exact and noisy targets.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Six of six pass; maximum absolute 1.13687e-13 and relative 1.80429e-12.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_transfer`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)