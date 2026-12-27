# `pp_robust_direct_standardization` — Trimmed robust direct standardization

_Group_: **Signal transforms** · _C ABI_: `n4m_domain_adaptation_robust_direct_standardization_*`

## Description

Direct standardization with iterative residual trimming.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `fit_intercept` | `bool` | `true` | Fit an additive shift between the paired source and target spectra. |
| `ridge` | `double` | `0.0` | Nonnegative squared-coefficient penalty stabilizing the transfer regression. Minimum `0.0`. |
| `trim_quantile` | `double` | `0.9` | Quantile of calibration residual norms defining eligible paired standards at each iteration. Minimum `0.0`. Maximum `1.0`. |
| `max_iter` | `int` | `3` | Maximum iterations for iterative solvers. Minimum `1`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_robust_direct_standardization_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L234) · [`n4m_domain_adaptation_robust_direct_standardization_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L237) · [`n4m_domain_adaptation_robust_direct_standardization_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L239) · [`n4m_domain_adaptation_robust_direct_standardization_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L245) · [`n4m_domain_adaptation_robust_direct_standardization_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L242). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RobustDirectStandardization(*, fit_intercept=True, ridge=0, trim_quantile=0.9, max_iter=3)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7412).

```python
from n4m.roles import RobustDirectStandardization

model = RobustDirectStandardization()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_robust_direct_standardization(fit_intercept = TRUE, ridge = 0.0, trim_quantile = 0.9, max_iter = 3L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1887).

```r
library(n4m)
spec <- n4m_robust_direct_standardization()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.transfer.robust_direct_standardization');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`RobustDirectStandardization.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8092).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RobustDirectStandardization();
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
let id = "preprocessing.transfer.robust_direct_standardization";
let inputs = FitInputs::new(x).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No single canonical paper defines this implementation. It robustifies direct standardization from Wang et al. (1991), https://doi.org/10.1021/ac00023a016, by iterative residual trimming.

### Mathematical principle

A global affine DS map is fit on paired spectra. After each fit, row residual norms are computed and only rows at or below `trim_quantile` are retained for the next fit, up to `max_iter`; optional ridge regularization remains active.

### Appropriate uses

Instrument transfer with a small proportion of mismatched or corrupted paired standards.

### Limits and validation

Hard trimming can discard legitimate domain extremes and the method is not a formal high-breakdown estimator. It still assumes one global linear map and enough retained pairs to identify it. With fewer pairs than `n_features + 1`, or spectra of lower rank, it returns the minimum-norm map of `DirectStandardization` and cannot trim a pair.

### Implementation

`n4m.domain_adaptation.standardization.RobustDirectStandardization` calls `n4m_domain_adaptation_robust_direct_standardization_*`; trimming is implemented in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_domain_adaptation_robust_direct_standardization_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1021/ac00023a016; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

## Qualification

The primary reference uses sklearn.linear_model (paired transfer) (composed stock primitives).
Trimmed refits. With positive ridge include the intercept as a penalized design column.

An exact planted affine map is recovered from full-rank paired standards.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_catalog_analytic_profiles.py:test_robust_direct_standardization_retains_an_exact_affine_map`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)