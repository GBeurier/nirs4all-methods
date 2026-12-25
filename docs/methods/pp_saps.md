# `pp_saps` — Score-augmented projection standardization (SAPS)

_Group_: **Signal transforms** · _C ABI_: `n4m_transform_saps_*`

## Description

Score-augmented projection standardization inspired by SA-PBS.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `5` | Number of latent score coordinates used to guide the paired transfer. Minimum `1`. |
| `score_weight` | `double` | `1.0` | Relative magnitude of the appended score coordinates in the transfer fit. |
| `fit_intercept` | `bool` | `true` | Include an additive offset in the fitted instrument map. |
| `ridge` | `double` | `0.0` | Penalty used to stabilize the augmented transfer regression. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_saps_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L206) · [`n4m_transform_saps_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L209) · [`n4m_transform_saps_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L210) · [`n4m_transform_saps_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L216) · [`n4m_transform_saps_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L213). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ScoreAugmentedProjectionStandardization(*, n_components=5, score_weight=1, fit_intercept=True, ridge=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5967).

```python
from n4m.roles import ScoreAugmentedProjectionStandardization

model = ScoreAugmentedProjectionStandardization()
model.fit(X_train, X_target=X_target)
transformed = model.transform(X_new)
```

Use one sample per row. Pair each row of X_target with the same sample in X_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_saps(n_components = 5L, score_weight = 1.0, fit_intercept = TRUE, ridge = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1573).

```r
library(n4m)
spec <- n4m_saps()
fit <- n4m_estimator_fit(spec, X_train, X_target = X_target)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.saps');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('X_target', X_target));
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Pair source and target calibration spectra in the same row order.

**JavaScript / WASM (source-verified):** [`ScoreAugmentedProjectionStandardization.fit(X_train, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6456).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ScoreAugmentedProjectionStandardization();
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
let id = "preprocessing.baselines.saps";
let inputs = FitInputs::new(x).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Pair each row of x_target with the same sample in x. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

No canonical publication defines this exact n4m transform. It is an internal score-augmented linear standardization inspired by projection-based calibration transfer; the source is the normative specification.

### Mathematical principle

Fit approximates leading source covariance eigenvectors by power iteration, computes centered source scores, appends `score_weight` times those scores to the original features, and fits a multi-output affine/ridge map to paired target spectra. Transform recomputes scores using the stored source mean and loadings before applying that map.

### Appropriate uses

Paired-instrument transfer where a direct linear map benefits from explicit source latent coordinates.

### Limits and validation

Power iteration is fixed at 30 steps per deflated component and is not a full robust PCA solver. It requires paired equal-shape data; component count, score weight, and ridge penalty can overfit.

### Implementation

`n4m.domain_adaptation.standardization.ScoreAugmentedProjectionStandardization` uses `n4m_transform_saps_*`; the exact augmentation and OLS/ridge fit are in `cpp/src/c_api/c_api_advanced.cpp`.

The ABI-2 implementation is the `n4m_transform_saps_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp#L356-L496

## Qualification

The primary reference uses sklearn.linear_model (paired transfer) (composed stock primitives).

Planted transfer with an axis-aligned leading score.
Held-out rows match the closed-form augmented fit.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_catalog_analytic_profiles.py:test_saps_augments_the_axis_aligned_first_principal_component`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)