# `aom_ridge_blender` — n4m.ensemble.aom_ridge_blender

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.aom_ridge_blender` · _Catalog id_: `aom_pop.ridge_blender`

## API surface

**C ABI:** [`n4m_ensemble_aom_ridge_blender_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L39). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMRidgeBlender(*, profile='compact', cv=5, ridge_lambdas=(0.0001, 0.01, 1, 100), regularizer=0.01, center_x=True, scale_x=True, center_y=True, scale_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1074).

```python
from n4m.roles import AOMRidgeBlender

model = AOMRidgeBlender()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge_blender(profile = "compact", cv = 5L, ridge_lambdas = c(0.0001, 0.01, 1.0, 100.0), regularizer = 0.01, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L697).

```r
library(n4m)
spec <- n4m_ridge_blender()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.ridge_blender');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMRidgeBlender.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1082).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRidgeBlender();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "aom_pop.ridge_blender";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_ridge_blender(X, y, *, profile: str | int = 'compact', cv: int = 5, fold_ids=None, ridge_lambdas=(0.0001, 0.01, 1.0, 100.0), regularizer: float = 0.01, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6838). Import it with `from n4m.ensemble import aom_ridge_blender`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `profile` | `enum` | `"compact"` | Preset governing which preprocessing chains are included in the search. Values are `compact`, `wide`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `ridge_lambdas` | `double_array` | `[0.0001, 0.01, 1.0, 100.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `regularizer` | `double` | `0.01` | Dimensionless multiplier of the mean population variance of the responses. Larger values favour equal weights. Minimum `0.0`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Divide each centred output column by its training standard deviation (divisor n). |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | Does not change the result. With a fixed penalty, ridge coefficients follow the scale of the response, so the fit never scales it. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Generate OOF predictions for every strict-linear AOM Ridge candidate, solve non-negative weights constrained to sum to one, refit each candidate on all rows, and blend their raw-space linear coefficients.

Let $Z$ contain the held-out predictions of $m$ candidates, with the $q$ responses stacked across $n$ samples. An active-set solver minimizes $\lVert y-Zw\rVert^2+\lambda\lVert w-\mathbf{1}/m\rVert^2$ subject to $w\ge0$ and $\sum_j w_j=1$. The penalty is `regularizer` times $\sum_{ic}(y_{ic}-\bar y_c)^2/(nq)$.

### Appropriate uses

Average complementary ridge calibrations using weights estimated from held-out predictions.

Stable combination of several plausible strict AOM Ridge candidates while retaining a replayable linear predictor.

Weights must be learned from OOF rather than in-sample predictions. Highly correlated candidates can yield unstable weights; the native bank is finite and is not a generic arbitrary-estimator blender.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.ensemble.aom_ridge_blender` and `AOMRidgeBlenderRegressor`; C ABI `n4m_ensemble_aom_ridge_blender_fit`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_ridge_blender.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py

## Catalog note

The blend uses the same weights for every response. The result includes the weights and predictions for each candidate.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_ridge_blender_timing.py`


_See also_: [methods index](index.md).