# `bagging_pls` — Bagging PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Bagging PLS (§20)

> **Registry note** — Stock scikit-learn BaggingRegressor with unscaled PLS1 and replayed member draws.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_estimators` | `int` | `50` | Number of base PLS sub-models in the ensemble. Minimum `1`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Breiman, L. (1996). *Bagging predictors*. Machine Learning 24(2), 123–140. https://doi.org/10.1007/BF00058655.

### Mathematical principle

Each member fits an unscaled, centered SIMPLS model on a full-size bootstrap sample. The ensemble predicts the arithmetic mean of the member predictions, including the intercepts.

### Appropriate uses

Reducing variance by averaging PLS models fitted to bootstrap samples.

### Limits and validation

Each SIMPLS member estimates the X and Y means on its bootstrap sample. Predictions average the fitted intercepts and slopes. Single-response scikit-learn NIPALS predictions agreed within 2.7e-15 absolute on two designs with replayed bootstrap rows. Multi-response SIMPLS can differ from scikit-learn multi-response NIPALS.

### Implementation

`n4m_ensemble_bagging_pls_fit` averages the member slopes and predictions at the training X mean into one affine model. The draws fit input takes one record of bootstrap row indices per member.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: BaggingRegressor(PLSRegression(scale=False), bootstrap=True) 1.9.1.
Unscaled single-response PLS with per-member centering, identical component count and replayed stock bootstrap rows.

[Package source or manual](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.BaggingRegressor.html)

Unscaled single-response PLS with per-member centering, identical component count and replayed stock bootstrap rows.
Held-out predictions.

Two cases pass, maximum absolute 2.66e-15 and relative 1.10e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_qualify_draws_published.py:test_pls_ensemble_replays_sklearn`


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_bagging_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L116). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BaggingPLS(*, n_components=2, n_estimators=50, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3971).

```python
from n4m.roles import BaggingPLS

model = BaggingPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_bagging_pls(n_components = 2L, n_estimators = 50L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1213).

```r
library(n4m)
spec <- n4m_bagging_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.ensembles.bagging_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`BaggingPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4312).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BaggingPLS();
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
let id = "models.ensembles.bagging_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)