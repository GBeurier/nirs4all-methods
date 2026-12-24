# `random_subspace_pls` — Random-subspace PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Random-subspace PLS (§20)

> **Registry note** — Stock scikit-learn BaggingRegressor with unscaled PLS1 and replayed member draws.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_estimators` | `int` | `50` | Number of base PLS sub-models in the ensemble. Minimum `1`. |
| `features_per_subspace` | `int` | `0` | Number of features randomly drawn per random-subspace base learner. 0 takes half of them (at least 1), as published by Ho (1998). Minimum `0`. |
| `seed` | `int` (optional) | `0` | Seed that makes random draws reproducible. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Ho, T. K. (1998). *The random subspace method for constructing decision forests*. IEEE Transactions on Pattern Analysis and Machine Intelligence 20(8), 832–844. https://doi.org/10.1109/34.709601.

### Mathematical principle

Each member fits SIMPLS on all training rows and a random subset of columns drawn without replacement. X and Y are centered over the same rows for every member, and the full-width slopes are averaged.

### Appropriate uses

Ensembling PLS fits across random wavelength subsets to reduce dependence on any one correlated region.

### Limits and validation

Members use all training rows, so training means can be computed once. With the sampled columns recorded from scikit-learn, single-response predictions agreed within 1.8e-15 absolute. Multi-response SIMPLS and NIPALS can differ.

### Implementation

`n4m_ensemble_random_subspace_pls_fit` stores the combined affine predictor. The draws fit input takes one ordered subset per member.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: BaggingRegressor(PLSRegression(scale=False), bootstrap=False) 1.9.1.
Unscaled single-response PLS with per-member centering, identical component count, features_per_subspace equal to max_features (the native default is half of the features) and replayed stock sampled feature columns.

[Package source or manual](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.BaggingRegressor.html)

Unscaled single-response PLS with per-member centering, identical component count and replayed stock sampled feature columns.
Held-out predictions.

Two cases pass, maximum absolute 1.72e-15 and relative 1.59e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_qualify_draws_published.py:test_pls_ensemble_replays_sklearn`


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_random_subspace_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L145). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RandomSubspacePLS(*, n_components=2, n_estimators=50, features_per_subspace=0, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4063).

```python
from n4m.roles import RandomSubspacePLS

model = RandomSubspacePLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_random_subspace_pls(n_components = 2L, n_estimators = 50L, features_per_subspace = 0L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1231).

```r
library(n4m)
spec <- n4m_random_subspace_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.ensembles.random_subspace_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`RandomSubspacePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4416).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RandomSubspacePLS();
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
let id = "models.ensembles.random_subspace_pls";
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