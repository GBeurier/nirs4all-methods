# `random_subspace_pls` — Random-subspace PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Diversify PLS calibrations by fitting them on different random wavelength subsets and averaging their predictions.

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

For each random wavelength subset $J_m$, fit a PLS model $f_m$ on all calibration rows using only columns in $J_m$. The ensemble prediction is $M^{-1}\sum_m f_m(x_{J_m})$ for $M$ fitted subsets.

### Appropriate uses

Diversify PLS calibrations by fitting them on different random wavelength subsets and averaging their predictions.

Ensembling PLS fits across random wavelength subsets to reduce dependence on any one correlated region.

Members use all training rows, so training means can be computed once.

Multi-response SIMPLS and NIPALS can differ.

### Limits and validation

Check predictions on held-out spectra. The mean of the individual model predictions must equal the ensemble prediction.

### Implementation

`n4m_ensemble_random_subspace_pls_fit` stores the combined affine predictor. The draws fit input takes one ordered subset per member.

For comparison with scikit-learn 1.9.1, use `BaggingRegressor` with `PLSRegression(scale=False)`, one response and the same component count. Use identical subsets of features for corresponding fits.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [BaggingRegressor(PLSRegression(scale=False), bootstrap=False) 1.9.1](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.BaggingRegressor.html).


### API and bindings

**C ABI:** [`n4m_ensemble_random_subspace_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L145). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RandomSubspacePLS(*, n_components=2, n_estimators=50, features_per_subspace=0, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4414).

```python
from n4m.roles import RandomSubspacePLS

model = RandomSubspacePLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_random_subspace_pls(n_components = 2L, n_estimators = 50L, features_per_subspace = 0L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1299).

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

**JavaScript / WASM (source-verified):** [`RandomSubspacePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4681).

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

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)