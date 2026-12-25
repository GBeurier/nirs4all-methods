# `koopman_pls` — n4m.estimators.regression.latent.koopman_pls

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.koopman_pls` · _Catalog id_: `models.specialized.koopman_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`KoopmanPLS(*, n_components=2, standardize=True, feature_map='identity', degree=2, include_original=True, n_random_features=100, gamma=0, seed=None, horizon=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5190).

```python
from n4m.roles import KoopmanPLS

model = KoopmanPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_koopman_pls(n_components = 2L, standardize = TRUE, feature_map = "identity", degree = 2L, include_original = TRUE, n_random_features = 100L, gamma = 0.0, seed = NULL, horizon = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1437).

```r
library(n4m)
spec <- n4m_koopman_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.koopman_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`KoopmanPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5660).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.KoopmanPLS();
let predictions, transformed;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
  transformed = model.transform(X_new);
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
let id = "models.specialized.koopman_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of PLS components, which is also the number of rows and columns of the dynamics matrix. Minimum `1`. |
| `standardize` | `bool` | `true` | Divide the centred predictors and responses by their training population deviations. The features of the map are centred but never scaled. |
| `feature_map` | `enum` | `"identity"` | Features on which the PLS is fitted: the variables, the powers of each variable, or random cosines for a Gaussian kernel. Values are `identity`, `polynomial`, `rbf`. |
| `degree` | `int` | `2` | Highest power of each variable. There are no products between variables. Minimum `1`. |
| `include_original` | `bool` | `true` | Keep the first power with the higher ones. |
| `n_random_features` | `int` | `100` | Number of random cosines. The error against the Gaussian kernel falls with its square root. Minimum `1`. |
| `gamma` | `double` | `0.0` | Coefficient of the Gaussian kernel. Zero uses one over the number of variables. Minimum `0.0`. |
| `seed` | `int` (optional) | `0` | Seed of the random frequencies and offsets. The same seed gives the same model in every language. Minimum `0`. |
| `horizon` | `int` | `0` | Number of time steps between the spectrum and the predicted response. Zero predicts at the time of the spectrum. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

PLS: Wold et al. (2001). PLS-regression: a basic tool of chemometrics. [DOI](https://doi.org/10.1016/S0169-7439(01)00155-1). Dynamics: Williams et al. (2015). A data-driven approximation of the Koopman operator: extending dynamic mode decomposition. [DOI](https://doi.org/10.1007/s00332-015-9258-5). Random features: Rahimi and Recht (2007). Random features for large-scale kernel machines. [Publication](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines). No publication describes the whole under the name Koopman PLS.

### Mathematical principle

Fit PLS on a feature map, then the linear matrix that moves its scores by one time step.

### Appropriate uses

Forecast a response from a spectrum, or describe the evolution of the scores of a process.

### Limits and validation

Without a forecast, the identity map gives the predictions of PLS regression and the Gaussian map approximates kernel PLS. The time step must be constant. Random validation folds break the pairs.

### Implementation

Pairs come from the series and the time of the rows. Without a time, the rows of a series count as consecutive. The reference composes scikit-learn 1.9.1 and PyDMD 2025.8.1.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/koopman_pls.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/koopman_pls_reference.py

## Qualification

The primary reference uses scikit-learn PLSRegression on the feature map, PyDMD DMD on its scores (composed stock primitives).
Identity, powers and random Fourier features, one and two targets, one to three series with lost rows, forecasts of 0 to 4 steps.

## Catalog note

PLS regression on a feature map, then extended dynamic mode decomposition of its scores. Each part is published, no publication describes the whole under this name. groups names the series of each training row and external_parameter its time in steps. Without external_parameter the rows of a series follow each other. horizon asks predict for the value that many steps after each row. The identity map gives the predictions of PLS regression and the rbf map approximates kernel PLS.


_See also_: [methods index](index.md).