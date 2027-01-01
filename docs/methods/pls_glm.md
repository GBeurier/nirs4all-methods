# `pls_glm` — PLS generalized linear regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`
 · [Qualification](#qualification)

## Description

Build PLS components from Gaussian, Poisson or binomial regression fits.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `family` | `enum` | `"gaussian"` | Selects the response distribution and its identity, log or logit link. Values are `gaussian`, `poisson`, `binomial`. |
| `max_iter` | `int` | `25` | Maximum number of IRLS updates. Minimum `1`. |
| `tol` | `double` | `1e-08` | Tolerance on relative change in the GLM deviance between IRLS iterations. Minimum `0.0`. |

## Explanations

### Bibliographic source

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17--46. DOI [10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

### Mathematical principle

At each component, regress the response on each residual predictor in turn, adjusting for earlier scores. Normalize the resulting GLM coefficients to form the next PLS direction. After extracting the scores, fit a final generalized linear model on them by iteratively reweighted least squares.

For score row $t$, the linear predictor is $\eta=\beta_0+t^\top\beta$. The mean is $\eta$, $e^\eta$ or $(1+e^{-\eta})^{-1}$ for Gaussian, Poisson or binomial outcomes, respectively. For successive deviances $D_k$ in nonlinear IRLS, stop when $|D_k-D_{k-1}|/(|D_k|+0.1)$ is below tolerance or the iteration cap is reached.

### Appropriate uses

Build PLS components from Gaussian, Poisson or binomial regression fits.

Use Gaussian regression for continuous outcomes, Poisson for counts and binomial for proportions. Predictors remain unscaled. For Poisson and binomial models, each component requires a separate fit for every predictor.

### Limits and validation

Separable binomial data can produce diverging coefficients without raising an error. Check coefficient magnitudes and held-out predictions.

### Implementation

At each step the coefficient of the deflated predictor contributes to the next direction. Poisson and binomial fits use iteratively reweighted least squares (IRLS).

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with plsRglm::plsRglm.


### API and bindings

**C ABI:** [`n4m_estimators_pls_glm_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L361). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSGLM(*, n_components=2, family='gaussian', max_iter=25, tol=1e-08)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4285).

```python
from n4m.roles import PLSGLM

model = PLSGLM()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_glm(n_components = 2L, family = "gaussian", max_iter = 25L, tol = 1e-08)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1275).

```r
library(n4m)
spec <- n4m_pls_glm()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.heads.pls_glm');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`PLSGLM.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4615).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSGLM();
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
let id = "models.heads.pls_glm";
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