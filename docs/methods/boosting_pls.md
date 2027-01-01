# `boosting_pls` — Boosting PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **paper-only** (See the audited catalogue method and its qualification profile.)

## Description

Refine a linear spectral calibration by fitting successive PLS models to the response residuals.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | PLS component count of each SIMPLS residual fit. Minimum `1`. |
| `n_estimators` | `int` | `50` | Number of successive residual-fitting stages. Minimum `1`. |
| `learning_rate` | `double` | `0.1` | Fraction of each stage's residual-fit coefficient update added to the calibration. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

Zhang, M. H., Xu, Q. S. & Massart, D. L. (2005). *Boosting partial least squares*. Analytical Chemistry 77(5), 1423--1431. DOI [10.1021/ac048561m](https://doi.org/10.1021/ac048561m). Their boosting PLS combines shrunken PLS models, each with one component, fitted iteratively to the residuals; the shrinkage value and the number of iterations are its two tuning parameters.

Related stagewise fitting of residuals with shrinkage: Friedman, J. H. (2001). *Greedy function approximation: a gradient boosting machine*. Annals of Statistics 29(5), 1189--1232. DOI [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451). Bühlmann, P. & Yu, B. (2003). *Boosting with the L2 loss: regression and classification*. Journal of the American Statistical Association 98(462), 324--339. DOI [10.1198/016214503000125](https://doi.org/10.1198/016214503000125).

### Mathematical principle

Centre predictors and responses, then refit a small SIMPLS model to the residuals at every stage. Each model sees the same calibration rows. Accumulate its coefficients with shrinkage.

Let $X_c$ and $Y_c$ be the centred calibration predictors and responses, with $R_0=Y_c$ and $B_0=0$. At stage $m$, fit a $k$-component SIMPLS model of $R_{m-1}$ on $X_c$ to obtain $C_m$. For shrinkage $0<\nu\leq1$, update

$$
B_m=B_{m-1}+\nu C_m,\qquad
R_m=R_{m-1}-\nu X_c C_m.
$$

With calibration means $\bar x$ and $\bar y$, predict a new row $x$ after $M$ stages as $\hat y=(x-\bar x)B_M+\bar y$.

### Appropriate uses

Refine a linear spectral calibration by fitting successive PLS models to the response residuals.

Use when shrinking each residual update can stabilize calibration. Tune the number of stages, component count and learning rate together inside training folds. The combined predictor is linear in the original spectral variables.

### Limits and validation

On rank-one data with an exact response, each stage multiplies the remaining slope by $1-\nu$.

### Implementation

Each stage fits a PLS model on the same predictors. The learning rate scales its contribution to the prediction.

The paper specifies one latent component per residual fit. The separate [componentwise L2 boosting](models_ensembles_componentwise_boosting.md) method has its own Gaussian mboost reference.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI:** [`n4m_ensemble_boosting_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L129). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BoostingPLS(*, n_components=2, n_estimators=50, learning_rate=0.1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4168).

```python
from n4m.roles import BoostingPLS

model = BoostingPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_boosting_pls(n_components = 2L, n_estimators = 50L, learning_rate = 0.1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1251).

```r
library(n4m)
spec <- n4m_boosting_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.ensembles.boosting_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`BoostingPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4478).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BoostingPLS();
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
let id = "models.ensembles.boosting_pls";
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