# `boosting_pls` — Boosting PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Boosting PLS (§20)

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

Centre $\mathbf X$ and $\mathbf Y$ by their column means. Set $\mathbf R_0=\mathbf Y_c$ and $\mathbf B_0=\mathbf 0$. At stage $m=1,\dots,M$ ($M$ = `n_estimators`) fit a SIMPLS regression with $k$ components (`n_components`) of $\mathbf R_{m-1}$ on $\mathbf X_c$, with coefficient matrix $\mathbf C_m$, then set $\mathbf B_m=\mathbf B_{m-1}+\nu\mathbf C_m$ and $\mathbf R_m=\mathbf R_{m-1}-\nu\mathbf X_c\mathbf C_m$, where $\nu\in(0,1]$ is the learning rate. The prediction is $(\mathbf x-\bar{\mathbf x})^\top\mathbf B_M+\bar{\mathbf y}$.

This is the stagewise refit of residuals with shrinkage of Zhang et al. (2005), whose base model has one PLS component ($k=1$); here the number of components per stage is a parameter. The sum of the base predictors is still one linear map from X to Y, so boosting changes the regularization path and not the model class.

### Appropriate uses

Stagewise fitting of linear PLS base learners to residuals when shrinkage across stages gives a more stable calibration than choosing one number of PLS components.

### Limits and validation

The summed coefficient matrices define one linear predictor; the estimator cannot recover nonlinear X--Y relations. `n_estimators`, `learning_rate` and `n_components` must be tuned on validation data inside the training folds, since the number of stages and the learning rate regularize the fit. Every stage reuses all training rows (there is no resampling), and X and Y are centred but not scaled.

The rank-one analytic witness gives a geometric residual reduction at each shrunken stage. The componentwise boosting page documents the separate single-channel calibration method.

### Implementation

`n4m_ensemble_boosting_pls_fit` (role regressor, state `n4mm`). Parameters: `n_components` (default 2), `n_estimators` (default 50) and `learning_rate` (default 0.1, in $(0,1]$). X and Y are centred by their column means and not scaled. Each stage runs SIMPLS with $\min(k,n-1,p)$ components on the current residual; the stored model is the accumulated coefficient matrix with the X and Y means. Cost is $M$ SIMPLS fits plus one $O(npq)$ residual update per stage.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

No published implementation verified. Searched the Zhang–Xu–Massart paper and its supporting material, libPLS, mdatools and mboost. The latter is verified under the separate componentwise boosting method.

- Secondary: pls::plsr(method='simpls', scale=FALSE) 2.8.5 (`equivalent-on-domain`). Parameter subdomain n_estimators=1, learning_rate=1, one response: predictions equal stock centred unscaled SIMPLS with n_components. Successive shrunken stages are outside.

On a centered rank-one calibration, the residual slope after M updates is β(1−ν)^M.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_boosting_pls_geometric_shrinkage_on_an_exact_rank_one_design`


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_boosting_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L129). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BoostingPLS(*, n_components=2, n_estimators=50, learning_rate=0.1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4162).

```python
from n4m.roles import BoostingPLS

model = BoostingPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_boosting_pls(n_components = 2L, n_estimators = 50L, learning_rate = 0.1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1247).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)