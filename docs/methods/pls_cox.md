# `pls_cox` — Deviance-residual PLS-Cox regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`
 · [Qualification](#qualification)

## Description

Model time-to-event outcomes from spectral PLS scores while accounting for censoring.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `max_iter` | `int` | `50` | Maximum iterations for iterative solvers. Minimum `1`. |
| `tol` | `double` | `1e-10` | Tolerance on the Newton coefficient update when fitting the proportional-hazards head. Minimum `0.0`. |

## Explanations

### Bibliographic source

Bastien, P. (2008). *Deviance residuals based PLS regression for censored data in high dimensional setting*. Chemometrics and Intelligent Laboratory Systems 91(1), 78--86. DOI [10.1016/j.chemolab.2007.09.009](https://doi.org/10.1016/j.chemolab.2007.09.009).

Reference package: Bastien, P., Bertrand, F., Meyer, N. & Maumy-Bertrand, M. (2015). *Deviance residuals-based sparse PLS and sparse kernel PLS regression for censored data*. Bioinformatics 31(3), 397--404. DOI [10.1093/bioinformatics/btu660](https://doi.org/10.1093/bioinformatics/btu660). The documentation of `plsRcox::coxplsDR` cites it for the deviance-residual method. R package `plsRcox` 1.8.2: Bertrand, F. & Maumy-Bertrand, M. (2026). *Partial Least Squares Regression for Cox Models and Related Techniques*. DOI [10.32614/CRAN.package.plsRcox](https://doi.org/10.32614/CRAN.package.plsRcox).

Cox model and Breslow ties: Cox, D. R. (1972). *Regression models and life-tables*. Journal of the Royal Statistical Society: Series B 34(2), 187--202. DOI [10.1111/j.2517-6161.1972.tb00899.x](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x). Breslow, N. (1974). *Covariance analysis of censored survival data*. Biometrics 30(1), 89--99. DOI [10.2307/2529620](https://doi.org/10.2307/2529620). The article records were checked against Crossref (the abstract of Bastien 2008 could not be retrieved); the package citation is the output of R `citation("plsRcox")`.

### Mathematical principle

Let $t_i$ be the follow-up times and $\delta_i$ the event indicators. The null Cox model (no covariate) has the Breslow cumulative hazard $\hat H_0(t_i)=\sum_{s\le t_i}d_s/n_s$ ($d_s$ events and $n_s$ rows at risk at each distinct time $s$), the martingale residual $m_i=\delta_i-\hat H_0(t_i)$ and the deviance residual $d_i=\operatorname{sign}(m_i)\sqrt{-2\,[m_i+\delta_i\log(\delta_i-m_i)]}$. These residuals summarize the censored response. After centring, NIPALS PLS1 extracts $k$ components $\mathbf T=\mathbf X_s\mathbf W(\mathbf P^\top\mathbf W)^{-1}$ from the standardized predictors $\mathbf X_s$ against the deviance residuals. A Cox model $\lambda(t\mid\mathbf t)=\lambda_0(t)\exp(\mathbf t^\top\boldsymbol\beta)$ is fitted on the scores by maximizing the Breslow partial likelihood. The risk score of a new row is the linear predictor $(\mathbf x-\bar{\mathbf x})^\top\mathbf b$, with $\mathbf b$ the input-scale coefficients $\mathbf W(\mathbf P^\top\mathbf W)^{-1}\boldsymbol\beta$ divided by the column standard deviations.

For score row $t$ and coefficient vector $b$, express relative hazard as $\exp(t^\top b)$ under proportional hazards. The head updates coefficients by the Newton step for the partial log likelihood and checks the update against tolerance.

### Appropriate uses

Model time-to-event outcomes from spectral PLS scores while accounting for censoring.

Supply two response columns, time and event indicator. Code an event as 1 and right censoring as 0. Other codes are refused. The output is a linear risk score. Ties use Breslow risk sets.

### Limits and validation

At least one event is required. Strict separation of the risk sets can prevent a finite maximum and cause the fit to fail.

### Implementation

Predictors are standardized with population standard deviations (divisor n). The fitted risk score uses the same calibration scales for new spectra.

The comparison uses R plsRcox 1.8.2 `coxplsDR` with Breslow ties and null-model deviance residuals.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [plsRcox::coxplsDR](https://doi.org/10.1093/bioinformatics/btu660).


### API and bindings

**C ABI:** [`n4m_estimators_pls_cox_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/survival.h#L25). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSCox(*, n_components=2, max_iter=50, tol=1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4334).

```python
from n4m.roles import PLSCox

model = PLSCox()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. The two response columns are time and event indicator. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_cox(n_components = 2L, max_iter = 50L, tol = 1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1289).

```r
library(n4m)
spec <- n4m_pls_cox()
fit <- n4m_estimator_fit(spec, X_train, y = survival)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Give time and event status (0 or 1) in two columns.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.heads.pls_cox');
model = n4m.RolePipeline({step});
model.fit(X_train, survival);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Give time and event status (0 or 1) in two columns.

**JavaScript / WASM (source-verified):** [`PLSCox.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4658).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSCox();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The two response columns are time and event indicator. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.heads.pls_cox";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. The two columns of y are time and event indicator. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)