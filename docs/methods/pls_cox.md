# `pls_cox` — Deviance-residual PLS-Cox regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`

## Description

PLS-Cox (§5) — Cox PH on PLS scores

> **Registry note** — The independent reference is R `plsRcox::coxplsDR` 1.8.2 (deviance-residual PLS-Cox, Breslow ties). Strictly separated risk sets return `N4M_ERR_CONVERGENCE_FAILED`.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `max_iter` | `int` | `50` | Maximum iterations for iterative solvers. Minimum `1`. |
| `tol` | `double` | `1e-10` | Tolerance on the Newton coefficient update when fitting the proportional-hazards head. Minimum `0.0`. |

## Explanations

### Bibliographic source

Bastien, P. (2008). *Deviance residuals based PLS regression for censored data in high dimensional setting*. Chemometrics and Intelligent Laboratory Systems 91(1), 78--86. DOI [10.1016/j.chemolab.2007.09.009](https://doi.org/10.1016/j.chemolab.2007.09.009).

Reference package: Bastien, P., Bertrand, F., Meyer, N. & Maumy-Bertrand, M. (2015). *Deviance residuals-based sparse PLS and sparse kernel PLS regression for censored data*. Bioinformatics 31(3), 397--404. DOI [10.1093/bioinformatics/btu660](https://doi.org/10.1093/bioinformatics/btu660). The documentation of `plsRcox::coxplsDR` cites it for the deviance-residual route. R package `plsRcox` 1.8.2: Bertrand, F. & Maumy-Bertrand, M. (2026). *Partial Least Squares Regression for Cox Models and Related Techniques*. DOI [10.32614/CRAN.package.plsRcox](https://doi.org/10.32614/CRAN.package.plsRcox).

Cox model and Breslow ties: Cox, D. R. (1972). *Regression models and life-tables*. Journal of the Royal Statistical Society: Series B 34(2), 187--202. DOI [10.1111/j.2517-6161.1972.tb00899.x](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x). Breslow, N. (1974). *Covariance analysis of censored survival data*. Biometrics 30(1), 89--99. DOI [10.2307/2529620](https://doi.org/10.2307/2529620). The article records were checked against Crossref (the abstract of Bastien 2008 could not be retrieved); the package citation is the output of R `citation("plsRcox")`.

### Mathematical principle

Let $t_i$ be the follow-up times and $\delta_i$ the event indicators. The null Cox model (no covariate) has the Breslow cumulative hazard $\hat H_0(t_i)=\sum_{s\le t_i}d_s/n_s$ ($d_s$ events and $n_s$ rows at risk at each distinct time $s$), the martingale residual $m_i=\delta_i-\hat H_0(t_i)$ and the deviance residual $d_i=\operatorname{sign}(m_i)\sqrt{-2\,[m_i+\delta_i\log(\delta_i-m_i)]}$. These residuals summarize the censored response. After centring, NIPALS PLS1 extracts $k$ components $\mathbf T=\mathbf X_s\mathbf W(\mathbf P^\top\mathbf W)^{-1}$ from the standardized predictors $\mathbf X_s$ against the deviance residuals. A Cox model $\lambda(t\mid\mathbf t)=\lambda_0(t)\exp(\mathbf t^\top\boldsymbol\beta)$ is fitted on the scores by maximizing the Breslow partial likelihood. The risk score of a new row is the linear predictor $(\mathbf x-\bar{\mathbf x})^\top\mathbf b$, with $\mathbf b$ the input-scale coefficients $\mathbf W(\mathbf P^\top\mathbf W)^{-1}\boldsymbol\beta$ divided by the column standard deviations.

### Appropriate uses

Risk scores for right-censored survival times from high-dimensional spectra, where a direct Cox model is not identifiable.

### Limits and validation

Predictions are linear risk scores, not survival times, and only right-censored data are handled (Y has the time and the event indicator; no weights, strata or time-dependent covariates). Ties use the Breslow risk sets. When an event direction strictly orders every nontrivial risk set, the unpenalized likelihood has no finite optimum and the fit returns `N4M_ERR_CONVERGENCE_FAILED`. The Newton-Raphson iteration is undamped. The number of components, chosen inside the training folds, is capped at $\min(n-1,p)$.

Reference implementations and parity. Primary reference: R `plsRcox::coxplsDR` 1.8.2 (Bertrand and Maumy-Bertrand; established package) with `survival` 3.8.3 and `mixOmics` 6.26.0 on R 4.3.3. It fits PLS to the deviance residuals of the null Cox model and then a Cox model on the components, the method documented here; the package function `plsRcox::plsRcox` is a different partial-Cox method and is not used. The adapter sets Breslow ties, `scaleY = FALSE` and the `coxph` tolerances `eps = 1e-12`, `iter.max = 200`. Status within the budget $|a-b|\le10^{-12}+10^{-10}|b|$: 6 cells (70 rows, 16 columns, continuous and tied event times, 1 to 3 components) agree on the calibration and held-out linear predictors to 2.3e-12 absolute and 2.5e-10 relative. Secondary reference: `survival::coxph` (Breslow) on the scores of `pls::oscorespls.fit` applied to the null-model deviance residuals (`survival` 3.8.3, `pls` 2.8.5), the earlier registry reference, status equivalent; the anchored campaign compared it with the SDK results in 2 scopes, largest difference 5.4e-16. Strictly separated risk sets are a refusal here and have no counterpart in these references. No open decision. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.heads.pls_cox`.

### Implementation

`n4m_estimators_pls_cox_fit` (role regressor, state `pls_cox`). Parameters: `n_components` (default 2), `max_iter` (default 50) and `tol` (default $10^{-10}$). Y has two columns: the survival time, then the event indicator (non-zero = event); the times must be finite and at least one event is required. X is centred and divided by its population standard deviation (divisor $n$; a zero-variance column keeps scale 1). The centred deviance residuals are regressed on X by NIPALS PLS1 with at most $\min(k,n-1,p)$ components (the loop stops early when a weight or score vanishes). The Breslow partial likelihood is maximized on the scores by undamped Newton-Raphson, at most `max_iter` steps, stopping when the largest step is below `tol` or, if a step is not finite, on the last finite coefficients. The fit then tests whether the scores give every event a strictly larger linear predictor than the other members of its risk set and returns `N4M_ERR_CONVERGENCE_FAILED` if so. The state holds the input-scale coefficients and the X mean, and prediction returns $(\mathbf x-\bar{\mathbf x})^\top\mathbf b$. The Breslow baseline hazard at the event times is computed at the fitted risk scores.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_cox_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/survival.h#L25). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSCox(*, n_components=2, max_iter=50, tol=1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4215).

```python
from n4m.roles import PLSCox

model = PLSCox()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. The two response columns are time and event indicator. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_cox(n_components = 2L, max_iter = 50L, tol = 1e-10)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1255).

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

**JavaScript / WASM (source-verified):** [`PLSCox.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4547).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · numpy) — `numpy` 1.26.4 · diagnostic comparison — Historical NumPy implementation for comparison on tie-free datasets. On separated data it returns an iterate even when the unpenalized likelihood has no finite optimum.

- 📐 **`ref.r_pls_survival`** (R · r) — `pls+survival` 2.8.5+3.8.3 · strict (rmse_rel ≤ 1e-06) — R survival null deviance residuals, pls orthogonal-scores PLS, and survival::coxph with Breslow ties. quadprog 1.5.8 resolves a strict risk-set ordering certificate for separated input.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)