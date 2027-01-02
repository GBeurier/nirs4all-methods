# `continuum_regression` — Continuum regression (Stone and Brooks 1990)

_Group_: **Regularised** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference** (JICO::continuum (directions C))

## Description

Select latent directions along a continuum between variance-oriented and response-oriented calibration.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `alpha` | `double` | `0.5` | Controls the balance between response covariance and predictor score variance in component extraction. Minimum `0.0`. |
| `root_stop` | `enum` | `"roundoff"` | Use roundoff for the default refinement or tolerance for the reference Newton stopping convention. Values are `roundoff`, `tolerance`. |
| `preset` | `enum` | `"none"` | jico_0_1 uses the package Newton branch and stopping rule. Values are `none`, `jico_0_1`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `jico_0_1` | JICO 0.1 continuum (nleqslv Newton, ftol=xtol=1e-8, 150 iterations) | `root_stop=tolerance`, `direction_stop=nonzero`, `root_choice=newton` | — |

## Explanations

### Bibliographic source

Stone, M. & Brooks, R. J. (1990). Continuum regression: cross-validated sequentially
constructed prediction embracing ordinary least squares, partial least squares and principal
components regression. Journal of the Royal Statistical Society: Series B 52(2), 237-258.
[DOI](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x).

Wang, P., Wang, H., Li, Q., Shen, D. & Liu, Y. (2024). Joint and individual component
regression. Journal of Computational and Graphical Statistics 33(3), 763-773.
[DOI](https://doi.org/10.1080/10618600.2023.2284227).

### Mathematical principle

Fit sequential directions that balance response covariance and predictor score variance.
At each step constrain the score to be orthogonal to earlier scores. Compare all
stationary directions by their objective value, then fit least squares on the retained scores.

With unit direction $w$, centred calibration predictors $X$ and response $y$, maximize
$(w^\top X^\top y)^2(w^\top X^\top Xw)^{\gamma-1}$, where $\gamma=\alpha/(1-\alpha)$. In the
eigenbasis of $X^\top X$ with eigenvalues $E$ and unit direction $z$, solve the constrained
fixed point $\rho=z^\top E z$. The balance gives ordinary least squares at $\alpha=0$, PLS at
$\alpha=1/2$ and approaches PCR as $\alpha\to1$. The admissible range is $0\le\alpha<1$.

Project onto the orthogonal complement of $X^\top XW$ for earlier directions $W$.
In this space let $\lambda_i$ be the eigenvalues and $b_i$ the coordinates of $X^\top y$.
The ridge parameterization gives $u_i=b_i/(\gamma\rho+(1-\gamma)\lambda_i)$.
Normalize $u$ and solve $\sum_i (\rho-\lambda_i)u_i^2=0$. Above the PLS midpoint,
search each interval between active poles and the interval above the largest pole.
At a pole with zero projected covariance, include the free eigenspace component
required by the variance equation. Below the midpoint, isolate roots on the variance
range using derivative bounds. At the midpoint normalize the projected covariance.
Compare log objectives to avoid raising small score variances to large powers.

### Appropriate uses

Select latent directions along a continuum between variance-oriented and response-oriented calibration.

Use this continuum to study how covariance with the response and predictor variance affect
calibration. The fit centres X and Y and keeps their original units. Fit each response
separately. Tune $\alpha$ and the number of components on training folds. A fit may exhaust
useful directions early, for example after one OLS direction at $\alpha=0$.

### Limits and validation

At zero, the first direction solves ordinary least squares. Near a pole, the Newton iteration can stop at a stationary point that does not maximize the criterion. Check the criterion as well as convergence. The comparison with JICO 0.1 covers directions up to sign.

### Implementation

The fit result reports directions in consecutive target blocks of equal width.
The width is the largest fitted component count. Use direction_counts to read the
valid columns in each block. Unused columns contain NaN. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

For JICO 0.1 continuum, compare the columns of C up to sign for one to three components with `preset=jico_0_1`. The preset uses the package's Newton branch and stopping rule. When Newton fails near a pole, Methods brackets a root and checks the residual. JICO retains the last iterate. Held-out predictions are outside this comparison.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [JICO::continuum (directions C) 0.1](https://cran.r-project.org/package=JICO) using `preset="jico_0_1"`.


### API and bindings

**C ABI:** [`n4m_estimators_continuum_regression_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L127) · [`n4m_estimators_continuum_regression_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L124). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ContinuumRegression(*, n_components=2, alpha=0.5, root_stop='roundoff', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5319).

```python
from n4m.roles import ContinuumRegression

model = ContinuumRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_continuum_regression(n_components = 2L, alpha = 0.5, root_stop = "roundoff", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1455).

```r
library(n4m)
spec <- n4m_continuum_regression()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.regularized.continuum_regression');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`ContinuumRegression.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5647).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ContinuumRegression();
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
let id = "models.regularized.continuum_regression";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`continuum_regression(X, y, *, alpha: float = 0.5, n_components: int = 2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8869). Import it with `from n4m.estimators.regression.latent import continuum_regression`. It has the parameters of this signature and not those of the table.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)