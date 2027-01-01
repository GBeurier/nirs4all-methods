# `cppls` — Canonical Powered PLS (CPPLS)

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference** (R pls::cppls with lower = upper = gamma)

## Description

Extract canonical predictor–response directions for multivariate spectral calibration.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `gamma` | `double` | `0.5` | Balance between the standard deviation of a predictor (toward 0) and its correlation with the responses (toward 1). 0.5 weights by the covariance: with one response this is PLS1. Minimum `0.0`. Maximum `1.0`. |
| `preset` | `enum` | `"none"` | The pls_2_8_5 preset uses the responses without centring them in the canonical step, as the R package does. Values are `none`, `pls_2_8_5`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `pls_2_8_5` | pls 2.8.5 cppls (responses not centred in the canonical step) | `canonical_responses=as_given` | — |

## Explanations

### Bibliographic source

Indahl, U. G., Liland, K. H. & Næs, T. (2009). *Canonical partial least squares---a unified PLS approach to classification and regression problems*. Journal of Chemometrics 23(9--10), 495--504. DOI [10.1002/cem.1243](https://doi.org/10.1002/cem.1243).

### Mathematical principle

Centre the predictor and response columns, weight the predictors by powers of their correlation with the responses and of their standard deviation, and deflate the predictor block after each component. With several responses, a canonical correlation combines the weights of the responses into one direction. The response block stays fixed during component extraction.

For predictor $j$ and response $k$, with correlation $c_{jk}$ and standard deviation $s_j$ in the current residual, each divided by its largest absolute value, the candidate weight is $\operatorname{sign}(c_{jk})|c_{jk}|^{\gamma/(1-\gamma)}s_j^{(1-\gamma)/\gamma}$. At $\gamma=1/2$ it is proportional to the covariance. At $\gamma=0$ only the largest $s_j$ keeps a weight, at $\gamma=1$ only the largest $|c_{jk}|$. With one response the candidate column is the loading weight. With several, the columns $W_0$ are combined by the first canonical weights of $X_aW_0$ against the centred $Y$.
If $t_a$ is predictor score $a$ and $p_a=X_a^\top t_a/(t_a^\top t_a)$ its loading, deflate $X_{a+1}=X_a-t_ap_a^\top$ from centred predictor residual $X_a$. The centred response stays fixed.

### Appropriate uses

Extract canonical predictor–response directions for multivariate spectral calibration.

Use for continuous or indicator-coded responses when a canonical extraction of shared predictor–response directions is useful. Compare predictive performance under the same calibration scaling and fold design.

### Limits and validation

With one response, predictions agree with R pls 2.8.5 `cppls(lower = gamma, upper = gamma)` within 2e-14 for gamma from 0 to 1. With several responses and gamma strictly between 0 and 1, the canonical step of R uses the responses without centring them, so a constant added to a response changes its fit. The default centres them, as published, and agrees with R on responses centred beforehand; `preset=pls_2_8_5` agrees with R on the responses as given. With three responses the predictions agree within 2e-12 at gamma = 0, 0.3, 0.5, 0.8 and 1. At gamma = 0.1 the canonical step is ill conditioned: the gap to R reaches 4e-7, while against a 60-digit computation R is off by 5e-7 and this model by 2e-7. When the predictor residual has a lower rank than the number of responses, the fitted values agree but the coefficients are not unique and can differ.

### Implementation

The fit uses one fixed value of `gamma`. The two endpoints retain directions with maximal spread or absolute correlation.

For R pls 2.8.5 `cppls`, set `lower = upper = gamma`. With several responses and $0<\gamma<1$, `preset="pls_2_8_5"` uses uncentred responses in the canonical step. By default the fit uses centred responses.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with R pls::cppls with lower = upper = gamma.


### API and bindings

**C ABI:** [`n4m_estimators_cppls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L68). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CPPLS(*, n_components=2, gamma=0.5, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4650).

```python
from n4m.roles import CPPLS

model = CPPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_cppls(n_components = 2L, gamma = 0.5, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1341).

```r
library(n4m)
spec <- n4m_cppls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.cppls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`CPPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4989).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CPPLS();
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
let id = "models.pls.cppls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`cppls(X, y, *, gamma: float = 0.5, n_components: int = 2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8660). Import it with `from n4m.estimators.regression.latent import cppls`. It has the parameters of this signature and not those of the table.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)