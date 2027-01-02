# `dynamic_pls` — n4m.estimators.regression.latent.dynamic_pls

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.dynamic_pls` · _Catalog id_: `models.pls.dynamic_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`DynamicPLS(*, n_components=2, lags=1, scale=True, tol=1e-12, max_iter=1000)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4749).

```python
from n4m.roles import DynamicPLS

result = DynamicPLS().run(X, y, X_target=X_target)
```

Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**R (source-verified):** [`n4m_dynamic_pls(n_components = 2L, lags = 1L, scale = TRUE, tol = 1e-12, max_iter = 1000L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1367).

```r
library(n4m)
spec <- n4m_dynamic_pls()
result <- n4m_run(spec, X_train, y = y_train, X_target = X_target)
```

Use training spectra and their measured responses. Supply target spectra on the same grid. Keep each sequence in time order.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('models.pls.dynamic_pls', X_train, struct(), X_target, y_train);
```

Use training spectra and their measured responses. Supply target spectra on the same grid. Keep each sequence in time order.

**JavaScript / WASM (source-verified):** [`DynamicPLS.run(X, y, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5098).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.DynamicPLS().run(X, y, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y. Use calibration spectra in X and new spectra in X_target.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "models.pls.dynamic_pls";
let inputs = FitInputs::new(x).y(y).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let predictions = result.double_matrix("predictions")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Use new samples with the same columns in x_target.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of dynamic factors fitted sequentially. Minimum `1`. |
| `lags` | `int` | `1` | Number of preceding observations in addition to the current one. Minimum `0`. |
| `scale` | `bool` | `true` | Divide centered predictors and responses by training sample standard deviations. |
| `tol` | `double` | `1e-12` | Maximum absolute change of response scores and normalized lag weights at convergence. Minimum `0.0`. |
| `max_iter` | `int` | `1000` | Outer iteration limit per factor. Nonconverged fits are refused. Minimum `1`. |

## Explanations

### Bibliographic source

Dong and Qin (2015). Dynamic-Inner Partial Least Squares for Dynamic Data Modeling. [Table 1](https://skoge.folk.ntnu.no/prost/proceedings/adchem2015/media/papers/0234.pdf).

### Mathematical principle

Estimate a predictor direction shared by all lags and a lag direction by alternating normalized covariance updates. Fit a least-squares inner model and remove the explained score contributions.

Let $s$ be `lags`, $Y_s$ the responses from row $s+1$ onward and $X_{s-i}$ the matching predictors delayed by $i$ rows. Alternate updates of unit vectors $q,w,\beta$ to maximize $q^\top Y_s^\top\sum_{i=0}^s\beta_i X_{s-i}w$. Set $t=Xw$ and form $T_s$ with the current score and its $s$ lags. Regress $Y_s q$ on $T_s$ to get $a=T_s^+Y_s q$. Subtract $T_s a q^\top$ from $Y_s$ and $tp^\top$ from X, where $p=X^\top t/(t^\top t)$.

### Appropriate uses

Model a time-ordered response using current and lagged latent spectral scores.

Supply a chronological calibration sequence and a separate chronological query sequence. Each must belong to a single run with uniform sampling intervals. Align labels to the current observation.

### Limits and validation

One independent sequence per input block. The first lags query observations supply history and have no prediction. No past responses are used as predictors.

### Implementation

The compact SVD solves the inner regression. The procedure returns coefficients in current-to-past order, an intercept, held-out predictions and zero-based row indices.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

Comparison with [trendfitter.models.DiPLS 0.0.6](https://pypi.org/project/trendfitter/0.0.6/).

## Catalog note

Input-only lagged inner regression. Returns predictions and row_indices for the target sequence starting at lags, plus coefficients and intercept. Rows before lags have no complete history.


_See also_: [methods index](index.md).