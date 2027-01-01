# `ridge` — n4m.estimators.regression.regularized.ridge

_Namespace_: **`n4m.estimators.regression.regularized`** · _Fully-qualified_: `n4m.estimators.regression.regularized.ridge` · _Catalog id_: `models.regularized.ridge`

## API surface

**C ABI:** [`n4m_estimators_ridge_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L177). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Ridge(*, alpha=1, center_x=True, scale_x=True, center_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5107).

```python
from n4m.roles import Ridge

model = Ridge()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge(alpha = 1.0, center_x = TRUE, scale_x = TRUE, center_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1413).

```r
library(n4m)
spec <- n4m_ridge()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.regularized.ridge');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Ridge.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5476).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Ridge();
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
let id = "models.regularized.ridge";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`ridge(X, y, *, alpha: float = 1.0, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8540). Import it with `from n4m.estimators.regression.regularized import ridge`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `alpha` | `double` | `1.0` | Nonnegative strength of the squared coefficient penalty. Minimum `0.0`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Divide each predictor by its training population standard deviation (divisor n). |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |

## Explanations

### Bibliographic source

Hoerl, A. E. & Kennard, R. W. (1970). *Ridge Regression: Biased Estimation for Nonorthogonal Problems*. Technometrics 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634.

### Mathematical principle

For a positive penalty $\lambda$, estimate $B=(X^\top X+\lambda I)^{-1}X^\top Y$. By default X is centred and divided by its population standard deviations (divisor $n$). Y is centred. The intercept is unpenalized. At `alpha=0`, SVD gives the minimum-norm least-squares solution in the fitted coordinates.

For centred $X,Y$ and coefficient matrix $B$, minimize $\|Y-XB\|_F^2+\lambda\|B\|_F^2$. The zero-penalty limit is least squares. The penalty is sensitive to predictor units.

### Appropriate uses

Stabilize regression on collinear wavelength intensities by shrinking the calibration coefficients.

Use ridge for strongly collinear spectra or after a linear combination of preprocessing operators.

The penalty changes with feature scale, so scaling belongs inside the fitting/CV protocol. Ridge retains all variables and its selected $\lambda$ requires outer validation for an unbiased performance estimate.

### Limits and validation

The penalty changes with feature scale, so scaling belongs inside the fitting/CV protocol. Ridge retains all variables and its selected $\lambda$ requires outer validation for an unbiased performance estimate.

### Implementation

`n4m.estimators.regression.regularized.ridge` and `RidgeRegressor`; C ABI `n4m_estimators_ridge_fit`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ridge.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/estimators/regression/regularized.py

## Qualification

Comparison with sklearn.linear_model.Ridge.

## Catalog note

The penalty applies to the scaled columns by default. Set scale_x=False to penalize coefficients in the original predictor units.

_Timing benchmark_: `benchmarks/cross_binding/bench_direct_moment_heads_timing.py`


_See also_: [methods index](index.md).