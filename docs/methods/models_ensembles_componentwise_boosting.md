# `componentwise_boosting` — n4m.ensemble.componentwise_boosting

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.componentwise_boosting` · _Catalog id_: `models.ensembles.componentwise_boosting`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`ComponentwiseBoosting(*, constant_feature='center', zero_scale='exact', center=True, nu=0.1, mstop=100, offset=(), preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4142).

```python
from n4m.roles import ComponentwiseBoosting

model = ComponentwiseBoosting()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_componentwise_boosting(constant_feature = "center", zero_scale = "exact", center = TRUE, nu = 0.1, mstop = 100L, offset = c(), preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1243).

```r
library(n4m)
spec <- n4m_componentwise_boosting()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.ensembles.componentwise_boosting');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`ComponentwiseBoosting.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4480).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ComponentwiseBoosting();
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
let id = "models.ensembles.componentwise_boosting";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `constant_feature` | `enum` | `"center"` | Center all columns or preserve a unique nonzero constant as an intercept learner when centering. Values are `center`, `intercept`. |
| `zero_scale` | `enum` | `"exact"` | Retain the exact predictor norm or replace norms with squared value below machine epsilon by one. Values are `exact`, `unit`. |
| `center` | `bool` | `true` | Subtract calibration wavelength means before fitting the learners, subject to the constant_feature rule. |
| `nu` | `double` | `0.1` | Fraction of the selected least-squares update added at each stage. The valid interval is (0, 1]. Minimum `0.0`. Maximum `1.0`. |
| `mstop` | `int` | `100` | Number of boosting steps. Zero retains the initial constant prediction. Minimum `0`. |
| `offset` | `double_array` | `[]` | A single starting prediction. An empty array uses the calibration response mean. |
| `preset` | `enum` | `"none"` | mboost retains a unique nonzero intercept column and guards small norms. Without centering use zero_scale=unit alone. Values are `none`, `mboost`. |

### Generic estimator API

Python uses the generic regressor.

```python
from n4m.roles import ComponentwiseBoosting

model = ComponentwiseBoosting(mstop=30, nu=0.1).fit(X_train, y_train)
y_hat = model.predict(X_test)
```

In R, pass `n4m_componentwise_boosting()` to `n4m_estimator_fit()` and call `predict()`.
C callers use the [generic estimator API](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h)
with method ID `models.ensembles.componentwise_boosting`. Fitted state supports N4ME export and import.

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `mboost` | mboost 2.9-11 glmboost (bols). With center=false pass only zero_scale=unit. | `constant_feature=intercept`, `zero_scale=unit` | — |

## Explanations

### Bibliographic source

Bühlmann, P. & Yu, B. (2003). Boosting with the L2 loss: regression and classification.
Journal of the American Statistical Association 98(462), 324–339.
[DOI](https://doi.org/10.1198/016214503000125).

Hothorn, T., Bühlmann, P., Kneib, T., Schmid, M. & Hofner, B. (2010).
Model-based Boosting 2.0. Journal of Machine Learning Research 11(71), 2109–2113.
[Journal article](https://jmlr.org/papers/v11/hothorn10a.html).

### Mathematical principle

Begin with the training target mean or a scalar offset. At each step, fit a univariate least-squares model of the current residual for every wavelength. Select the wavelength with the smallest residual sum of squares and add a fraction of its fitted coefficient. Retain the accumulated coefficients and intercept.

Let $z_j$ denote calibration column $j$ after optional mean centering and let
$r^{(0)}=y-o$ for scalar offset $o$. At step $m$ choose the first channel attaining

$$
j_m=\arg\max_j\frac{\lvert z_j^\top r^{(m-1)}\rvert}{\lVert z_j\rVert_2}.
$$

Update its coefficient by $\nu z_{j_m}^\top r^{(m-1)}/\lVert z_{j_m}\rVert_2^2$
and subtract that fitted increment from the residual. With row vector $z$ on the
fitted wavelength grid, the final prediction is $o+z\beta^{(M)}$.

### Appropriate uses

Build a quantitative spectral calibration by incrementally adjusting the contribution of individual wavelength channels to a continuous response.

Use this regression when an early-stopped linear calibration is appropriate and a few wavelengths should enter first. Tune stopping and shrinkage inside calibration folds. Nearby correlated bands can enter in different orders across splits, even when they produce similar predictions.

### Limits and validation

Two spectral designs exercise centered and uncentered predictors, a unique constant column, and explicit offsets. Calibration and held-out predictions are compared at the same elementwise budget.

### Implementation

The generic regressor retains a fitted affine predictor. The mboost profile follows the Gaussian matrix API's single-constant-column handling and its norm floor.

The primary implementation is R mboost 2.9-11 glmboost with Gaussian loss, equal sample weights, matching center, nu, mstop and scalar offset.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/componentwise_boosting.cpp

## Qualification

Primary reference: mboost::glmboost 2.9-11.
Gaussian loss with equal sample weights and a scalar offset.

[Package source or manual](https://github.com/cran/mboost/blob/2.9-11/man/glmboost.Rd)

preset=mboost for centered designs and zero_scale=unit alone for uncentered designs. Gaussian; matching center, nu, mstop and scalar offset; [] means the calibration mean. 8/8 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.77636e-15 and relative 8.49237e-14.

Two 50 × 14 spectral calibrations, including an explicit intercept column, disabled centering and supplied scalar offsets.
Calibration and held-out predictions of the final affine predictor.

8/8 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.77636e-15 and relative 8.49237e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_componentwise_boosting`

## Catalog note

Univariate Gaussian regression with forward stagewise fitting of one spectral channel per iteration. The default uses centered predictors and the calibration target mean as the initial prediction.


_See also_: [methods index](index.md).