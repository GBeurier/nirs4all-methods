# `scars_select` — SCARS — Stability-CARS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Select wavelengths whose regression coefficients remain large and stable across Monte Carlo calibrations.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_folds` | `int` | `5` | Number of cross-validation folds used inside the selector. Minimum `2`. |
| `pretreatment` | `enum` | `"center"` | Centre or autoscale the calibration block. Values are `center`, `autoscaling`. |
| `n_loops` | `int` | `50` | Number of outer rounds of competitive variable reduction. Minimum `2`. |
| `n_monte_carlo` | `int` | `100` | Number of resampled fits estimating coefficient variation in an outer round. Minimum `2`. |
| `sample_ratio` | `double` | `0.7` | Fraction strictly between zero and one. Each subsample must have at least three rows. |
| `lv_rule` | `enum` | `"one_sd"` | With `one_sd`, choose the smallest component count whose mean squared CV error is at most the minimum plus the sample standard deviation of the individual squared errors at that minimum (divisor n − 1). With `minimum`, take the first minimum. Values are `one_sd`, `minimum`. |
| `cv_order` | `enum` | `"sorted"` | Ordering of calibration observations before assigning cross-validation segments. Values are `sorted`, `random`, `original`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Zheng, K., Li, Q., Wang, J., Geng, J., Cao, P., Sui, T., Wang, X. & Du, Y. (2012). *Stability competitive adaptive reweighted sampling (SCARS) and its applications to multivariate calibration of NIR spectra*. Chemometrics and Intelligent Laboratory Systems 112, 48–54. DOI [https://doi.org/10.1016/j.chemolab.2012.01.002](https://doi.org/10.1016/j.chemolab.2012.01.002).

### Mathematical principle

The stability path already scores the newly sampled subset including the last one. See [Zheng et al. (2012)](https://www.sciencedirect.com/science/article/pii/S0169743912000032). Each of the `n_loops` loops (N) fits PLS on `n_monte_carlo` random subsets of floor(n · `sample_ratio`) rows. The stability of variable j is |mean(b_j)| / sd(b_j) over these fits. Enforced selection keeps the K = round(p r_i) most stable variables, with r_i = a e^(−k i) for i = 1..N, a = (p/2)^(1/(N−1)) and k = ln(p/2)/(N−1), so r_1 = 1 and r_N = 2/p. Adaptive reweighted sampling then draws p indices with replacement, weighted by stability, and their distinct values form the loop's subset. Each subset is cross-validated as in CARS (`n_folds`, `cv_order`, `lv_rule`); the selection is the subset of the first minimum RMSECV.

Divide the absolute mean coefficient in original units by its sample standard deviation over the Monte Carlo fits (divisor M − 1 for M fits). Constant predictors have zero coefficients and zero stability. A constant nonzero coefficient or an entirely zero stability vector stops the fit.

### Appropriate uses

Select wavelengths whose regression coefficients remain large and stable across Monte Carlo calibrations.

### Limits and validation

CARS with coefficient stability over Monte Carlo fits, rather than coefficient magnitude, as the competition weight.

The paper leaves choices about scheduling and defaults open. The lowest observed RMSECV over the search can be optimistic.

### Implementation

The calculation is implemented in `cpp/src/core/scars_selection.cpp`. No published implementation was verified for this procedure.

### Sources and provenance

Current implementation: [cpp/src/core/scars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/scars_selection.cpp).


### API and bindings

**C ABI:** [`n4m_feature_selection_scars_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L226) · [`n4m_feature_selection_scars_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L700). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SCARS(*, n_components=2, n_folds=5, pretreatment='center', n_loops=50, n_monte_carlo=100, sample_ratio=0.7, lv_rule='one_sd', cv_order='sorted', seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9306).

```python
from n4m.roles import SCARS

model = SCARS()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_scars(n_components = 2L, n_folds = 5L, pretreatment = "center", n_loops = 50L, n_monte_carlo = 100L, sample_ratio = 0.7, lv_rule = "one_sd", cv_order = "sorted", seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2089).

```r
library(n4m)
spec <- n4m_scars()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.scars');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`SCARS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9475).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SCARS();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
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
let id = "selection.scars";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)