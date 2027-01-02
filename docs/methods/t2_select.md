# `t2_select` — Hotelling T² loading selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Select wavelengths with large score-space contributions while tuning the cutoff by prediction error.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `alpha_thresholds` | `double_array` | `[0.2, 0.15, 0.1, 0.05, 0.01]` | Sequence of significance levels (α) defining the T² acceptance regions to sweep. |
| `ratio` | `double` | `0.75` | Fraction of rows used for calibration, strictly between zero and one. The number of rows rounds down. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T. (2016). *Hotelling T² based variable selection in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 154, 23–28. DOI [10.1016/j.chemolab.2016.03.001](https://doi.org/10.1016/j.chemolab.2016.03.001).

### Mathematical principle

Randomly split rows into calibration and test sets. Use at least five predictors, ten calibration rows and one test row. Select the PLS component count A by ten-fold cross-validation on the calibration rows. For each of the p variables compute the squared Mahalanobis distance of its loading weights from their mean using their sample covariance (divisor p − 1). A singular covariance stops the fit.

For each $\alpha$, compare $T^2$ with $((p-1)^2/p) F^{-1}_{\mathrm{Beta}(A/2,(p-A-1)/2)}(1-\alpha)$. For $A=p-1$ use 1 for the quantile. Round both values to two decimals. Keep variables strictly above the limit, or the five largest if fewer pass. Choose components again by cross-validation for each subset. Return the subset at the first minimum test RMSE.

### Appropriate uses

Select wavelengths with large score-space contributions while tuning the cutoff by prediction error.

### Limits and validation

Use an independent calibration-internal test split to select the cutoff, and evaluate the selected model on data excluded from the cutoff search.

The test set chooses the cutoff. Evaluate the final model on separate observations.

### Implementation

The calculation is implemented in `cpp/src/core/t2_selection.cpp`.

The comparison with plsVarSel 0.10.0 `T2_pls` uses identical calibration and test rows and the same CV folds.

### Sources and provenance

Current implementation: [cpp/src/core/t2_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/t2_selection.cpp).

## Qualification

Comparison with [plsVarSel::T2_pls 0.10.0](https://rdrr.io/cran/plsVarSel/man/T2_pls.html).

**Compared outputs**  
Minimum-error and minimum-set variable indices and their reported test RMSE.

`benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`


### API and bindings

**C ABI:** [`n4m_feature_selection_t2_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L359) · [`n4m_feature_selection_t2_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L779). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`T2(*, n_components=10, alpha_thresholds=(0.2, 0.15, 0.1, 0.05, 0.01), ratio=0.75, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9009).

```python
from n4m.roles import T2

model = T2()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_t2(n_components = 10L, alpha_thresholds = c(0.2, 0.15, 0.1, 0.05, 0.01), ratio = 0.75, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2123).

```r
library(n4m)
spec <- n4m_t2()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.t2');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`T2.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9721).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.T2();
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
let id = "selection.t2";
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