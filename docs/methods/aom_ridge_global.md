# `ridge_global` — n4m.model_selection.aom_search.ridge_global

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.ridge_global` · _Catalog id_: `aom_pop.ridge_global`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMRidgeGlobal(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), cv=5, ridge_lambdas=(0.0001, 0.01, 1, 100), center_x=True, scale_x=True, center_y=True, scale_y=True, moment_policy='auto')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1117).

```python
from n4m.roles import AOMRidgeGlobal

model = AOMRidgeGlobal()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge_global(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), cv = 5L, ridge_lambdas = c(0.0001, 0.01, 1.0, 100.0), center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, moment_policy = "auto")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L703).

```r
library(n4m)
spec <- n4m_ridge_global()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.ridge_global');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMRidgeGlobal.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1131).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRidgeGlobal();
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
let id = "aom_pop.ridge_global";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_ridge_global(X, y, *, operators=None, cv: int = 5, fold_ids=None, ridge_lambdas=(0.0001, 0.01, 1.0, 100.0), center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None, moment_policy: str | int = 'auto')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6789). Import it with `from n4m.model_selection.aom_search import aom_ridge_global`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `ridge_lambdas` | `double_array` | `[0.0001, 0.01, 1.0, 100.0]` | Ridge penalty strengths compared for each candidate preprocessing view. Minimum `0.0`. |
| `center_x` | `bool` | `true` | Subtract calibration predictor means before fitting. |
| `scale_x` | `bool` | `true` | Divide each centred output column by its training standard deviation (divisor n). |
| `center_y` | `bool` | `true` | Subtract calibration response means before fitting. |
| `scale_y` | `bool` | `true` | Does not change the result. With a fixed penalty, ridge coefficients follow the scale of the response, so the fit never scales it. |
| `moment_policy` | `enum` | `"auto"` | Controls use of cross-product summaries when scoring eligible linear calibrations. Values are `auto`, `materialized`, `force`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). Section 3.3 describes AOM-Ridge.

### Mathematical principle

Treat each declared strict AOM operator as a one-step chain, choose the operator and positive Ridge penalty by CV RMSE, then export the selected linear predictor in original input coordinates.

Compare pairs $(A_b,\lambda)$ of a fixed spectral transform and a positive ridge penalty by validation RMSE. The chosen ridge fit is based on the single transformed view $XA_b^\top$ for the calibration spectra $X$.

### Appropriate uses

Select one preprocessing view and ridge penalty for the entire spectral calibration.

Use this model to select a single operator. Section 3.3 of Beurier et al. (2026) describes AOM-Ridge. The defaults here use a different operator bank, standardize columns after transformation and test four fixed penalties. Set `scale_x=False` for the unscaled kernel. The paper uses 50 penalties relative to the kernel.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.model_selection.aom_search.aom_ridge_global` and `AOMRidgeGlobalRegressor`; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_search.py

## Qualification

Comparison with sklearn GridSearchCV over identity, finite difference and Ridge.

## Catalog note

Use `scale_x=False` to preserve the relative scales of the transformed columns.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_ridge_global_timing.py`


_See also_: [methods index](index.md).