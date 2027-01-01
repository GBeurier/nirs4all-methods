# `aom_sweep` — n4m.model_selection.aom_search.aom_sweep

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_sweep` · _Catalog id_: `aom_pop.aom_sweep`

## API surface

**C ABI:** [`n4m_model_selection_aom_sweep_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L364). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMSweep(*, profile='compact', cv=5, ridge_lambdas=(0.01, 0.1, 1, 10), pls_components=(), heads='ridge', center_x=True, scale_x=True, center_y=True, scale_y=True, moment_policy='auto')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L812).

```python
from n4m.roles import AOMSweep

model = AOMSweep()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_sweep(profile = "compact", cv = 5L, ridge_lambdas = c(0.01, 0.1, 1.0, 10.0), pls_components = c(), heads = "ridge", center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, moment_policy = "auto")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L645).

```r
library(n4m)
spec <- n4m_aom_sweep()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_sweep');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMSweep.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L804).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMSweep();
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
let id = "aom_pop.aom_sweep";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_sweep_run(X, y, *, profile: str | int = 'compact', cv: int = 5, fold_ids=None, ridge_lambdas=(0.01, 0.1, 1.0, 10.0), pls_components=None, heads=('ridge',), center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None, moment_policy: str | int = 'auto', pls_score_mode: str | int = 'cv', score_only: bool = False, cuda_pls_parallel_folds: bool | None = None, cuda_pls_min_device_features: int | None = None, cuda_pls_many_batched: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6404). Import it with `from n4m.model_selection.aom_search import aom_sweep_run`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `profile` | `enum` | `"compact"` | Compact bank with 12 chains or wide bank with 31 chains. Values are `compact`, `wide`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `ridge_lambdas` | `double_array` | `[0.01, 0.1, 1.0, 10.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `pls_components` | `int_array` | `[]` | Candidate numbers of PLS components to evaluate. Minimum `1`. |
| `heads` | `enum` | `"ridge"` | Regression head or family of regression heads to evaluate. Values are `ridge`, `pls`, `ridge_pls`. |
| `center_x` | `bool` | `true` | Subtract calibration predictor means before fitting. |
| `scale_x` | `bool` | `true` | Divide each centred output column of the chain by its training standard deviation (divisor n for ridge and n−1 for PLS). |
| `center_y` | `bool` | `true` | Subtract calibration response means before fitting. |
| `scale_y` | `bool` | `true` | For PLS, divide centred responses by their sample standard deviations (divisor n−1). Ridge predictions are unchanged by response scaling. |
| `moment_policy` | `enum` | `"auto"` | Controls use of cross-product summaries when scoring eligible linear calibrations. Values are `auto`, `materialized`, `force`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

The compact bank includes identity, linear and quadratic detrending, Savitzky–Golay smoothing (5, 2) and (7, 2), first derivative (7, 2), second derivative (11, 2), Norris–Williams (5, 5, 1) and first difference. Savitzky–Golay pairs give window length in channels and polynomial degree. Three chains combine operations. Linear detrending precedes either the first derivative or Norris–Williams. Smoothing (5, 2) precedes first difference.

For $n$ rows and $q$ responses, minimize $\sqrt{\sum_f\lVert r_f\rVert^2/(nq)}$ over chains and model settings. Here $r_f$ contains the held-out residuals of fold $f$. Refit the winner on all rows.

### Appropriate uses

Identify a linear preprocessing and regression configuration from a predefined candidate bank.

A bounded, reproducible comparison of the built-in strict-linear AOM chain bank with Ridge and compatible PLS heads.

The bank is finite and profile-defined rather than an arbitrary chain search. Candidate selection requires an outer evaluation, and results are comparable only under the same profile, folds, head mask, and preprocessing scope.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.model_selection.aom_search.aom_sweep_run`; C ABI `n4m_model_selection_aom_sweep_run`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_sweep.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_search.py

## Catalog note

The compact bank has 12 chains. The wide bank has 31. Use the same folds to compare their scores.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_sweep_timing.py`


_See also_: [methods index](index.md).