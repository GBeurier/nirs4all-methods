# `calibration` — n4m.model_selection.aom_calibration.calibration

_Namespace_: **`n4m.model_selection.aom_calibration`** · _Fully-qualified_: `n4m.model_selection.aom_calibration.calibration` · _Catalog id_: `aom_pop.calibration`

## API surface

**C ABI (ABI 2):** [`n4m_model_selection_aom_calibration_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L518) · [`n4m_model_selection_aom_calibration_predict`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L525). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMCalibration(*, head='pls', fast=False, max_components=25, alphas=(), cv=3, branches=(0, 1, 2), max_depth=1, rank=200)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L874).

```python
from n4m.roles import AOMCalibration

model = AOMCalibration()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_calibration(head = "pls", fast = FALSE, max_components = 25L, alphas = c(), cv = 3L, branches = c(0L, 1L, 2L), max_depth = 1L, rank = 200L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L631).

```r
library(n4m)
spec <- n4m_calibration()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.calibration');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMCalibration.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L853).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMCalibration();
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
let id = "aom_pop.calibration";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`AOMPLSRegressor()`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_calibration.py#L297). Import it with `from n4m.model_selection.aom_calibration import AOMPLSRegressor`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `head` | `enum` | `"pls"` | Regression head fitted after the selected preprocessing. Values are `pls`, `ridge`. |
| `fast` | `bool` | `false` | Screen the candidate space using the accelerated calibration search. |
| `max_components` | `int` | `25` | Largest PLS rank considered during calibration. Minimum `1`. |
| `alphas` | `double_array` | `[]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `cv` | `int` | `3` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `branches` | `int_array` | `[0, 1, 2]` | Raw or scatter-corrected calibration branches eligible for comparison. Minimum `0`. Maximum `2`. |
| `max_depth` | `int` | `1` | Largest number of successive preprocessing operations explored in one chain. Minimum `1`. Maximum `3`. |
| `rank` | `int` | `200` | Rank of the reduced representation used by the accelerated search. It is read only with `fast=True`. Minimum `1`. |

## Explanations

### Bibliographic source

No canonical publication defines this complete ABI-2 calibration protocol. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

Evaluate the declared raw, SNV, and MSC branches fold-locally with the strict10 operator bank, select the branch, chain, and PLS component or Ridge penalty by training-fold RMSE, then refit the selected configuration on every calibration row.

### Appropriate uses

Reproducible global or screened AOM calibration when branch state, candidate identity, and the final refit must share one versioned native contract.

### Limits and validation

The fast protocol screens candidates and does not prove that discarded candidates are inferior. Selection scores require an outer assessment, and sample-adaptive SNV or MSC branches cannot be reduced to one raw-input affine map.

### Implementation

`n4m.model_selection.aom_calibration` exposes the global and Fast AOM PLS/Ridge estimators; C ABI `n4m_model_selection_aom_calibration_fit` and `n4m_model_selection_aom_calibration_predict`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_calibration.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_aom_calibration.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_calibration.py

## Qualification

The primary reference uses scipy.signal + sklearn GridSearchCV with SVD Ridge (composed stock primitives).
Raw one-stage ten-view grid, two penalties, mean validation RMSE and full-fit predictions.

## Catalog note

Versioned strict10 native global/Fast PLS and Ridge branch-CV protocols. Also exposes AOMRidgeRegressor, FastAOMPLSRegressor and experimental FastAOMRidgeRegressor. See docs/methods/aom_calibration.md.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_calibration_contract.py`


_See also_: [methods index](index.md).