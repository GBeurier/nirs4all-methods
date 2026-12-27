# `robust_hpo` — n4m.model_selection.aom_search.robust_hpo

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.robust_hpo` · _Catalog id_: `aom_pop.robust_hpo`

## API surface

**C ABI (ABI 2):** [`n4m_model_selection_robust_hpo_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L469). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMRobustHPO(*, profile='compact', cv=5, heads='ridge_pls')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1308).

```python
from n4m.roles import AOMRobustHPO

model = AOMRobustHPO()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_robust_hpo(profile = "compact", cv = 5L, heads = "ridge_pls")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L707).

```r
library(n4m)
spec <- n4m_robust_hpo()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.robust_hpo');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMRobustHPO.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1294).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRobustHPO();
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
let id = "aom_pop.robust_hpo";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_robust_hpo(X, y, *, profile: str | int = 'compact', cv: int = 5, heads=('ridge', 'pls'))`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L9023). Import it with `from n4m.model_selection.aom_search import aom_robust_hpo`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `profile` | `enum` | `"compact"` | Preset governing which preprocessing chains are included in the search. Values are `compact`, `wide`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `heads` | `enum` | `"ridge_pls"` | Regression head or family of regression heads to evaluate. Values are `ridge`, `pls`, `ridge_pls`. |

## Explanations

### Bibliographic source

No single canonical paper defines this ABI-2 compact/wide screen. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

Evaluate a finite bank of strict-linear spectral chains with Ridge and/or PLS heads by contiguous-fold CV RMSE, select the minimum-score tuple, refit on all calibration rows, and fold its linear coefficients back to the original feature space.

### Appropriate uses

Fast, reproducible comparison of a declared preprocessing bank when the final model must remain a replayable linear predictor.

### Limits and validation

Candidate selection must be nested inside external validation. Native v1 excludes stateful, sample-fitted, nonlinear, and source-routed transformations; a CUDA build does not make the complete candidate bank a fused GPU search.

### Implementation

`n4m.model_selection.aom_search.aom_robust_hpo` and `AOMRobustHPOSweepRegressor`; C ABI `n4m_model_selection_robust_hpo_fit`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_robust_hpo.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_method_result.cpp

## Catalog note

Native strict-linear AOM robust-HPO screen over compact/wide preprocessing banks and Ridge/PLS heads. Compact has 12 chains; wide has 31 strict-linear chains, including Gaussian, FCK and Whittaker variants. Exposes input_coefficients plus intercept for replay in original feature space and backs NativeAOMRobustHPORegressor. Builds in CPU and CUDA-enabled libn4m configurations; native v1 is not the fused batched GPU grinder.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_robust_hpo_timing.py`


_See also_: [methods index](index.md).