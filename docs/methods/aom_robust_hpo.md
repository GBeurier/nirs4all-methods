# `robust_hpo` — n4m.model_selection.aom_search.robust_hpo

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.robust_hpo` · _Catalog id_: `aom_pop.robust_hpo`

## API surface

**C ABI:** [`n4m_model_selection_robust_hpo_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L469). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMRobustHPO(*, profile='compact', cv=5, heads='ridge_pls')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1302).

```python
from n4m.roles import AOMRobustHPO

model = AOMRobustHPO()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_robust_hpo(profile = "compact", cv = 5L, heads = "ridge_pls")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L729).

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

**JavaScript / WASM (source-verified):** [`AOMRobustHPO.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1288).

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

**Python function:** [`aom_robust_hpo(X, y, *, profile: str | int = 'compact', cv: int = 5, heads=('ridge', 'pls'))`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L9035). Import it with `from n4m.model_selection.aom_search import aom_robust_hpo`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `profile` | `enum` | `"compact"` | Preset governing which preprocessing chains are included in the search. Values are `compact`, `wide`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `heads` | `enum` | `"ridge_pls"` | Regression head or family of regression heads to evaluate. Values are `ridge`, `pls`, `ridge_pls`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

The fixed ridge penalties are 1e-4, 0.01, 1 and 100. PLS tests 2, 4 and 8 components, plus 12 in the wide profile. Spectra are centred without scaling, so the penalties depend on the units of X. The search uses ordinary RMSE, with no robust weighting. It refits the winning model on all training rows.

Compare candidate configurations using the arithmetic mean of their contiguous-fold RMSEs. Candidate restrictions bound the search space and can exclude a better calibration outside the bank.

### Appropriate uses

Select a spectral preprocessing and model configuration by a declared calibration search.

Use for a bounded search in which all candidates can be compared on the same contiguous folds. Interpret the selected candidate using outer validation or an independent test set.

### Limits and validation

Folds are contiguous. Shuffle independent samples first if sorted by response.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.model_selection.aom_search.aom_robust_hpo` and `AOMRobustHPOSweepRegressor`; C ABI `n4m_model_selection_robust_hpo_fit`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_robust_hpo.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_method_result.cpp

## Catalog note

The search compares fixed grids. Its loss is ordinary RMSE and gives no special protection against outliers.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_robust_hpo_timing.py`


_See also_: [methods index](index.md).