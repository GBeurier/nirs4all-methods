# `aom_pls` — AOM-PLS (global adaptive operator selection)

_Group_: **Adaptive** · _Registry tolerance_: `1e-08`
 · **Original Methods operation**

## Description

Choose a single spectral preprocessing operator and a PLS model size together by cross-validation.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `max_components` | `int` | `15` | Largest PLS component count evaluated for each operator. The default, 15, is the setting of the AOM paper. The bound is reduced to the rows of the smallest training fold minus one, and to the number of wavelengths. Minimum `1`. |
| `op_kinds` | `int_array` | `[0, 8, 8, 9, 9, 9, 7, 7, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. The default is the compact list of the AOM paper: identity, Savitzky-Golay smoothing (window 11 degree 2, window 21 degree 3), first derivatives of the same two filters, a second derivative (window 11 degree 2), linear and quadratic detrending, and a finite difference. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 2, 4, 7, 10, 13, 14, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `cv` | `int` | `5` | Number of folds shared by all operator and component candidates. The default, five, is the setting of the AOM paper. Minimum `2`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. arXiv:2605.13587. https://arxiv.org/abs/2605.13587.

### Mathematical principle

Fit PLS for each operator in the bank and score each allowable component prefix. Refit the operator and prefix with the lowest mean fold RMSE on the full calibration set. The default bank contains nine operators. PLS centres the predictors and the responses and never scales them, during the search and in the final fit.

For candidate transform $A_b$ and component count $a$, let $\hat y_{ir,-f}(b,a)$ be the prediction for row $i$ and response $r$ from the model fitted without fold $f$. Choose the pair minimizing $F^{-1}\sum_{f=1}^F\sqrt{\sum_{i\in f}\sum_{r=1}^q(y_{ir}-\hat y_{ir,-f}(b,a))^2/(n_f q)}$, where $n_f$ is the fold size, $F$ is the number of folds and $q$ is the number of responses.

### Appropriate uses

Choose a single spectral preprocessing operator and a PLS model size together by cross-validation.

Use when an interpretable, single-preprocessing calibration is needed. Compare candidates on the same folds and estimate the performance of the entire search on independent data or outer folds.

### Limits and validation

The score is the arithmetic mean of the fold RMSEs.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

See `cpp/src/core/aom_selection.cpp`.

The default bank contains the nine operators of Beurier et al. (2026). With $B$ operators and $F$ folds the search fits $BF$ SIMPLS models, reusing each fit for all component counts. By default this gives 45 fits before the final refit.

### Sources and provenance

Current implementation: [cpp/src/core/aom_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp).


### API and bindings

**C ABI:** [`n4m_model_selection_aom_pls_result_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L189) · [`n4m_model_selection_aom_pls_result_get_best_score`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L199) · [`n4m_model_selection_aom_pls_result_get_coefficients`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L214) · [`n4m_model_selection_aom_pls_result_get_input_coefficients`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L217) · [`n4m_model_selection_aom_pls_result_get_intercept`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L220) · [`n4m_model_selection_aom_pls_result_get_max_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L193) · [`n4m_model_selection_aom_pls_result_get_n_operators`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L191) · [`n4m_model_selection_aom_pls_result_get_operator_kinds`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L202) · [`n4m_model_selection_aom_pls_result_get_operator_scores`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L205) · [`n4m_model_selection_aom_pls_result_get_predictions`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L211) · [`n4m_model_selection_aom_pls_result_get_rmse_curves`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L208) · [`n4m_model_selection_aom_pls_result_get_selected_n_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L197) · [`n4m_model_selection_aom_pls_result_get_selected_operator_index`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L195) · [`n4m_model_selection_aom_pls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L179). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMPLS(*, max_components=15, op_kinds=(0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets=(0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params=(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), cv=5, center_x=True, center_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L413).

```python
from n4m.roles import AOMPLS

model = AOMPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_pls(max_components = 15L, op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), cv = 5L, center_x = TRUE, center_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L621).

```r
library(n4m)
spec <- n4m_aom_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L391).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMPLS();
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
let id = "aom_pop.aom_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_global_select(X, y, *, max_components: int = 15, operators=None, cv: int = 5, fold_ids=None, center_x: bool | None = None, center_y: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6155). Import it with `from n4m.model_selection.aom_search import aom_global_select`. It has the parameters of this signature and not those of the table.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)