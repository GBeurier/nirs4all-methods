# `pop_pls` — POP-PLS (per-component operator selection)

_Group_: **Adaptive** · _Registry tolerance_: `1e-08`
 · **Original Methods operation**

## Description

Build a PLS calibration that can use a different spectral preprocessing operator at each component.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `max_components` | `int` | `15` | Maximum length of the greedy component path. The default, 15, is the setting of the AOM paper. The bound is reduced to the rows of the smallest training fold minus one, and to the number of wavelengths. The path ends earlier when the spectra hold no further component. Minimum `1`. |
| `op_kinds` | `int_array` | `[0, 8, 8, 9, 9, 9, 7, 7, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. The default is the compact list of the AOM paper: identity, Savitzky-Golay smoothing (window 11 degree 2, window 21 degree 3), first derivatives of the same two filters, a second derivative (window 11 degree 2), linear and quadratic detrending, and a finite difference. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 2, 4, 7, 10, 13, 14, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `cv` | `int` | `5` | Number of folds used to compare extensions and prefixes. The default, five, is the setting of the AOM paper. Minimum `2`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. arXiv:2605.13587. https://arxiv.org/abs/2605.13587.

### Mathematical principle

At each component, evaluate each operator on the current continuation by cross-validation and commit the best extension. Compare the resulting prefixes by cross-validation and retain the best prefix for the final fit. X and Y are always column-centred and remain unscaled in every fold and in the refit.

At step $a$, append the operator with the lowest mean fold RMSE for the extended model. For centred $X$ and score $t_a$, orthogonalize $p_a=X^\top t_a/(t_a^\top t_a)$ against $v_1,\ldots,v_{a-1}$ and normalize the remainder to obtain $v_a$. Update the cross-product by $S_a=(I-v_av_a^\top)S_{a-1}$, starting from $S_0=X^\top Y$. Refit the prefix with the lowest mean fold RMSE.

### Appropriate uses

Build a PLS calibration that can use a different spectral preprocessing operator at each component.

Use POP-PLS to study operator choice per component. The greedy search never revises a choice, so it can miss the best sequence. For prediction on similar data, prefer [AOM-PLS](aom_pls.md). In Supplement S7 of Beurier et al. (2026), POP-PLS had a median error 1.37 to 1.39 times that of AOM-PLS.

### Limits and validation

The score is the arithmetic mean of the fold RMSEs.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

See `cpp/src/core/aom_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/aom_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp).


### API and bindings

**C ABI:** [`n4m_model_selection_pop_pls_result_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L234) · [`n4m_model_selection_pop_pls_result_get_best_score`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L243) · [`n4m_model_selection_pop_pls_result_get_component_scores`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L252) · [`n4m_model_selection_pop_pls_result_get_coefficients`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L261) · [`n4m_model_selection_pop_pls_result_get_input_coefficients`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L264) · [`n4m_model_selection_pop_pls_result_get_intercept`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L267) · [`n4m_model_selection_pop_pls_result_get_max_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L239) · [`n4m_model_selection_pop_pls_result_get_n_operators`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L237) · [`n4m_model_selection_pop_pls_result_get_operator_kinds`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L246) · [`n4m_model_selection_pop_pls_result_get_predictions`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L258) · [`n4m_model_selection_pop_pls_result_get_prefix_scores`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L255) · [`n4m_model_selection_pop_pls_result_get_selected_n_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L241) · [`n4m_model_selection_pop_pls_result_get_selected_operator_indices`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L249) · [`n4m_model_selection_pop_pls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L224). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`POPPLS(*, max_components=15, op_kinds=(0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets=(0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params=(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), cv=5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L983).

```python
from n4m.roles import POPPLS

model = POPPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pop_pls(max_components = 15L, op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), cv = 5L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L693).

```r
library(n4m)
spec <- n4m_pop_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.pop_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`POPPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L980).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.POPPLS();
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
let id = "aom_pop.pop_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_per_component_select(X, y, *, max_components: int = 15, operators=None, cv: int = 5, fold_ids=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6182). Import it with `from n4m.model_selection.aom_search import aom_per_component_select`. It has the parameters of this signature and not those of the table.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)