# `pop_pls` — POP-PLS (per-component operator selection)

_Group_: **Adaptive** · _Registry tolerance_: `1e-08`
 · **Original Methods operation**

## Description

POP-PLS — per-component adaptive operator selection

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

POP-PLS (Per-Operator PLS) is the per-component ablation of AOM-PLS: each latent component may pick a *different* operator from the bank, rather than committing to one global operator. The setting is the same — centered $\mathbf{X} \in \mathbb{R}^{n\times p}$, response $\mathbf{Y}$, strict-linear bank $\{\mathbf{A}_b\}_{b=1}^{B}$, cross-covariance matrix $\mathbf{S} = \mathbf{X}^{\top}\mathbf{Y}$ — but the selection rule is local to each component.

**Per-component greedy selection.** Initialise $\mathbf{S}^{(0)} \leftarrow \mathbf{S}$. For $a = 1, \dots, K$:

1. **Score the bank** on the *current* deflated cross-covariance: for every $b$ evaluate the criterion $\mathcal{C}_a(b)$ of the SIMPLS-covariance step that would result from picking operator $b$ at component $a$ (covariance proxy $\lVert\mathbf{A}_b\mathbf{S}^{(a-1)}\rVert$, K-fold CV-RMSE on the resulting prefix, or approximate PRESS — same family of criteria as AOM-PLS).
2. **Pick the local minimiser** $b_a = \operatorname*{arg\,min}_b \mathcal{C}_a(b)$.
3. **Extract the component** $\mathbf{r}_a = \mathbf{u}_1\!\bigl(\mathbf{A}_{b_a}\mathbf{S}^{(a-1)}\bigr)$ in transformed space and lift it back through the *component-specific* adjoint:

$$\mathbf{z}_a \;=\; \mathbf{A}_{b_a}^{\top}\,\mathbf{r}_a, \qquad \mathbf{t}_a = \mathbf{X}\mathbf{z}_a.$$

4. **Deflate in the original space** so that the next component sees a residual cross-covariance free of $\mathbf{t}_a$:

$$\mathbf{S}^{(a)} \;=\; \bigl(\mathbf{I}_p - \mathbf{v}_a\mathbf{v}_a^{\top}\bigr)\mathbf{S}^{(a-1)}, \quad \mathbf{v}_a = \mathbf{p}_a / \lVert\mathbf{p}_a\rVert, \quad \mathbf{p}_a = \mathbf{X}^{\top}\mathbf{t}_a / \lVert\mathbf{t}_a\rVert^{2}.$$

**Closed-form coefficient.** With the selected sequence $(b_1, \dots, b_K)$ the model coefficients use exactly the same SIMPLS recovery formula as AOM-PLS, only with a *component-dependent* adjoint:

$$\mathbf{Z} = \bigl[\mathbf{A}_{b_1}^{\top}\mathbf{r}_1\;\cdots\;\mathbf{A}_{b_K}^{\top}\mathbf{r}_K\bigr], \qquad \mathbf{B} = \mathbf{Z}\bigl(\mathbf{P}^{\top}\mathbf{Z}\bigr)^{+}\mathbf{Q}^{\top}.$$

$\mathbf{B}$ lives in the original wavelength space, so — exactly as for AOM-PLS — predictions are a single dot product $\hat{\mathbf{Y}}(\mathbf{X}^{\star}) = \mathbf{X}^{\star}\mathbf{B}$, **with no preprocessing replay at predict time**. The relaxation buys wavelength-region adaptivity (the model can pick a smoother for one component and a derivative for the next), at the cost of $B$ extra cheap left actions per component.

### Appropriate uses

Population-based search over PLS model configurations when exhaustive enumeration is impractical.

### Limits and validation

Stochastic search has no guarantee of the global optimum and must evaluate candidates on leakage-free validation data.

### Implementation

`n4m_model_selection_pop_pls_select` via the Python/R/MATLAB dispatchers. Uses the same compact strict-linear bank as AOM-PLS; the per-component greedy is implemented in `select_per_component` (`aom_nirs/pls/selection.py`). The original Methods selection is qualified by controlled operator-ranking and held-out fit cases.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_model_selection_pop_pls_result_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L234) · [`n4m_model_selection_pop_pls_result_get_best_score`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L243) · [`n4m_model_selection_pop_pls_result_get_component_scores`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L252) · [`n4m_model_selection_pop_pls_result_get_coefficients`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L261) · [`n4m_model_selection_pop_pls_result_get_input_coefficients`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L264) · [`n4m_model_selection_pop_pls_result_get_intercept`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L267) · [`n4m_model_selection_pop_pls_result_get_max_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L239) · [`n4m_model_selection_pop_pls_result_get_n_operators`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L237) · [`n4m_model_selection_pop_pls_result_get_operator_kinds`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L246) · [`n4m_model_selection_pop_pls_result_get_predictions`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L258) · [`n4m_model_selection_pop_pls_result_get_prefix_scores`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L255) · [`n4m_model_selection_pop_pls_result_get_selected_n_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L241) · [`n4m_model_selection_pop_pls_result_get_selected_operator_indices`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L249) · [`n4m_model_selection_pop_pls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L224). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`POPPLS(*, max_components=15, op_kinds=(0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets=(0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params=(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), cv=5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L986).

```python
from n4m.roles import POPPLS

model = POPPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pop_pls(max_components = 15L, op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), cv = 5L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L669).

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

**JavaScript / WASM (source-verified):** [`POPPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L983).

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

**Python function:** [`aom_per_component_select(X, y, *, max_components: int = 15, operators=None, cv: int = 5, fold_ids=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6170). Import it with `from n4m.model_selection.aom_search import aom_per_component_select`. It has the parameters of this signature and not those of the table.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)