# `aom_chain_fixed_fit` — n4m.model_selection.aom_search.aom_chain_fixed_fit

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_chain_fixed_fit` · _Catalog id_: `aom_pop.aom_chain_fixed_fit`

## API surface

**C ABI:** [`n4m_model_selection_aom_chain_fixed_fit_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h#L427). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMFixedCandidate(*, op_kinds=None, param_offsets=None, chain_params=(), head='ridge', param=0.1, center_x=True, scale_x=True, center_y=True, scale_y=True, moment_policy='auto')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L23).

```python
from n4m.roles import AOMFixedCandidate

model = AOMFixedCandidate(
    op_kinds=[0, 7],
    param_offsets=[0, 0, 1],
    chain_params=[1.0],
)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. The two operators are identity and first-degree detrending. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_chain_fixed_fit(op_kinds = NULL, param_offsets = NULL, chain_params = c(), head = "ridge", param = 0.1, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, moment_policy = "auto")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L583).

```r
library(n4m)
spec <- n4m_aom_chain_fixed_fit(
  op_kinds = c(7),
  param_offsets = c(0, 1),
  chain_params = c(1)
)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. This example removes a linear trend before fitting.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_chain_fixed_fit');
step.params = struct('op_kinds', [7], 'param_offsets', [0 1], 'chain_params', [1]);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. This example removes a linear trend before fitting.

**JavaScript / WASM (source-verified):** [`AOMFixedCandidate.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L52).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMFixedCandidate({
  op_kinds: [0, 7],
  param_offsets: [0, 0, 1],
  chain_params: [1.0],
});
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The two operators are identity and first-degree detrending. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "aom_pop.aom_chain_fixed_fit";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int_array("op_kinds", &[0, 7])?;
params.set_int_array("param_offsets", &[0, 0, 1])?;
params.set_double_array("chain_params", &[1.0])?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. The two operators are identity and first-degree detrending. Keep the same column order for new samples in x_new.

**Python function:** [`aom_chain_fixed_fit_run(X, y, chain, *, head: str | int = 'ridge', param: float = 0.1, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None, moment_policy: str | int = 'auto', cuda_pls_parallel_folds: bool | None = None, cuda_pls_min_device_features: int | None = None, cuda_pls_many_batched: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6685). Import it with `from n4m.model_selection.aom_search import aom_chain_fixed_fit_run`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` (required) | `—` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` (required) | `—` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `chain_params` | `double_array` | `[]` | Ordered settings for the preprocessing operations in the chain or bank. |
| `head` | `enum` | `"ridge"` | Type of final regression fit for the declared preprocessing chain. Values are `ridge`, `pls`. |
| `param` | `double` | `0.1` | Ridge penalty or PLS component count, according to the final head. Minimum `0.0`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Divide each centred output column of the chain by its training standard deviation (divisor n for ridge and n−1 for PLS). |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | For PLS, divide centred responses by their sample standard deviations (divisor n−1). Ridge predictions are unchanged by response scaling. |
| `moment_policy` | `enum` | `"auto"` | Does not change the result. It chooses how validation scores are computed, and one fixed chain has none. Values are `auto`, `materialized`, `force`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Fit one already-selected strict AOM chain and head on the supplied calibration data. The operation separates candidate choice from the final refit, preserving the selected chain's configuration and prediction surface.

For a declared sequence of linear preprocessing operators $A_1,\ldots,A_s$, fit the selected head on their composed spectral view. A ridge head with penalty $\lambda$ minimizes calibration squared error plus $\lambda\|b\|_2^2$, with $b$ the head coefficient vector.

### Appropriate uses

Fit an already selected preprocessing chain and calibration head on the available training spectra.

Materializing a model selected by a prior, recorded search or by an external validation protocol.

This operation performs no independent model selection and cannot repair leakage in the upstream choice. Its result is valid only for the recorded chain/head parameters and compatible input wavelength layout.

### Limits and validation

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.model_selection.aom_search.aom_chain_fixed_fit_run`; C ABI `n4m_model_selection_aom_chain_fixed_fit_run`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_method_result.cpp

## Qualification

Comparison with sklearn.linear_model.Ridge on explicit identity or derivative chain.

## Catalog note

Fit the specified chain and regression on all training rows. The result includes predictions, coefficients in the original coordinates and an intercept. No validation score is computed.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_sweep_timing.py`


_See also_: [methods index](index.md).