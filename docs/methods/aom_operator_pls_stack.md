# `aom_operator_pls_stack` — n4m.ensemble.aom_operator_pls_stack

_Namespace_: **`n4m.ensemble`** · _Fully-qualified_: `n4m.ensemble.aom_operator_pls_stack` · _Catalog id_: `aom_pop.operator_pls_stack`

## API surface

**C ABI:** [`n4m_ensemble_aom_operator_pls_stack_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L91). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AOMOperatorPLSStack(*, profile='compact', cv=5, components=(2, 4, 8), alphas=(0.001, 0.01, 0.1, 1, 10, 100), std_penalty=0, gap_penalty=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L946).

```python
from n4m.roles import AOMOperatorPLSStack

model = AOMOperatorPLSStack()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_operator_pls_stack(profile = "compact", cv = 5L, components = c(2L, 4L, 8L), alphas = c(0.001, 0.01, 0.1, 1.0, 10.0, 100.0), std_penalty = 0.0, gap_penalty = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L679).

```r
library(n4m)
spec <- n4m_operator_pls_stack()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.operator_pls_stack');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMOperatorPLSStack.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L943).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMOperatorPLSStack();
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
let id = "aom_pop.operator_pls_stack";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_operator_pls_stack(X, y, *, profile: str | int = 'compact', cv: int = 5, fold_ids=None, components=(2, 4, 8), alphas=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0), std_penalty: float = 0.0, gap_penalty: float = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8436). Import it with `from n4m.ensemble import aom_operator_pls_stack`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `profile` | `enum` | `"compact"` | Preset governing which preprocessing chains are included in the search. Values are `compact`, `wide`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `components` | `int_array` | `[2, 4, 8]` | Candidate numbers of latent scores contributed by each view. Minimum `1`. |
| `alphas` | `double_array` | `[0.001, 0.01, 0.1, 1.0, 10.0, 100.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `std_penalty` | `double` | `0.0` | Weight on the variability of validation loss across folds. Minimum `0.0`. |
| `gap_penalty` | `double` | `0.0` | Weight on the gap between validation and calibration loss. Minimum `0.0`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

For each declared strict AOM view, standardize its $n\times p$ matrix, fit a PLS1 projector with $k_{eff}$ retained components, and concatenate the resulting latent scores into an $n\times\sum_b k_{eff,b}$ design. Fit a ridge head with centred score columns and a centred response, both unscaled. Cross-validation selects the component count and ridge penalty from the stacked scores.

Standardize each view with training standard deviations (divisor $n$). Let $L$ and $T$ be mean validation and training RMSE across $F$ folds. Minimize $L+a s+b\max(0,L-T)$, where $s$ is the standard deviation of validation RMSE (divisor $F-1$). The weights `std_penalty` and `gap_penalty` both default to zero.

### Appropriate uses

Combine supervised latent scores from several spectral preprocessing views in one calibration.

Use complementary strict-linear spectral views for a univariate calibration. Correlated view scores can make the final ridge weights unstable. Use outer assessment for settings chosen on out-of-fold error.

### Limits and validation

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.ensemble.aom_operator_pls_stack` and `AOMOperatorPLSStackRegressor`; C ABI `n4m_ensemble_aom_operator_pls_stack_fit`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_operator_pls_stack.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py

## Catalog note

Each view supplies PLS1 scores. Ridge fits the centred scores and response without further scaling.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_operator_pls_stack_timing.py`


_See also_: [methods index](index.md).