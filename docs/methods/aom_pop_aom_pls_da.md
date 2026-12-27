# `aom_pls_da` — n4m.model_selection.aom_search.aom_pls_da

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_pls_da` · _Catalog id_: `aom_pop.aom_pls_da`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMPLSDA(*, selection='global', n_components=0, max_components=15, op_kinds=(0, 8, 8, 9, 9, 9, 7, 7, 15), param_offsets=(0, 0, 2, 4, 7, 10, 13, 14, 15, 16), op_params=(11, 2, 21, 3, 11, 2, 1, 21, 3, 1, 11, 2, 2, 1, 2, 1), cv=5, C=1, max_iter=500)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L450).

```python
from n4m.roles import AOMPLSDA

model = AOMPLSDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_pls_da(selection = "global", n_components = 0L, max_components = 15L, op_kinds = c(0L, 8L, 8L, 9L, 9L, 9L, 7L, 7L, 15L), param_offsets = c(0L, 0L, 2L, 4L, 7L, 10L, 13L, 14L, 15L, 16L), op_params = c(11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0), cv = 5L, C = 1.0, max_iter = 500L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L605).

```r
library(n4m)
spec <- n4m_aom_pls_da()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_pls_da');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`AOMPLSDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L440).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMPLSDA();
let classes;
try {
  model.fit(X_train, class_ids);
  classes = model.predictLabels(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "aom_pop.aom_pls_da";
let inputs = FitInputs::new(x).labels(&labels);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predicted_labels = model.predict_labels(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer label per row. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `selection` | `enum` | `"global"` | One operator for all components, or one operator for each component. Values are `global`, `per_component`. |
| `n_components` | `int` | `0` | PLS component count. With 0 it is chosen with the operator. A fixed count that the smallest training fold cannot support is refused. Minimum `0`. |
| `max_components` | `int` | `15` | Upper bound of the search when `n_components` is 0. The bound is reduced to the rows of the smallest training fold minus one, and to the number of wavelengths. Minimum `1`. |
| `op_kinds` | `int_array` | `[0, 8, 8, 9, 9, 9, 7, 7, 15]` | Linear preprocessing operations compared by the selection. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 2, 4, 7, 10, 13, 14, 15, 16]` | Boundaries separating the settings of successive operations. Minimum `0`. |
| `op_params` | `double_array` | `[11.0, 2.0, 21.0, 3.0, 11.0, 2.0, 1.0, 21.0, 3.0, 1.0, 11.0, 2.0, 2.0, 1.0, 2.0, 1.0]` | Ordered settings of the operations. |
| `cv` | `int` | `5` | Number of folds, used when no fold numbers are given. The folds are stratified, without shuffling, so they need no seed. Minimum `2`. |
| `C` | `double` | `1.0` | Inverse strength of the penalty on the head. The same value does not weigh the same with two classes and with three or more. Minimum `1e-300`. |
| `max_iter` | `int` | `500` | Largest number of Newton steps of the head. Without convergence the fit is refused. Minimum `1`. |

## Explanations

### Bibliographic source

Beurier, G. et al. (2026). Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy. [arXiv](https://arxiv.org/abs/2605.13587). The paper reports the method but does not define its encoding, its selection criterion or its logistic head. PLS-DA: Barker, M. and Rayens, W. (2003). [DOI](https://doi.org/10.1002/cem.785).

### Mathematical principle

Choose strict-linear operators and the PLS component count by the fold error on balanced class columns, then fit a class-weighted logistic regression on the standardized scores.

### Appropriate uses

Classification of spectra when the best preprocessing is not known.

### Limits and validation

The selection needs an outer assessment. Large classes keep more weight in the PLS directions.

### Implementation

The state is one affine model from the spectra to the log odds. The reference enumerates every operator, component count and fold with NumPy, R pls 2.8.5 and scikit-learn 1.9.1.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/aom_pls_da_reference.py

## Qualification

The primary reference uses NumPy operators, R pls::simpls.fit for every operator and fold, scikit-learn LogisticRegression (composed stock primitives).
Operators as NumPy matrices, the lowest mean fold error of the balanced class columns, then the balanced logistic regression on standardized scores. Selection per component with one operator.

## Catalog note

Select strict-linear operators and the component count of a PLS on balanced class columns by the fold RMSE, then fit a balanced logistic regression on the standardized scores. The spectra are centred and never scaled.


_See also_: [methods index](index.md).