# `shaving_select` — Shaving (recursive elimination)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Remove weak wavelengths progressively while tuning the PLS component count by validation error.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `method` | `enum` | `"SR"` | Rank by selectivity ratio (SR), VIP, absolute loading weight (LW) or absolute regression coefficient (RC). The fit refuses sMC. Values are `SR`, `VIP`, `LW`, `RC`. |
| `prop` | `double` | `0.2` | Fraction to remove at each step, strictly between zero and one. |
| `min_left` | `double` | `2.0` | Positive minimum retained size. Values below one specify a fraction. |
| `comp_type` | `enum` | `"CV"` | Rule for choosing the number of latent components during shaving. Values are `CV`, `max`. |
| `n_segments` | `int` | `10` | Number of cross-validation segments used to compare PLS calibrations. Minimum `2`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in Partial Least Squares Regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69. DOI [10.1016/j.chemolab.2012.07.010](https://doi.org/10.1016/j.chemolab.2012.07.010).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Use the chosen importance statistic to remove weak wavelengths in successive steps. Evaluate candidate retained subsets on the same validation plan and select a component count using the chosen rule.

At each step, fit the current PLS calibration, remove the declared fraction of least useful variables according to the chosen ranking, and validate each retained subset and its eligible component count by prediction error.

### Appropriate uses

Remove weak wavelengths progressively while tuning the PLS component count by validation error.

### Limits and validation

Use to trace a sequence of smaller PLS models. Deleted variables cannot return. The selectivity ratio uses the original X, so adding a constant can change the ranking.

See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The calculation is implemented in `cpp/src/core/shaving_selection.cpp`.

The comparison with plsVarSel 0.10.0 `shaving` uses identical validation groups.

### Sources and provenance

Current implementation: [cpp/src/core/shaving_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/shaving_selection.cpp).

## Qualification

Comparison with [plsVarSel 0.10.0 shaving](https://cran.r-project.org/package=plsVarSel).

**Compared outputs**  
Selected variables and the per-step CV RMSE, component count and retained-variable count, best step and error.

`benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`


### API and bindings

**C ABI:** [`n4m_feature_selection_shaving_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L324) · [`n4m_feature_selection_shaving_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L768). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Shaving(*, n_components=10, method='SR', prop=0.2, min_left=2, comp_type='CV', n_segments=10, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8765).

```python
from n4m.roles import Shaving

model = Shaving()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_shaving(n_components = 10L, method = "SR", prop = 0.2, min_left = 2.0, comp_type = "CV", n_segments = 10L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2087).

```r
library(n4m)
spec <- n4m_shaving()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.shaving');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Shaving.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9454).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Shaving();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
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
let id = "selection.shaving";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)