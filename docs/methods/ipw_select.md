# `ipw_select` — IPW — Iterative Predictor Weighting

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · Package comparison with `preset="plsvarsel"`.

## Description

Prune wavelengths iteratively using the importance of their PLS regression coefficients.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `n_iterations` | `int` | `10` | Maximum number of successive PLS fits and weight updates. Minimum `1`. |
| `threshold` | `double` | `0.01` | Minimum normalized importance to keep, from zero inclusive to one exclusive. |
| `scale` | `bool` | `true` | Standardize predictor and response columns before computing the IPW importance path. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `preset` | `enum` | `"none"` | The plsvarsel preset uses the original column standard deviations for both initialization and updates even with scaling. Changing column units can then change the selection. Values are `none`, `plsvarsel`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `plsvarsel` | plsVarSel IPW_pls, importance multiplied by the standard deviation before scaling | — | — |

## Explanations

### Bibliographic source

Forina, M., Casolino, C. & Pizarro Millán, C. (1999). *Iterative predictor weighting (IPW) PLS: a technique for the elimination of useless predictors in regression problems*. Journal of Chemometrics 13(2), 165–184. DOI [https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y](https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y).

### Mathematical principle

Use at least ten rows, one varying response and varying predictors. With `scale=True`, standardize X and y and start with equal weights. Each iteration multiplies the columns by their weights and fits kernel PLS. Choose the first minimum of PRESS in ten random folds. Update weights and set those below the threshold to zero. If all would vanish, return the first highest-ranked predictor and stop.

Let $s_j=1$ after autoscaling. Otherwise use the original sample standard deviation (divisor $n-1$). Start at $s_j/\sum_k s_k$. For coefficients $b_j$ of the weighted design, update to $|b_j|s_j/\sum_k |b_k|s_k$. Keep final weights at or above the threshold.

### Appropriate uses

Prune wavelengths iteratively using the importance of their PLS regression coefficients.

### Limits and validation

Iteratively reweighting predictors by their regression-coefficient importance to concentrate a PLS model on influential wavelengths.

The update is heuristic and can amplify early ranking errors; convergence does not establish causal relevance. It takes one response: select for each target.

### Implementation

The calculation is implemented in `cpp/src/core/ipw_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/ipw_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ipw_selection.cpp).

## Qualification

Comparison with [plsVarSel::ipw_pls 0.10.0](https://cran.r-project.org/package=plsVarSel) using `preset="plsvarsel"`.

**Compared outputs**  
Selected variables and the importance weights per iteration.

`benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_ipw_plsvarsel`


### API and bindings

**C ABI:** [`n4m_feature_selection_ipw_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L485) · [`n4m_feature_selection_ipw_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L625). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IPW(*, n_components=10, n_iterations=10, threshold=0.01, scale=True, seed=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8403).

```python
from n4m.roles import IPW

model = IPW()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ipw(n_components = 10L, n_iterations = 10L, threshold = 0.01, scale = TRUE, seed = 0L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2039).

```r
library(n4m)
spec <- n4m_ipw()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.ipw');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`IPW.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9060).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IPW();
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
let id = "selection.ipw";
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