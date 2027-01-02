# `wvc_select` — WVC — Weighted Variable Contribution

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Rank wavelengths by their cumulative weighted contributions to a PLS regression.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `top_k` | `int` (required) | `—` | Number of features to retain. Minimum `1`. |
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `normalize` | `bool` | `true` | Divide each cumulative component-score column by its maximum when the maximum is appreciably positive. |

## Explanations

### Bibliographic source

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Centre and sample-standardize X. For the single response, normalize each residual cross-covariance vector into the next PLS weight and deflate X and y. Pool squared weights with the WVC2 component energy factors and optionally divide each component's score column by its maximum. Rank variables using the final component's cumulative WVC2 scores. No singular-value decomposition or cross-validation occurs in this selector.

For $p$ predictors, score $t_k$, residual response $y_k$ and PLS weight $w_{jk}$, set $S_k=(t_k^\top y_k)^2/(t_k^\top t_k)$ and $E_k=S_k/(t_k^\top t_k)$. Then $\mathrm{WVC}_{ja}=\sqrt{p\sum_{k\le a}E_k S_k w_{jk}^2/\sum_{k\le a}E_k S_k}$. With `normalize=True`, divide each column by its maximum.

### Appropriate uses

Rank wavelengths by their cumulative weighted contributions to a PLS regression.

### Limits and validation

Use for one response and fewer components than predictors. A component with zero score energy or zero accumulated response contribution cannot be evaluated.

Changing the response unit rescales the energy factors equally in the numerator and denominator.

### Implementation

The calculation is implemented in `cpp/src/core/wvc_selection.cpp`.

The comparison with plsVarSel 0.10.0 `WVC_pls` covers the scores and the matrices W, P and Q. The package does not select the top k wavelengths.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).

## Qualification

Comparison with [plsVarSel::WVC_pls (threshold=NULL) 0.10.0](https://cran.r-project.org/package=plsVarSel).

**Compared outputs**  
Cumulative WVC scores (p x n_components), final scores, W, P and Q with one joint sign per component.

`benchmarks/cross_binding/tests/test_partial_output_references.py:test_partial_output_reference`


### API and bindings

**C ABI:** [`n4m_feature_selection_wvc_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L372). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WVC(*, top_k=None, n_components=2, normalize=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10009).

```python
from n4m.roles import WVC

model = WVC(top_k=4)
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wvc(top_k = NULL, n_components = 2L, normalize = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2193).

```r
library(n4m)
spec <- n4m_wvc(top_k = 5)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.wvc');
step.params = struct('top_k', 5);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`WVC.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10186).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WVC({ top_k: 4 });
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
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "selection.wvc";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("top_k", 4)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)