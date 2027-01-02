# `wvc_threshold_select` — WVC-threshold selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Discard weak wavelengths as each latent direction is fitted and recomputed.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `normalize` | `bool` | `true` | Divide each cumulative component-score column by its maximum before thresholding. |
| `threshold` | `double` | `0.5` | Componentwise cutoff below which current wavelength weights are zeroed before score recomputation. |

## Explanations

### Bibliographic source

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Accumulate wavelength contributions by component. Optionally normalize a component column by its maximum, then zero weights below the cutoff before recomputing the current score and deflating.

If the cumulative contribution of wavelength $j$ up to component $a$ is $v_{ja}$, normalization divides it by $\max_j v_{ja}$. Zero the current weight for wavelength $j$ when the resulting contribution is below the fixed threshold (0.5 by default). Recompute the score from the remaining weights. Return variables with nonzero weight in at least one component.

### Appropriate uses

Discard weak wavelengths as each latent direction is fitted and recomputed.

### Limits and validation

Use a componentwise cutoff to screen weak wavelengths as the PLS calibration is fitted. With the default maximum normalization and threshold 0.5, retain contributions at least half the component maximum. A component with no remaining nonzero weights causes a failure.

The fit fails if thresholding leaves no nonzero weight for a component.

### Implementation

The calculation is implemented in `cpp/src/core/wvc_selection.cpp`.

The comparison uses plsVarSel 0.10.0 `WVC_pls` with the same fixed threshold.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).

## Qualification

Comparison with [plsVarSel 0.10.0 WVC_pls(threshold)](https://cran.r-project.org/package=plsVarSel).

**Compared outputs**  
Selected variables; W, P and Q with one joint sign per component, the WVC matrix and its last column.

`benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`


### API and bindings

**C ABI:** [`n4m_feature_selection_wvc_threshold_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L387) · [`n4m_feature_selection_wvc_threshold_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L790). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WVCThreshold(*, n_components=2, normalize=True, threshold=0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L10031).

```python
from n4m.roles import WVCThreshold

model = WVCThreshold()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wvc_threshold(n_components = 2L, normalize = TRUE, threshold = 0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2199).

```r
library(n4m)
spec <- n4m_wvc_threshold()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.wvc_threshold');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`WVCThreshold.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10220).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WVCThreshold();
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
let id = "selection.wvc_threshold";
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