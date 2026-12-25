# `wvc_select` — WVC — Weighted Variable Contribution

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::WVC_pls (threshold=NULL))

## Description

WVC weighted-variable-component top-k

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

Rank variables using the final component's cumulative WVC2 scores. The native top-k selection can normalize each component's score column by its maximum. No singular-value decomposition or cross-validation occurs in this selector.

### Appropriate uses

Ranking wavelengths by the shipped weighted variable-contribution score across sequential PLS1 components.

### Limits and validation

The implementation uses PLS weights, score energy, and residual energy; it performs no SVD and should not be interpreted as a singular-value criterion.

plsVarSel::WVC_pls is the partial-output primary for the WVC scores, W, P and Q; the top-k ranking is outside its output.

### Implementation

The native implementation is in `cpp/src/core/wvc_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).

## Qualification

Primary reference: plsVarSel::WVC_pls (threshold=NULL) 0.10.0.
Partial output, numeric single response, no threshold, n_components and normalize as given: wvc_scores (all cumulative columns), final_scores (last WVC column), weights_w, loadings_p and y_loadings_q, with the largest |W| entry of each component made positive on both sides. The top_k ranking is outside the package output. Components fitted to the post-signal residual of a low-rank design are rounding-limited (register wvc-plsvarsel-residual-component-rounding).

One component and two equal-variance orthogonal predictors, with and without normalization.
Closed-form scores from the 3:4 covariance ratio and exact support [1].

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_reference_selection_witnesses.py:test_wvc_top_k_single_component`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L372). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WVC(*, top_k=None, n_components=2, normalize=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8691).

```python
from n4m.roles import WVC

model = WVC(top_k=4)
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_wvc(top_k = NULL, n_components = 2L, normalize = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2059).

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

**JavaScript / WASM (source-verified):** [`WVC.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9453).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::WVC_pls (threshold=NULL) (R, established-package): Six profiles cover the band 40 x 30 and latent-reflectance 40 x 120 designs. Only W and P exceed budget on reflectance at three and five components (maximum absolute 4.41e-12, maximum ratio 1.49). The 50- and 80-digit control verifies the native values. See benchmarks/campaign/pls_precision.py and benchmarks/cross_binding/tests/test_partial_output_references.py::test_partial_output_reference.. The native and published calls use the same calibration matrix.

- **Parity evidence** — The signal components, scores and Q retain atol 1e-12 and rtol 1e-10. The residual weights and loadings require MF6. On reflectance, plsVarSel is less accurate than n4m against the 50- and 80-digit control. Maximum absolute errors for weights and loadings are 2.2174e-12 and 4.1699e-12 at rank three and 3.2548e-12 and 4.4041e-12 at rank five. The largest native error is 1.6654e-15. `benchmarks/cross_binding/tests/test_partial_output_references.py:test_partial_output_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)