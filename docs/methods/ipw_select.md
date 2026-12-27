# `ipw_select` — IPW — Iterative Predictor Weighting

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::ipw_pls)

## Description

IPW-PLS iterative predictor weighting

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `n_iterations` | `int` | `10` | Number of selection iterations or Monte-Carlo passes. Minimum `1`. |
| `threshold` | `double` | `0.01` | Cutoff on normalized coefficient-and-scale importance used during iterative pruning. Minimum `0.0`. Maximum `1.0`. |
| `scale` | `bool` | `true` | Standardize predictor and response columns before computing the IPW importance path. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Forina, M., Casolino, C. & Pizarro Millán, C. (1999). *Iterative predictor weighting (IPW) PLS: a technique for the elimination of useless predictors in regression problems*. Journal of Chemometrics 13(2), 165–184. Verified primary link: [https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y](https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y).

### Mathematical principle

With s the column standard deviations of X, the weights start at z = s / Σ s (X and y standardized when `scale` is true). Each iteration fits kernel PLS on X · z with ten random cross-validation segments, takes the number of components at the first minimum of the CV PRESS, and sets z = |b| s / Σ |b| s from its regression coefficients b. Weights below `threshold` are set to 0; when every weight vanishes, only the largest is kept and the iterations stop early. The selection is the set of weights at or above `threshold` after `n_iterations`.

### Appropriate uses

Iteratively reweighting predictors by their regression-coefficient importance to concentrate a PLS model on influential wavelengths.

### Limits and validation

The update is heuristic and can amplify early ranking errors; convergence does not establish causal relevance. It takes one response: select for each target.

### Implementation

`cpp/src/core/ipw_selection.cpp`, the regression-coefficient filter (`filter = "RC"`). Primary reference: R plsVarSel 0.10 `ipw_pls` (pls 2.8-5); no secondary reference. The direct C function takes `n_components`, `n_iterations`, `threshold`, `scale` and the `seed` of the CV segments. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/ipw_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ipw_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_ipw_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L485) · [`n4m_feature_selection_ipw_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L625). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IPW(*, n_components=10, n_iterations=10, threshold=0.01, scale=True, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8173).

```python
from n4m.roles import IPW

model = IPW()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ipw(n_components = 10L, n_iterations = 10L, threshold = 0.01, scale = TRUE, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1991).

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

**JavaScript / WASM (source-verified):** [`IPW.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8818).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::ipw_pls (R, established-package): R plsVarSel 0.10.0 (Liland, Mehmood, Saebo) on pls 2.8-5: ipw_pls with the regression-coefficient filter, CV segment draws recorded. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_ipw_plsvarsel`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)