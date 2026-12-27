# `stability_select` — MC-UVE (Monte-Carlo coefficient stability)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 mcuvepls)

## Description

MC-UVE coefficient-stability selection

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `top_k` | `int` (required) | `—` | Number of features to retain. Minimum `1`. |
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `pretreatment` | `enum` | `"center"` | Use raw, centred or autoscaled calibration intensities as available for the selector. Values are `center`, `autoscaling`. |
| `n_runs` | `int` | `1000` | Number of repeated randomized models or searches used to estimate the final ranking. Minimum `2`. |
| `ratio` | `double` | `0.75` | Calibration fraction used for each candidate split or resampling run. Minimum `0.0`. Maximum `1.0`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Cai, W., Li, Y. & Shao, X. (2008). *A variable selection method based on uninformative variable elimination for multivariate calibration of near-infrared spectra*. Chemometrics and Intelligent Laboratory Systems 90(2), 188–194. Verified primary link: [https://doi.org/10.1016/j.chemolab.2007.10.001](https://doi.org/10.1016/j.chemolab.2007.10.001).

### Mathematical principle

Each of `n_runs` Monte Carlo runs draws a random permutation of the m rows and keeps the first floor(m * `ratio`) as a calibration subset. A PLS model with min(m, p, `n_components`) components is fitted on it after centering or autoscaling, and its regression coefficients on the pretreated scale are stored. The reliability index of variable j is the mean of its coefficients divided by their sample standard deviation; the `top_k` variables of largest |reliability index| are selected, and the libPLS ranking by decreasing signed index is returned as `sorted_variables`.

### Appropriate uses

Ranking wavelengths by the stability of their PLS coefficient over Monte Carlo calibration subsets (MC-UVE) and keeping a fixed number of them.

### Limits and validation

The paper eliminates low-stability variables, but no published package implements its cutoff: libPLS returns a ranking only, so the native method keeps a declared `top_k` of the largest |mean/sd| rather than a threshold. One response only. The Monte Carlo subsets are drawn from the training rows, so the selector must be refitted inside each outer validation fold.

### Implementation

`cpp/src/core/stability_selection.cpp` uses the Monte Carlo fit of libPLS 1.95 `mcuvepls`, replayed in GNU Octave. Recorded draws qualify the reliability index, coefficient means and standard deviations, and the signed ranking at atol 1e-12 + rtol 1e-10. Methods applies its own absolute-reliability top-k cutoff. R plsVarSel `mcuve_pls` is a known divergence because it uses artificial noise variables. [Published selector protocol](../parity/selector_published_references.md).

### Sources and provenance

Current implementation: [cpp/src/core/stability_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/stability_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_stability_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L106) · [`n4m_feature_selection_stability_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L756). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Stability(*, top_k=None, n_components=2, pretreatment='center', n_runs=1000, ratio=0.75, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8678).

```python
from n4m.roles import Stability

model = Stability(top_k=4)
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_stability(top_k = NULL, n_components = 2L, pretreatment = "center", n_runs = 1000L, ratio = 0.75, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2063).

```r
library(n4m)
spec <- n4m_stability(top_k = 5)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.stability');
step.params = struct('top_k', 5);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Stability.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9387).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.Stability({ top_k: 4 });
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
let id = "selection.stability";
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

- 📐 **Primary** — libPLS 1.95 mcuvepls (GNU Octave, established-package): libPLS 1.95 mcuvepls in GNU Octave 10.3.0, with recorded randperm draws. Absolute-RI top-k support is defined by the native estimator. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Signed ranking is exact and numeric fields use atol 1e-12 plus rtol 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_stability_libpls_mcuvepls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)