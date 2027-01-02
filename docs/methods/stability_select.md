# `stability_select` — MC-UVE (Monte-Carlo coefficient stability)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Retain wavelengths whose fitted coefficients stay consistently large across calibration resamples.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `top_k` | `int` (required) | `—` | Number of features to retain. Minimum `1`. |
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `pretreatment` | `enum` | `"center"` | Centre or autoscale the predictors in each fit. Values are `center`, `autoscaling`. |
| `n_runs` | `int` | `1000` | Number of repeated randomized models or searches used to estimate the final ranking. Minimum `2`. |
| `ratio` | `double` | `0.75` | Calibration fraction in (0, 1]. Each subset needs at least two rows. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |

## Explanations

### Bibliographic source

Cai, W., Li, Y. & Shao, X. (2008). *A variable selection method based on uninformative variable elimination for multivariate calibration of near-infrared spectra*. Chemometrics and Intelligent Laboratory Systems 90(2), 188–194. DOI [https://doi.org/10.1016/j.chemolab.2007.10.001](https://doi.org/10.1016/j.chemolab.2007.10.001).

### Mathematical principle

Each of `n_runs` Monte Carlo runs draws a random permutation of the m rows and keeps the first floor(m * `ratio`) as a calibration subset.

A PLS model with min(m, p, `n_components`) components is fitted on it after centering or autoscaling, and its regression coefficients on the pretreated scale are stored.

For coefficients $b_{jr}$ of wavelength $j$ in the pretreated coordinates of resample $r$, divide the signed mean coefficient by its sample standard deviation across resamples. Rank by the absolute reliability index to select the requested number.

### Appropriate uses

Retain wavelengths whose fitted coefficients stay consistently large across calibration resamples.

### Limits and validation

Ranking wavelengths by the stability of their PLS coefficient over Monte Carlo calibration subsets (MC-UVE) and keeping a fixed number of them.

One response only.

The Monte Carlo subsets are drawn from the training rows, so the selector must be refitted inside each outer validation fold.

Two comparisons with libPLS 1.95 use the same calibration subsets to check coefficient means, sample standard deviations, reliability indices and their signed ranking.

### Implementation

The calculation is implemented in `cpp/src/core/stability_selection.cpp`.

libPLS 1.95 `mcuvepls` ranks signed reliability indices. The fit also reports that ranking in `sorted_variables` and selects the largest absolute indices.

### Sources and provenance

Current implementation: [cpp/src/core/stability_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/stability_selection.cpp).

## Qualification

Comparison with [libPLS 1.95 mcuvepls](https://doi.org/10.1016/j.chemolab.2018.03.003).

**Compared outputs**  
Package reliability index, coefficient means and standard deviations, and signed sorted variable indices.

`benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_stability_libpls_mcuvepls`


### API and bindings

**C ABI:** [`n4m_feature_selection_stability_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L106) · [`n4m_feature_selection_stability_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L756). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Stability(*, top_k=None, n_components=2, pretreatment='center', n_runs=1000, ratio=0.75, seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9517).

```python
from n4m.roles import Stability

model = Stability(top_k=4)
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_stability(top_k = NULL, n_components = 2L, pretreatment = "center", n_runs = 1000L, ratio = 0.75, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2119).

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

**JavaScript / WASM (source-verified):** [`Stability.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9702).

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

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)