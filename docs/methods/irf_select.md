# `irf_select` — Interval Random Frog (IRF) selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · Package comparison with `preset="libpls_1_95"`.

## Description

Find informative contiguous wavelength regions by sampling subsets of overlapping windows.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Number of latent components extracted (k). Minimum `1`. |
| `pretreatment` | `enum` | `"center"` | Center or autoscale the calibration block. Values are `center`, `autoscaling`. |
| `n_iterations` | `int` | `1000` | Number of proposed changes to the current set of windows. Minimum `1`. |
| `window_size` | `int` | `10` | Length of the moving window for recursive / interval-random-frog models. Minimum `1`. |
| `initial_intervals` | `int` | `20` | Number of seed intervals for the interval-random-frog walk. Minimum `1`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `procedure` | `enum` | `"rmsecv_chain"` | Use the RMSECV chain with a prefix union or the mean-fold-MSE chain with disjoint windows. Values are `rmsecv_chain`, `mse_chain`. |
| `variance_factor` | `double` | `0.3` | Gaussian proposal standard deviation divided by the current subset size. Minimum `0`. |
| `subset_expansion_factor` | `int` | `3` | Scale the increase in candidate size before ranking the expanded set. Minimum `1`. |
| `acceptance_factor` | `double` | `0.1` | Multiplier applied to the error ratio when the proposal scores worse. Minimum `0`. Maximum `1`. |
| `cv` | `int` | `10` | Fold count for response-sorted RMSECV or contiguous mean fold MSE. Minimum `2`. |
| `interval_output` | `enum` | `"best_prefix_union"` | Match best_prefix_union to rmsecv_chain and greedy_disjoint to mse_chain. Values are `best_prefix_union`, `greedy_disjoint`. |
| `n_intervals_to_select` | `int` | `1` | Number of disjoint windows requested in the auswahl preset. Minimum `1`. |
| `preset` | `enum` | `"none"` | The libpls_1_95 preset ranks coefficients in original units and only centres the data for the final comparison. The auswahl presets select disjoint windows. Values are `none`, `auswahl_0_9`, `auswahl_0_9_center`, `libpls_1_95`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 IntervalRandomFrog | `procedure=mse_chain`, `interval_output=greedy_disjoint` | `pretreatment=autoscaling`, `cv=5` |
| `auswahl_0_9_center` | Centered PLS, auswahl 0.9.0 IntervalRandomFrog | `procedure=mse_chain`, `interval_output=greedy_disjoint` | `cv=5` |
| `libpls_1_95` | libPLS 1.95 irf, coefficients ranked in the units of X and window counts compared without autoscaling | — | — |

## Explanations

### Bibliographic source

Yun, Y.-H., Li, H.-D., Wood, L. R. E., Fan, W., Wang, J.-J., Cao, D.-S., Xu, Q.-S. & Liang, Y.-Z. (2013). *An efficient method of wavelength interval selection based on random frog for multivariate spectral calibration*. Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy 111, 31–36. DOI [10.1016/j.saa.2013.03.083](https://doi.org/10.1016/j.saa.2013.03.083).

### Mathematical principle

Treat every complete sliding wavelength window as a candidate. Compare proposals by cross-validation on their union of wavelengths and rank windows by how often they occur along the accepted path. For each j, score the union of the first j ranked windows. Return the first union with minimum RMSECV. The default uses the same pretreatment for coefficient ranking and this final comparison.

With $Q$ windows currently active and $z\sim N(0,1)$, propose $\operatorname{round}(Q+0.3Qz)$ windows within the feasible range. Fit on the union of their wavelengths so channels shared by overlapping windows enter only once. The auswahl preset uses contiguous-fold PLS MSE for the proposal chain. Its final stage picks a fixed number of windows one at a time by decreasing visit count, excluding candidates that share a wavelength with a chosen window.

### Appropriate uses

Find informative contiguous wavelength regions by sampling subsets of overlapping windows.

### Limits and validation

Searching contiguous wavelength intervals with random-frog proposals and a PLS cross-validation objective.

IRF here means Interval Random Frog: it uses no random forest or interaction-aware tree importance, and depends on interval width and chain mixing.

The comparison uses identical random draws to check window frequencies, ranks, selected wavelengths and validation errors.

### Implementation

The calculation is implemented in `cpp/src/core/irf_selection.cpp`.

The comparison with libPLS 1.95 uses `preset="libpls_1_95"`. Each window score sums absolute regression coefficients over its wavelengths.

### Sources and provenance

Current implementation: [cpp/src/core/irf_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/irf_selection.cpp).

## Qualification

Comparison with [libPLS 1.95 irf](https://doi.org/10.1016/j.chemolab.2018.03.003) using `preset="libpls_1_95"`.

**Compared outputs**  
Selected variables, selection probability, RMSECV and interval count per iteration, interval rank, RMSECV per number of leading intervals.

`benchmarks/cross_binding/tests/test_selector_irf_published.py:test_irf_primary`


### API and bindings

**C ABI:** [`n4m_feature_selection_irf_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L207) · [`n4m_feature_selection_irf_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L550). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IRF(*, n_components=10, pretreatment='center', n_iterations=1000, window_size=10, initial_intervals=20, seed=0, procedure='rmsecv_chain', variance_factor=0.3, subset_expansion_factor=3, acceptance_factor=0.1, cv=10, interval_output='best_prefix_union', n_intervals_to_select=1, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8440).

```python
from n4m.roles import IRF

model = IRF()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Allow at least 29 channels for the 20 initial windows of width 10. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_irf(n_components = 10L, pretreatment = "center", n_iterations = 1000L, window_size = 10L, initial_intervals = 20L, seed = 0L, procedure = "rmsecv_chain", variance_factor = 0.3, subset_expansion_factor = 3L, acceptance_factor = 0.1, cv = 10L, interval_output = "best_prefix_union", n_intervals_to_select = 1L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2045).

```r
library(n4m)
spec <- n4m_irf(window_size = 3, initial_intervals = 4, n_iterations = 20)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.irf');
step.params = struct('window_size', 3, 'initial_intervals', 4, 'n_iterations', 20);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`IRF.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9119).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IRF();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Allow at least 29 channels for the 20 initial windows of width 10. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "selection.irf";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("n_iterations", 20)?;
params.set_int("window_size", 3)?;
params.set_int("initial_intervals", 4)?;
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