# `bipls_select` — biPLS — Backward Interval PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (mdatools::ipls(method='backward'))

## Description

biPLS backward interval elimination

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `10` | Maximum number of PLS components tried per subset, 10 by default as in mdatools. Each fit lowers it to its number of columns and to the rows of the smallest calibration segment minus one. Minimum `1`. |
| `n_intervals` | `int` | `10` | Number of wavelength intervals into which the predictor matrix is partitioned. Minimum `1`. |
| `min_intervals` | `int` | `1` | Minimum number of intervals retained by biPLS backward elimination. Minimum `1`. |
| `cv` | `int` | `3` | Number of cross-validation folds used for comparing candidate calibrations. Minimum `2`. |
| `procedure` | `enum` | `"nipals_segments"` | Use segmented NIPALS or backward stepwise SIMPLS. Values are `nipals_segments`, `simpls_stepwise`. |
| `component_selection` | `enum` | `"minimum"` | In `mdatools` mode, `minimum` follows the initial decreasing CV-error sequence and `wold` applies the Wold relative-improvement rule. Values are `minimum`, `wold`, `fixed`. |
| `max_steps` | `int` | `30` | Maximum number of `mdatools` removal steps, also bounded by `min_intervals`. Minimum `1`. |
| `full_path` | `bool` | `false` | In `mdatools` mode, continue to the removal limit even when error rises. Otherwise stop before recording the first worse step. |
| `scoring` | `enum` | `"rmse"` | Rank candidates by pooled RMSE or mean held-out R-squared across responses and folds. The component rule is applied within each candidate. Values are `rmse`, `r2`. |
| `combination_method` | `enum` | `"union"` | Retain the selected union or the most predictive individual member under the same inner validation plan. Values are `union`, `best`. |
| `preset` | `enum` | `"none"` | mdatools removes intervals stepwise with SIMPLS validation. Values are `none`, `mdatools`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `mdatools` | mdatools 0.15.0 ipls backward | `procedure=simpls_stepwise` | — |

## Explanations

### Bibliographic source

Leardi, R. & Nørgaard, L. (2004). *Sequential application of backward interval partial least
squares and genetic algorithms for the selection of relevant spectral regions*. Journal of
Chemometrics 18(11), 486–497. [DOI](https://doi.org/10.1002/cem.893).

### Mathematical principle

Partition channels as evenly as possible into contiguous intervals. Fit and score the subsets obtained by omitting one interval at a time, then continue backwards from the best omission. The default `itoolbox` path compares the full model with all retained elimination steps. The `mdatools` profile uses the full model as a diagnostic and selects among subsets after at least one removal.

Let $S$ be the current set of intervals. At each step compare the CV errors of PLS fits on $S\setminus\{j\}$ for each $j\in S$, then remove the interval giving the smallest error. In `itoolbox` the full model can win. In `mdatools` rank subsets by the pooled RMSE of the response after component selection. Several responses are refused, except with `scoring=r2`, which averages $R^2$ over them. Accept successive component counts while every response RMSE is nonincreasing (a tie stops a two-count search). For `wold` with more than two feasible counts, each response RMSE must be at most $\sqrt{0.95}$ times its previous value. Select the first minimum on the removal path.

### Appropriate uses

Identify spectral regions that improve prediction by iteratively removing candidate wavelength intervals.

Backward elimination of predefined spectral intervals using PLS validation error.

Greedy deletion cannot recover removed intervals and repeated CV comparison can produce optimistic subset estimates.

### Limits and validation

64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14.

### Implementation

The generic selector exposes both profiles. The direct n4m_feature_selection_bipls_select_v2
entry point exposes the iToolbox path and its removal trace. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).

mdatools::ipls(method='backward') 0.15.0. preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options. Use the mdatools compatibility profile for the package's search. The native iToolbox profile applies the paper's interval search convention.

### Sources and provenance

Current implementation: [cpp/src/core/bipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bipls_selection.cpp).

## Qualification

Primary reference: mdatools::ipls(method='backward') 0.15.0.
preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options.

[Package source or manual](https://mda.tools/docs/ipls.html)

preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options.
Selected variables, interval path and CV outputs.

64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_mdatools_intervals.py:test_mdatools_interval_search`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_bipls_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L443) · [`n4m_feature_selection_bipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L604). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BiPLS(*, n_components=10, n_intervals=10, min_intervals=1, cv=3, procedure='nipals_segments', component_selection='minimum', max_steps=30, full_path=False, scoring='rmse', combination_method='union', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7472).

```python
from n4m.roles import BiPLS

model = BiPLS()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_bipls(n_components = 10L, n_intervals = 10L, min_intervals = 1L, cv = 3L, procedure = "nipals_segments", component_selection = "minimum", max_steps = 30L, full_path = FALSE, scoring = "rmse", combination_method = "union", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1905).

```r
library(n4m)
spec <- n4m_bipls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.bipls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`BiPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8178).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BiPLS();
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
let id = "selection.bipls";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("n_intervals", 4)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — mdatools::ipls(method='backward') (R, established-package): Use preset=mdatools. 64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 64 cases pass, including Wold and early-stop profiles, maximum absolute 5.87e-15 and relative 9.06e-14. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_mdatools_intervals.py:test_mdatools_interval_search`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)