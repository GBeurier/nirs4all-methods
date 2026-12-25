# `interval_select` — iPLS — Interval PLS (moving-window)

_Group_: **Variable selector** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference, recorded draws** (mdatools::ipls(method='forward'))

## Description

Interval/iPLS forward selection

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Fixed PLS component count for `itoolbox` and upper bound for `mdatools` component selection. Minimum `1`. |
| `interval_width` | `int` | `10` | Width (in variables) of each contiguous spectral interval. Minimum `1`. |
| `interval_step` | `int` | `1` | Distance in channels between successive candidate window starts. Minimum `1`. |
| `cv` | `int` | `3` | Number of cross-validation folds used for comparing candidate calibrations. Minimum `2`. |
| `search` | `enum` | `"single_window"` | Scan single windows or combine intervals by forward stepwise SIMPLS. Values are `single_window`, `forward_stepwise`. |
| `component_selection` | `enum` | `"minimum"` | In `mdatools` mode, `minimum` follows the initial decreasing CV-error sequence and `wold` applies the Wold relative-improvement rule. Values are `minimum`, `wold`, `fixed`. |
| `max_steps` | `int` | `1` | Maximum number of windows added in `mdatools` mode, bounded by the number of candidate windows. Minimum `1`. |
| `full_path` | `bool` | `false` | In `mdatools` mode, continue to the addition limit even when error rises. Otherwise stop before recording the first worse step. |
| `scoring` | `enum` | `"rmse"` | Rank candidates by pooled RMSE or mean held-out R-squared across responses and folds. The component rule is applied within each candidate. Values are `rmse`, `r2`. |
| `combination_method` | `enum` | `"union"` | Retain the selected union or the most predictive individual member under the same inner validation plan. Values are `union`, `best`. |
| `preset` | `enum` | `"none"` | mdatools adds intervals stepwise with SIMPLS validation. Values are `none`, `mdatools`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `mdatools` | mdatools 0.15.0 ipls forward | `search=forward_stepwise` | — |

## Explanations

### Bibliographic source

Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & Engelsen, S. B. (2000).
*Interval Partial Least-Squares Regression (iPLS): A Comparative Chemometric Study with an
Example from Near-Infrared Spectroscopy*. Applied Spectroscopy 54(3), 413–419.
[DOI](https://doi.org/10.1366/0003702001949500).

### Mathematical principle

The default `itoolbox` profile fits SIMPLS within each fixed candidate window and selects the first window attaining the minimum pooled validation RMSE. The `mdatools` profile starts with no windows and greedily adds the window whose combined columns give the lowest error. It can stop early or search the configured path before selecting the best addition step.

For `itoolbox`, choose the fixed window $J$ with smallest $\sqrt{\sum_{i,r}(y_{ir}-\hat y_{ir,J})^2/(nq)}$ using $n$ held-out rows and $q$ responses at the requested component count. For `mdatools`, at each step score the columns from $S\cup\{J\}$ for every unused window $J$, where $S$ is the set already selected. For each trial, accept successive component counts while every response RMSE is nonincreasing (a tie stops a two-count search). With `wold` and more than two feasible counts, require each RMSE to be at most $\sqrt{0.95}$ times the previous value. Rank trials by the RMSE of the response and keep the first minimum on the addition path. Several responses are refused, except with `scoring=r2`, which averages $R^2$ over them. The full-spectrum model is scored as a diagnostic.

### Appropriate uses

Choose wavelength intervals by their held-out PLS calibration error.

Use to select contiguous bands when nearby wavelengths may share chemical information. A coarse window grid can split or dilute informative peaks. Use outer validation to include the effect of searching multiple windows.

### Limits and validation

64 cases pass, including Wold and multiple-window profiles, maximum absolute 3.33e-15 and relative 1.39e-14.

### Implementation

The generic selector exposes both profiles and the selected feature support. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).

mdatools::ipls(method='forward') 0.15.0. preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options. Use the mdatools compatibility profile for the package's search. The native iToolbox profile applies the paper's interval search convention.

### Sources and provenance

Current implementation: [cpp/src/core/interval_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).

## Qualification

Primary reference: mdatools::ipls(method='forward') 0.15.0.
preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options.

[Package source or manual](https://mda.tools/docs/ipls.html)

preset=mdatools, one response, explicit CV folds and interval bounds. Map the component cap, component_selection, max_steps and full_path to the package options.
Selected variables, interval path and CV outputs.

64 cases pass, including Wold and multiple-window profiles, maximum absolute 3.33e-15 and relative 1.39e-14. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_mdatools_intervals.py:test_mdatools_interval_search`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_interval_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L90). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IntervalSelect(*, n_components=2, interval_width=10, interval_step=1, cv=3, search='single_window', component_selection='minimum', max_steps=1, full_path=False, scoring='rmse', combination_method='union', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8048).

```python
from n4m.roles import IntervalSelect

model = IntervalSelect()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_interval_select(n_components = 2L, interval_width = 10L, interval_step = 1L, cv = 3L, search = "single_window", component_selection = "minimum", max_steps = 1L, full_path = FALSE, scoring = "rmse", combination_method = "union", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1975).

```r
library(n4m)
spec <- n4m_interval_select()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.interval_select');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`IntervalSelect.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8730).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IntervalSelect();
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
let id = "selection.interval_select";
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

- 📐 **Primary** — mdatools::ipls(method='forward') (R, established-package): Use preset=mdatools. 64 cases pass, including Wold and multiple-window profiles, maximum absolute 3.33e-15 and relative 1.39e-14.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 64 cases pass, including Wold and multiple-window profiles, maximum absolute 3.33e-15 and relative 1.39e-14. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_mdatools_intervals.py:test_mdatools_interval_search`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)