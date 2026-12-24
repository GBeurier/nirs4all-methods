# `uve_select` — UVE — Uninformative Variable Elimination

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::mcuve_pls)

## Description

UVE noise-thresholded selection

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). With `resampling=monte_carlo` it is the largest number tried by cross-validation. Minimum `1`. |
| `noise_features` | `int` | `0` | Number of artificial predictors in `plan`. Zero uses one per wavelength, as `plsvarsel` always does. Minimum `0`. |
| `noise_scale` | `double` | `1e-10` | Upper bound on uniform artificial variables. Use 1 for stock Monte Carlo replay. Minimum `0.0`. |
| `noise_seed` | `int` (optional) | `0` | Seed for the appended noise variables. Minimum `0`. |
| `min_features` | `int` | `0` | Minimum retained wavelength count. Minus one uses the requested component count. Zero disables completion and the `plsvarsel` replacement. Minimum `-1`. |
| `cv` | `int` | `0` | Number of folds in `plan`, with zero selecting leave-one-out in the absence of supplied folds. `plsvarsel` requires zero. Minimum `0`. |
| `resampling` | `enum` | `"plan"` | Use the supplied validation plan or sample calibration subsets with an inner leave-one-out component search. Values are `plan`, `monte_carlo`. |
| `n_runs` | `int` | `3` | Number of calibration resamples in the Monte Carlo procedure. Minimum `2`. |
| `ratio` | `double` | `0.75` | Fraction of rows drawn without replacement per plsVarSel replicate. Minimum `0.0`. Maximum `1.0`. |
| `stability_threshold` | `double` | `-1.0` | In the Monte Carlo procedure, a nonnegative reliability cutoff or minus one for the maximum artificial stability. Minimum `-1.0`. |
| `small_support_fallback` | `bool` | `false` | Replace at most A+1 raw picks by the top A stability scores when completion is enabled. |
| `threshold_percentile` | `double` | `-1.0` | Percentile of absolute noise stability in Monte Carlo resampling. Negative one disables the override. Mutually exclusive with a fixed stability threshold. Minimum `-1`. Maximum `100`. |
| `preset` | `enum` | `"none"` | plsvarsel chooses Monte Carlo subsets, unit-amplitude noise and the small-support replacement when completion is enabled. Values are `none`, `plsvarsel`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `plsvarsel` | plsVarSel 0.10.0 mcuve_pls | `resampling=monte_carlo` | `noise_scale=1.0`, `small_support_fallback=true` |

## Explanations

### Bibliographic source

Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. Verified primary link: [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

### Mathematical principle

The default `plan` procedure appends low-amplitude uniform noise (default amplitude $10^{-10}$) and takes coefficient stabilities across training folds, using leave-one-out when `cv` is zero and no folds are supplied. The `plsvarsel` preset uses one uniform $[0,1)$ column per original feature and a configurable number of random calibration subsets of $\lfloor n\,\mathrm{ratio}\rfloor$ rows, selecting the component count by leave-one-out PRESS within each subset. It requires a single response and generates its own subsets.

In `plan`, each variable's stability is the maximum across responses of $|\bar b|/\max(s,\epsilon)$, where $s$ is the sample standard deviation of the coefficient across fits and $\epsilon$ is machine epsilon. In the single-response `plsvarsel` preset, stability is $|\bar b|/s$ for positive sample SD and zero when $s=0$. Both procedures keep real wavelengths whose stability strictly exceeds the cutoff. The cutoff is the largest noise stability unless supplied for the Monte Carlo procedure. Centner completion appends the highest-ranked remaining wavelengths to reach the requested minimum. With `small_support_fallback` enabled and a nonzero `min_features`, the selector replaces a raw subset of at most $A+1$ wavelengths with the top $A$, where $A=\min(k,n,p)$ for $k$ requested components, $n$ rows and $p$ real wavelengths. The generic minimum is applied after any replacement. Set `min_features=0` to keep the raw threshold result.

### Appropriate uses

Remove wavelengths whose coefficient stability is comparable to that of synthetic noise variables.

Use to screen wavelengths against artificial noise before fitting a final calibration. Choose the procedure to match the calibration resampling and noise convention.

### Limits and validation

The cutoff depends on the folds and on the number of artificial variables; UVE must be rerun inside each validation fold.

### Implementation

The selector reports raw_selected_indices before any minimum-size completion. The option min_features=-1 completes short Centner supports to n_components. The default min_features=0 returns the raw support. For plsVarSel 0.10.0 mcuve_pls, use preset=plsvarsel, n_runs=N, ratio=ratio and stability_threshold=MCUVE.threshold (-1 for automatic). The preset appends unit-amplitude noise and tunes each calibration subset by LOO PRESS. With min_features=-1, a raw support of size at most A+1 is replaced by the top A features in descending absolute reliability, where A=min(n_components,n,p). The draw stream is one column-major noise matrix followed by one full row permutation per replicate. Cai’s noise-free reliability procedure is available as [selection.stability](stability_select.md).

The primary R `plsVarSel::mcuve_pls` 0.10.0 reference applies to the Monte Carlo procedure. Replay shares the unit-amplitude noise and calibration draws and checks the raw and completed supports in package order. Three live comparisons of reliability and cutoff have max absolute 7.82e-13 and max relative 1.49e-14. The Centner jackknife remains the default. Cai et al.'s MC-UVE coefficient stability without artificial noise is exposed separately as `selection.stability`.

### Sources and provenance

Current implementation: [cpp/src/core/uve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/uve_selection.cpp).

## Qualification

Primary reference: plsVarSel::mcuve_pls 0.10.0.
preset=plsvarsel, nondegenerate numeric single response, at least three calibration rows and ratio below one. Matches stock N, ratio and MCUVE.threshold, including support order.

Exact support sets and atol 1e-12 + rtol 1e-10 elementwise for numeric scores.
`benchmarks/cross_binding/tests/test_uve_published_reference.py:test_plsvarsel_raw_and_completed_uve`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_uve_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L123) · [`n4m_feature_selection_uve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L712). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`UVE(*, n_components=2, noise_features=0, noise_scale=1e-10, noise_seed=None, min_features=0, cv=0, resampling='plan', n_runs=3, ratio=0.75, stability_threshold=-1, small_support_fallback=False, threshold_percentile=-1, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8483).

```python
from n4m.roles import UVE

model = UVE()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_uve(n_components = 2L, noise_features = 0L, noise_scale = 1e-10, noise_seed = NULL, min_features = 0L, cv = 0L, resampling = "plan", n_runs = 3L, ratio = 0.75, stability_threshold = -1.0, small_support_fallback = FALSE, threshold_percentile = -1.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2035).

```r
library(n4m)
spec <- n4m_uve()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.uve');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`UVE.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L9242).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.UVE();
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
let id = "selection.uve";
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

- 📐 **Primary** — plsVarSel::mcuve_pls (R, established-package): Use preset=plsvarsel for Monte Carlo resampling. CRAN plsVarSel 0.10.0 with pls 2.8-5. Stock runif and sample draws are injected. The Centner jackknife default has no independently verified implementation.. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Exact selection and order; numeric atol 1e-12 plus rtol 1e-10. `benchmarks/cross_binding/tests/test_mc_uve_plsvarsel_reference.py:test_mc_uve_plsvarsel_live_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)