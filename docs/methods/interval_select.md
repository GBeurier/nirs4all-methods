# `interval_select` — iPLS — Interval PLS (moving-window)

_Group_: **Variable selector** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference, recorded draws** (mdatools::ipls(method='forward'))

## Description

Interval/iPLS forward selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `interval_width` | `int` | `10` | Width (in variables) of each contiguous spectral interval. |
| `interval_step` | `int` | `1` |  |
| `cv` | `int` | `3` |  |
| `search` | `enum` | `single_window` | Choices: single_window, forward_stepwise |
| `component_selection` | `enum` | `minimum` | Choices: minimum, wold, fixed |
| `max_steps` | `int` | `1` |  |
| `full_path` | `bool` | `False` |  |
| `scoring` | `enum` | `rmse` | Choices: rmse, r2 |
| `combination_method` | `enum` | `union` | Choices: union, best |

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

For `itoolbox`, choose the fixed window $J$ with smallest $\sqrt{\sum_{i,r}(y_{ir}-\hat y_{ir,J})^2/(nq)}$ using $n$ held-out rows and $q$ responses at the requested component count. For `mdatools`, at each step score the columns from $S\cup\{J\}$ for every unused window $J$, where $S$ is the set already selected. For each trial, accept successive component counts while every response RMSE is nonincreasing (a tie stops a two-count search). With `wold` and more than two feasible counts, require each RMSE to be at most $\sqrt{0.95}$ times the previous value. Rank trials by the first response's RMSE and keep the first minimum on the addition path. The full-spectrum model is scored as a diagnostic.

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

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`interval_select(X, Y, n_components = 2L, interval_width = 10L, step = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- interval_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`interval_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/interval_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.interval_select(X, Y);
```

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