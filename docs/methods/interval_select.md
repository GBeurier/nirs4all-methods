# `interval_select` — iPLS — Interval PLS (moving-window)

_Group_: **Variable selector** · _Registry tolerance_: `1e-06`

## Description

Interval/iPLS forward selection

> **Registry note** — Select one fixed-width window by pooled CV prediction error. R pls supplies independent SIMPLS fits on the same folds.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `interval_width` | `int` | `5` | registry benchmark cell value |
| `interval_step` | `int` | `2` | registry benchmark cell value |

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

The iToolbox primary matched exact supports and the measured traces on all 62 cases. The
matched mdatools profile passed all 62 archived replay cells, with maxima 3.34e-15 absolute
and 1.39e-14 relative. It also passed 16 Wold and early-stop control cells. The replay
compares selected variables, intervals, component counts and RMSE trajectories. See the [published selector
protocol](../parity/selector_published_references.md#deterministic-selectors) and the
<a href="../divergence-register.html#ipls-mdatools-forward-component-path">mdatools forward search convention</a>.

### Implementation

The generic selector exposes both profiles and the selected feature support. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).

To reproduce the primary iToolbox `ipls.m` in GNU Octave 10.3, use `profile=itoolbox`, one
response, identical folds and explicit candidate windows and a fixed component count.

To reproduce the R mdatools 0.15.0 `ipls(method='forward')` secondary, use
`profile=mdatools`, one response, identical folds and explicit matching interval boundaries.
Match `n_components` to the component cap, `component_selection=minimum` to `ncomp.selcrit='min'`
or `wold` to `ncomp.selcrit='wold'`, `max_steps` to `int.niter` and `full_path` to `full`. The
extra controls apply only in the mdatools profile. The full model is a diagnostic. When added
windows overlap, the local fit uses their concatenated columns and the exported support is
their unique union.

### Sources and provenance

Current implementation: [cpp/src/core/interval_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_interval_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L90). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`interval_select(X, Y, n_components, interval_width = 10L, step = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`interval_select(X, Y, n_components, interval_width, step)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/interval_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_mdatools`** (R · mdatools) — `mdatools` 0.15.0 · diagnostic comparison — Related R mdatools forward iPLS. It uses Venetian blinds and can select a union of several windows.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — Independent R pls SIMPLS fits on identical contiguous folds. The first minimum of pooled held-out error selects one fixed-width band.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)