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

Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & Engelsen, S. B. (2000). *Interval Partial Least-Squares Regression (iPLS): A Comparative Chemometric Study with an Example from Near-Infrared Spectroscopy*. Applied Spectroscopy 54(3), 413–419. DOI [10.1366/0003702001949500](https://doi.org/10.1366/0003702001949500).

### Mathematical principle

Score every complete contiguous window of `interval_width` columns at the specified `interval_step`. Return the first window with the lowest pooled held-out RMSE. The native role fits a fixed number of centred, unscaled SIMPLS components within each calibration fold. This is iPLS (Nørgaard et al. 2000) read at a fixed component count, the locked mode of iToolbox `iplsplot`.

### Appropriate uses

Selecting contiguous spectral intervals when bands are expected to carry joint chemical information.

### Limits and validation

The answer depends on interval partition and width; coarse boundaries can split or dilute informative peaks.

The primary is the authors' iToolbox `ipls.m` in GNU Octave 10.3, files pinned by SHA-256 and never redistributed, called with the native windows as manual intervals and read at `n_components`: all 62 lane cases match exact supports and every trace within atol 1e-12 + rtol 1e-10. The domain is a single response: `ipls.m` autoscales Y, which changes PLS2 fits but not PLS1. R `mdatools::ipls(method = 'forward')` 0.15.0 is a known-divergence secondary: it chooses the component count of each window and adds windows by forward search. The catalog also retains the independent exhaustive window profile. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/interval_selection.cpp`.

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