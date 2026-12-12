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

|-

### Appropriate uses

Selecting contiguous spectral intervals when bands are expected to carry joint chemical information.

### Limits and validation

The answer depends on interval partition and width; coarse boundaries can split or dilute informative peaks.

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