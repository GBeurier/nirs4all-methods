# `bipls_select` — biPLS — Backward Interval PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

biPLS backward interval elimination

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `interval_width` | `int` | `10` | current public binding signature |
| `min_intervals` | `int` | `2` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Leardi, R. & Nørgaard, L. (2004). *Sequential application of backward interval partial least squares and genetic algorithms for the selection of relevant spectral regions*. Journal of Chemometrics 18(11), 486–497. DOI [10.1002/cem.893](https://doi.org/10.1002/cem.893).

### Mathematical principle

Partition columns into disjoint intervals of `interval_width`, with a shorter final band when needed. Starting from the full model, remove the interval whose exclusion yields the lowest pooled CV RMSE at each step. Evaluate the path down to `min_intervals`, then return the best subset, including the full model if it wins. Each fit uses a fixed number of centred, unscaled SIMPLS components.

### Appropriate uses

Backward elimination of predefined spectral intervals using PLS validation error.

### Limits and validation

Greedy deletion cannot recover removed intervals and repeated CV comparison can produce optimistic subset estimates.

The current primary is R `pls` 2.8-5 (`_BackwardPlsReference`, 8/8 archived exact masks). R `mdatools::ipls(method = 'backward')` 0.15.0 remains a known-divergence secondary. The candidate comparison returned **PRIMARY FAIL** with matched contiguous folds and interval limits. The package can choose fewer components at a candidate fit and excludes the full model from the final path minimum. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/bipls_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/bipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bipls_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_bipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L358). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import BiPLS
```

Source signature: `BiPLS(*, n_components: int = 2, interval_width: int = 10, min_intervals: int = 2, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L568)).

**R (source-verified):** [`bipls_select(X, Y, n_components, interval_width = 10L, min_intervals = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`bipls_select(X, Y, n_components, interval_width, min_intervals)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/bipls_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_mdatools`** (R · mdatools) — `mdatools` 0.15.0 · diagnostic comparison — R `mdatools::ipls(method='backward')` — biPLS elimination. Returns variables from intervals that survive the backward sweep.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit on the greedy removal path with identical folds. The selected mask minimizes pooled validation error across visited subsets.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)