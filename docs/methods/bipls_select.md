# `bipls_select` — biPLS — Backward Interval PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (iToolbox bipls.m)

## Description

biPLS backward interval elimination

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_intervals` | `int` | `10` | current public binding signature |
| `min_intervals` | `int` | `1` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Leardi, R. & Nørgaard, L. (2004). *Sequential application of backward interval partial least squares and genetic algorithms for the selection of relevant spectral regions*. Journal of Chemometrics 18(11), 486–497. DOI [10.1002/cem.893](https://doi.org/10.1002/cem.893).

### Mathematical principle

Implements Nørgaard's iToolbox `bipls.m`. Split the columns into `n_intervals` equidistant intervals; when the width does not divide the column count, the first intervals take one extra column. Starting from the full model, remove at each step the interval whose exclusion gives the lowest RMSECV, the first one on ties, until `min_intervals` remain. Every model mean-centres X and autoscales Y within each calibration segment, fits NIPALS PLS with 1 to `n_components` components and scores the first local minimum of its pooled RMSECV. The result is the subset with the lowest RMSECV on the path, the full model included; `rmse_path`, `components_path` and `removed_intervals` give the whole elimination table that `bipls.m` prints. `n4m_feature_selection_bipls_select_v2` implements it; the ABI 2.28 symbol, with fixed components and width-based intervals, is refused.

### Appropriate uses

Backward elimination of predefined spectral intervals using PLS validation error.

### Limits and validation

Greedy deletion cannot recover removed intervals and repeated CV comparison can produce optimistic subset estimates.

The primary is the authors' iToolbox `bipls.m` in GNU Octave 10.3, files pinned by SHA-256 and never redistributed: all 62 lane cases match exact supports and every trace within atol 1e-12 + rtol 1e-10. R `mdatools::ipls(method = 'backward')` 0.15.0 is a known-divergence secondary: it picks components by its own rule and stops at the best model, which excludes the full model. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/bipls_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/bipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bipls_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_bipls_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L401) · [`n4m_feature_selection_bipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L565). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import BiPLS
```

Source signature: `BiPLS(*, n_components: int = 2, n_intervals: int = 10, min_intervals: int = 1, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L605)).

**R (source-verified):** [`bipls_select(X, Y, n_components, n_intervals = 10L, min_intervals = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`bipls_select(X, Y, n_components, n_intervals, min_intervals)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/bipls_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — iToolbox bipls.m (GNU Octave, authors-code): Nørgaard's iToolbox bipls.m (github.com/ucph-chemometrics/iToolbox at 6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba, files pinned by SHA-256, not redistributed: no license), GNU Octave 10.3. The native and published calls use the same calibration matrix.

- **Secondary** — mdatools 0.15.0 ipls(method = 'backward') (R) · `known-divergence` · measured in the campaign: mdatools ipls(method = 'backward') chooses each model's component count with its own rule and returns the model before the first RMSECV increase, never the full model, whereas bipls.m scores every model at its first local RMSECV minimum and reports the whole elimination path, from which the lowest RMSECV, full model included, is selected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_itoolbox_published.py:test_itoolbox_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)