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

Leardi, R. & Nørgaard, L. (2004). *Sequential application of backward interval partial least
squares and genetic algorithms for the selection of relevant spectral regions*. Journal of
Chemometrics 18(11), 486–497. [DOI](https://doi.org/10.1002/cem.893).

### Mathematical principle

Partition channels as evenly as possible into contiguous intervals. Fit and score the subsets obtained by omitting one interval at a time, then continue backwards from the best omission. The default `itoolbox` path compares the full model with all retained elimination steps. The `mdatools` profile uses the full model as a diagnostic and selects among subsets after at least one removal.

Let $S$ be the current set of intervals. At each step compare the CV errors of PLS fits on $S\setminus\{j\}$ for each $j\in S$, then remove the interval giving the smallest error. In `itoolbox` the full model can win. In `mdatools` rank subsets by the first response's pooled RMSE after component selection. Accept successive component counts while every response RMSE is nonincreasing (a tie stops a two-count search). For `wold` with more than two feasible counts, each response RMSE must be at most $\sqrt{0.95}$ times its previous value. Select the first minimum on the removal path.

### Appropriate uses

Identify spectral regions that improve prediction by iteratively removing candidate wavelength intervals.

Backward elimination of predefined spectral intervals using PLS validation error.

Greedy deletion cannot recover removed intervals and repeated CV comparison can produce optimistic subset estimates.

### Limits and validation

The iToolbox primary matched exact supports and the measured traces on all 62 cases. The
matched mdatools profile passed all 61 archived replay cells, with maxima 5.88e-15 absolute
and 9.07e-14 relative. It also passed 16 Wold and early-stop control cells. The replay
compares selected variables, intervals, component counts and RMSE trajectories. See the [published selector
protocol](../parity/selector_published_references.md#deterministic-selectors) and the
<a href="../divergence-register.html#bipls-mdatools-backward-path">mdatools backward search convention</a>.

### Implementation

The generic selector exposes both profiles. The direct n4m_feature_selection_bipls_select_v2
entry point exposes the iToolbox path and its removal trace. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).

To reproduce the primary iToolbox `bipls.m` in GNU Octave 10.3, use `profile=itoolbox`, one
response, identical folds and explicit equal-interval boundaries and the same minimum
retained interval count.

To reproduce the R mdatools 0.15.0 `ipls(method='backward')` secondary, use
`profile=mdatools`, one response, identical folds and explicit matching interval boundaries.
Match `n_components` to the component cap, `component_selection=minimum` to `ncomp.selcrit='min'`
or `wold` to `ncomp.selcrit='wold'`, `max_steps` to `int.niter` and `full_path` to `full`. The
extra controls apply only in the mdatools profile. The full model is a diagnostic only, and
the first actual removal can win.

### Sources and provenance

Current implementation: [cpp/src/core/bipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bipls_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_bipls_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L442) · [`n4m_feature_selection_bipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L603). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import BiPLS
```

Source signature: `BiPLS(*, n_components: int = 2, n_intervals: int = 10, min_intervals: int = 1, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L610)).

**R (source-verified):** [`bipls_select(X, Y, n_components, n_intervals = 10L, min_intervals = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`bipls_select(X, Y, n_components, n_intervals, min_intervals)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/bipls_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — iToolbox bipls.m (GNU Octave, authors-code): Nørgaard's iToolbox bipls.m (github.com/ucph-chemometrics/iToolbox at 6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba, files pinned by SHA-256, not redistributed: no license), GNU Octave 10.3. The native and published calls use the same calibration matrix.

- **Secondary** — mdatools 0.15.0 ipls(method = 'backward') (R) · `equivalent-on-domain` · measured in the campaign: Matched folds and explicit equal-interval limits; one response, component rules min and wold, with full traversal or early stopping.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_itoolbox_published.py:test_itoolbox_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)