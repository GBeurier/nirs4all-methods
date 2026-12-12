# `t2_select` — Hotelling T² loading selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

T²-PLS loading-weight selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `alpha_thresholds` | `—` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `min_selected` | `int \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T. (2016). *Hotelling T² based variable selection in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 154, 23–28. DOI [10.1016/j.chemolab.2016.03.001](https://doi.org/10.1016/j.chemolab.2016.03.001).

### Mathematical principle

Fit centred, unscaled PLS with a fixed component count on the full calibration matrix. Compute rounded Hotelling T² scores across variables in the resolved loading-weight space. For each alpha, retain variables above the rounded beta limit, fill any minimum-count shortfall by T² rank, and score the subset by pooled held-out RMSE. Report the lowest-error and smallest subsets, with lower CV RMSE breaking a smallest-set tie.

### Appropriate uses

Screening variables by their contribution to leverage in the implemented PLS weight space.

### Limits and validation

The cutoff uses a Beta quantile with an implementation-specific weight-based statistic, not the archived F-limit/top-k algorithm; min_selected may add variables.

The current primary is R `pls` 2.8-5 (`_T2WeightPlsReference`, 8/8 archived exact masks). R `plsVarSel::T2_pls` 0.10.0 remains a known-divergence secondary. The candidate comparison returned **PRIMARY FAIL**. The first chart uses CV-selected loading weights fitted on the reference calibration split. Its subset choice uses external-test RMSE, whereas native ranks subsets by pooled CV RMSE. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/t2_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/t2_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/t2_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_t2_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L298). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import T2
```

Source signature: `T2(alpha_thresholds, *, n_components: int = 2, min_selected: int | None = None)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L620)).

**R (source-verified):** [`t2_select(X, Y, n_components, alpha_thresholds, min_selected = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`t2_select(X, Y, n_components, alpha_thresholds, min_selected)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/t2_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R SIMPLS projection weights, covariance, and qbeta limits. The rounded weight distances define candidates selected by shared validation folds.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::T2_pls` — Hotelling T² loading-weight selection. Same idea as pls4all's T2_select.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)