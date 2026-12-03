# `rep_select` — REP — Recursive Elimination of Predictors

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

REP-PLS repeated coefficient pruning (§18 Phase 5s)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_steps` | `int` | `10` | current public binding signature |
| `min_features` | `int \| None` | `None` | current public binding signature |
| `remove_count` | `int` | `1` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |
| `rep_ratio` | `float` | `0.5` | registry benchmark cell value |
| `rep_vip_threshold` | `float` | `0.5` | registry benchmark cell value |
| `rep_repeats` | `int` | `3` | registry benchmark cell value |

## Explanations

### Bibliographic source

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69. https://doi.org/10.1016/j.chemolab.2012.07.010 — same review as `shaving_select`; §3.3 *Recursive elimination* introduces the fixed-count variant implemented here.

### Mathematical principle

REP removes a **fixed count** of features per recursive step (rather than a fraction as in shaving). At each step, sort features by absolute coefficient score, remove the $m$ lowest, refit, record CV-RMSE. Return the subset with lowest CV-RMSE across all retained trajectories.

Useful when the analyst wants control over total iteration count: with $m$ features removed per step, the process terminates in $\lceil p / m \rceil$ iterations. Same intent as shaving but with linear instead of geometric decay.

### Appropriate uses

Iterative elimination based on regression-coefficient-derived variable importance for parsimonious calibration.

### Limits and validation

Coefficient rankings inherit scaling and collinearity sensitivity, and repeated validation queries can bias model choice.

### Implementation

`n4m_feature_selection_rep_select`.

### Sources and provenance

Current implementation: [cpp/src/core/rep_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/rep_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_rep_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L357). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import REP
```

Source signature: `REP(*, n_components: int = 2, n_steps: int = 10, min_features: int | None = None, remove_count: int = 1, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L452)).

**R (source-verified):** [`rep_select(X, Y, n_components, n_steps = 10L, min_features = 5L, remove_count = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`rep_select(X, Y, n_components, n_steps, min_features, remove_count)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/rep_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R SIMPLS coefficients rank the variables on the current subset. The first minimum validation error along the fixed-count removal path wins.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::rep_pls` — repeated VIP-thresholded variable selection.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)