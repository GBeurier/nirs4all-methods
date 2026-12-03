# `bve_select` — BVE — Backward Variable Elimination

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Backward Variable Elimination (§18 Phase 5k)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_steps` | `int` | `10` | current public binding signature |
| `min_features` | `int \| None` | `None` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T. et al. (2011). *A Partial Least Squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. DOI [10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27).

### Mathematical principle

Starting from the full variable set, the routine performs exactly `n_steps` backward-elimination rounds. At every round it scores every available one-variable removal by CV RMSE, removes the candidate with the smallest RMSE, and stores the resulting subset. It finally returns the stored step whose CV RMSE is smallest over the complete trajectory; it does not stop when a single removal increases RMSE.

### Appropriate uses

Backward variable elimination using a PLS-derived relevance score.

### Limits and validation

The greedy path is not globally optimal. Correlated predictors can exchange predictive signal, making the removal order and the selected trajectory step unstable; repeat the whole elimination inside an outer validation protocol rather than treating one CV minimum as unbiased evidence.

### Implementation

`cpp/src/core/bve_selection.cpp` evaluates the CV RMSE of every one-variable removal at each of the exact `n_steps`, records all generated subsets, then returns the global RMSE minimum. The registry's `plsVarSel::bve_pls` reference documents the canonical comparison; it does not establish identical behavior for every compatibility path.

### Sources and provenance

Current implementation: [cpp/src/core/bve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bve_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_bve_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L259). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import BVE
```

Source signature: `BVE(*, n_components: int = 2, n_steps: int = 10, min_features: int | None = None, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L427)).

**R (source-verified):** [`bve_select(X, Y, n_components, n_steps = 10L, min_features = 5L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`bve_select(X, Y, n_components, n_steps, min_features)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/bve_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit on the greedy removal path with identical folds. The selected mask minimizes pooled validation error across visited subsets.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::bve_pls` — backward variable elimination with VIP filter.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)