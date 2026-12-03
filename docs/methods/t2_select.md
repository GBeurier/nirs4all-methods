# `t2_select` — Hotelling T² loading selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

T²-PLS loading-weight selection (§18 Phase 5l)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `alpha_thresholds` | `—` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `min_selected` | `int \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T. (2016). *Hotelling T² based variable selection in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 154, 23–28. https://doi.org/10.1016/j.chemolab.2016.03.020 — proposes T²-PLS, the loading-weights-level Hotelling T² selector. See also Wold, Sjöström & Eriksson (2001), Chemometrics and Intelligent Laboratory Systems 58(2), 109–130 §6.2 for the original T²-vs-VIP discussion in PLS.

### Mathematical principle

The routine derives a variable statistic from PLS weight contributions and compares it with a cutoff based on a Beta quantile $B_{1-\alpha}(a/2,(p-a-1)/2)$ and factor $(p-1)^2/p$. Variables above the cutoff are selected; the highest statistics fill any `min_selected` shortfall. It repeats this process for each supplied alpha, evaluates a PLS cross-validation fit for every resulting subset, and reports both `selected_indices_best_error` (smallest CV RMSE) and `selected_indices_min_set` (fewest variables, then CV-RMSE tie-break).

### Appropriate uses

Screening variables by their contribution to leverage in the implemented PLS weight space.

### Limits and validation

The cutoff uses a Beta quantile with an implementation-specific weight-based statistic, not the archived F-limit/top-k algorithm; min_selected may add variables.

### Implementation

This is not the F control-limit plus top-k procedure formerly documented. Beta-quantile parameter validity and the fallback selected count depend on p and a; alpha selection and its CV must be performed inside an outer validation loop to avoid selection leakage.

### Sources and provenance

Current implementation: [cpp/src/core/t2_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/t2_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_t2_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L277). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import T2
```

Source signature: `T2(alpha_thresholds, *, n_components: int = 2, min_selected: int | None = None)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L593)).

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