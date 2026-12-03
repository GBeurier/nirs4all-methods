# `ipw_select` — IPW — Iterative Predictor Weighting

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

IPW-PLS iterative predictor weighting (§18 Phase 5t)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `n_iterations` | `int` | `20` | current public binding signature |
| `damping` | `float` | `0.5` | current public binding signature |
| `weight_floor` | `float` | `1e-06` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Forina, M., Casolino, C. & Pizarro Millán, C. (1999). *Iterative predictor weighting (IPW) PLS: a technique for the elimination of useless predictors in regression problems*. Journal of Chemometrics 13(2), 165–184. https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2<165::AID-CEM535>3.0.CO;2-Y

### Mathematical principle

IPW iteratively re-weights features in $\mathbf{X}$ by their importance, refits PLS on the re-weighted data, and tracks the score path. Weights are derived from coefficient magnitude after each fit; the iteration converges to a stable importance ranking.

Compared to single-fit coefficient ranking, IPW's iterative refinement gives more stable rankings when the calibration set is small or noisy. Exposes both the score path (for diagnostic) and the weight path (for interpretation).

### Appropriate uses

Iteratively reweighting predictors from PLS coefficients to concentrate a model on consistently influential wavelengths.

### Limits and validation

The update is heuristic and can amplify early ranking errors; convergence does not establish causal relevance.

### Implementation

`n4m_feature_selection_ipw_select`.

### Sources and provenance

Current implementation: [cpp/src/core/ipw_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ipw_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_ipw_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L369). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import IPW
```

Source signature: `IPW(top_k: int, *, n_components: int = 2, n_iterations: int = 20, damping: float = 0.5, weight_floor: float = 1e-06, n_folds: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L479)).

**R (source-verified):** [`ipw_select(X, Y, n_components, n_iterations = 10L, top_k = 10L, damping = 0.5, weight_floor = 1e-6)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`ipw_select(X, Y, n_components, n_iterations, top_k, damping, weight_floor)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/ipw_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R SIMPLS coefficients drive damped weights with a common floor. Contiguous-fold validation selects the first minimum-error top-k mask.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::ipw_pls` — iterative predictor weighting with the RC filter.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)