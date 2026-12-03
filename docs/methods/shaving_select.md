# `shaving_select` — Shaving (recursive elimination)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Shaving iterative variable trimming

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_steps` | `int` | `10` | current public binding signature |
| `min_features` | `int \| None` | `None` | current public binding signature |
| `shave_fraction` | `float` | `0.2` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69 (§3.2 Shaving). Verified primary link: [https://doi.org/10.1016/j.chemolab.2012.07.010](https://doi.org/10.1016/j.chemolab.2012.07.010).

### Mathematical principle

Shaving recursively eliminates a fraction $\rho \in (0, 1)$ of the lowest-scoring features at each step, refits PLS, and tracks the CV-RMSE of the shrinking subset. The subset with the lowest recorded CV-RMSE across the whole shaving trajectory is returned.

Compared to backward variable elimination (BVE — see next), shaving removes a **batch** of features per step instead of one, which is faster ($O(\log p)$ steps vs $O(p)$) but more aggressive — a single bad shave removes many useful features irrecoverably. Recommended $\rho \le 0.2$ to keep shave granularity reasonable.

### Appropriate uses

Backward elimination of low-importance wavelengths to trace a nested sequence of compact PLS models.

### Limits and validation

Removed variables cannot re-enter and correlated importance rankings are unstable; subset choice can overfit CV.

### Implementation

`n4m_feature_selection_shaving_select`.

### Sources and provenance

Current implementation: [cpp/src/core/shaving_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/shaving_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_shaving_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L247). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import Shaving
```

Source signature: `Shaving(*, n_components: int = 2, n_steps: int = 10, min_features: int | None = None, shave_fraction: float = 0.2, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L399)).

**R (source-verified):** [`shaving_select(X, Y, n_components, n_steps = 10L, min_features = 5L, shave_fraction = 0.1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`shaving_select(X, Y, n_components, n_steps, min_features, shave_fraction)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/shaving_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit with coefficient-magnitude trimming and pooled validation error along the prescribed shaving path.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::shaving(method='SR')` — iterative SR-shaving of low-importance features. The R CV policy is separate from the native contiguous-fold plan.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)