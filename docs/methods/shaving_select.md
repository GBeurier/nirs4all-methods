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

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in Partial Least Squares Regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69. DOI [10.1016/j.chemolab.2012.07.010](https://doi.org/10.1016/j.chemolab.2012.07.010).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Fit centred, unscaled PLS at each step and rank the active variables by absolute regression coefficient magnitude (largest across responses). Remove at least one feature using the ceiling of `shave_fraction` times the active count, bounded by `min_features`. Return the lowest pooled CV RMSE subset on the fixed `n_steps` path.

### Appropriate uses

Backward elimination of low-importance wavelengths to trace a nested sequence of compact PLS models.

### Limits and validation

Removed variables cannot re-enter and correlated importance rankings are unstable; subset choice can overfit CV.

The current primary is R `pls` 2.8-5 (`_ShavingPlsReference`, 8/8 archived exact masks). R `plsVarSel::shaving` 0.10.0 remains a known-divergence secondary. The candidate comparison returned **PRIMARY FAIL** with matched SIMPLS, regression coefficients and consecutive folds. The package rounds the removal count to nearest and sizes its own path from `min.left`. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/shaving_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/shaving_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/shaving_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_shaving_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L267). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import Shaving
```

Source signature: `Shaving(*, n_components: int = 2, n_steps: int = 10, min_features: int | None = None, shave_fraction: float = 0.2, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L428)).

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