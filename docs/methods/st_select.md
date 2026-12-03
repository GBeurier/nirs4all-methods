# `st_select` — ST-PLS — Score Threshold selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

ST-PLS soft-thresholded sparse PLS (§18 Phase 5u)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `thresholds` | `—` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `min_selected` | `int \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69. https://doi.org/10.1016/j.chemolab.2012.07.010 — same review as `shaving_select`; §3.4 *Score-threshold methods* covers the deterministic-threshold family implemented here.

### Mathematical principle

Apply deterministic thresholds on the standardised coefficient (or VIP) scores: keep features whose absolute score exceeds the threshold $\tau$, with a minimum-retained fallback to avoid the empty selection. The benchmark scans a grid of thresholds and returns the subset with lowest CV-RMSE.

Conceptually similar to UVE but uses absolute thresholds rather than noise-baseline-relative ones. Less elegant but cheaper since no augmented noise matrix is needed.

### Appropriate uses

Removing wavelengths with small stability-normalized PLS coefficients.

### Limits and validation

Reliability estimates depend on the resampling design, and the ratio becomes unstable when coefficient variability is poorly estimated.

### Implementation

`n4m_feature_selection_st_select`.

### Sources and provenance

Current implementation: [cpp/src/core/st_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/st_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_st_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L383). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import ST
```

Source signature: `ST(thresholds, *, n_components: int = 2, min_selected: int | None = None)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L512)).

**R (source-verified):** [`st_select(X, Y, n_components, thresholds, min_selected = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`st_select(X, Y, n_components, thresholds, min_selected)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/st_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R SIMPLS coefficient magnitudes are normalized by their maximum. The shared threshold grid and validation rule select the subset.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::stpls` (Sæbø et al. 2008) — soft-threshold PLS variable selection. We sweep the shrink parameter and pick the most aggressive shrinkage that still keeps ≥ `min_selected` features non-zero (mirrors pls4all's min-selected guard).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)