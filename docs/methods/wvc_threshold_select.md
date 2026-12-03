# `wvc_threshold_select` — WVC-threshold selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

WVC threshold-based selection (§18 Phase 5r)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `normalize` | `bool` | `True` | current public binding signature |
| `score_threshold` | `float` | `0.0` | current public binding signature |
| `threshold_factor` | `float` | `1.0` | current public binding signature |
| `min_selected` | `int \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

Andries, J. P. M. & Vander Heyden, Y. (2011). *Improved variable reduction in partial least squares modelling based on predictive-property-ranked variables and adaptation of partial least squares complexity*. Analytica Chimica Acta 705(1–2), 292–305. https://doi.org/10.1016/j.aca.2011.06.037 — same paper as `wvc_select`; introduces both the top-$k$ ranking and the threshold / factor-of-mean rules used here.

### Mathematical principle

After WVC scores are computed, the implementation uses one cutoff: the larger of `score_threshold` and `threshold_factor` times the mean score. Variables meeting it are retained, with the largest scores added if fewer than `min_selected` survive.

### Appropriate uses

Applying an explicit cutoff to WVC scores for a compact selected set.

### Limits and validation

One cutoff max(score_threshold, threshold_factor*mean_score) is used, with a min_selected fallback; no competing-rule CV selection is performed.

### Implementation

The routine does not compare two thresholding rules by cross-validation. Any predictive validation of the chosen cutoff must be performed by the caller.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_threshold_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L299). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import WVCThreshold
```

Source signature: `WVCThreshold(*, n_components: int = 2, normalize: bool = True, score_threshold: float = 0.0, threshold_factor: float = 1.0, min_selected: int | None = None)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L643)).

**R (source-verified):** [`wvc_threshold_select(X, Y, n_components, normalize = TRUE, threshold = 0.0, threshold_factor = 1.0, min_selected = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`wvc_threshold_select(X, Y, n_components, normalize, threshold, ... threshold_factor, min_selected)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/wvc_threshold_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::oscorespls.fit on standardized X. The squared loading weights are pooled with each component's score energy times its fourth-power Y loading.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::WVC_pls` with explicit threshold — picks features whose weighted-variable scores exceed the median × threshold-factor.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)