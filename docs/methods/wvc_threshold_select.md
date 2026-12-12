# `wvc_threshold_select` — WVC-threshold selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

WVC threshold-based selection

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

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Fit ordinary WVC2 on sample-standardized X. Apply one cutoff to the final score vector, using the larger of `score_threshold` and `threshold_factor` times the mean score. Fill any `min_selected` shortfall by rank.

### Appropriate uses

Applying an explicit cutoff to WVC scores for a compact selected set.

### Limits and validation

One cutoff max(score_threshold, threshold_factor*mean_score) is used, with a min_selected fallback; no competing-rule CV selection is performed.

The current primary is R `pls` 2.8-5 (`_WvcScoresPlsReference`, 8/8 archived exact masks). R `plsVarSel::WVC_pls` 0.10.0 with `threshold` returned **PRIMARY FAIL**. It zeros weights and recomputes each component before deflation, changing the second component onward. The historical registry secondary applies a median cutoff to summed component scores. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/wvc_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_threshold_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L320). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import WVCThreshold
```

Source signature: `WVCThreshold(*, n_components: int = 2, normalize: bool = True, score_threshold: float = 0.0, threshold_factor: float = 1.0, min_selected: int | None = None)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L670)).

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