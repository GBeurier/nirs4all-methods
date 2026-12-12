# `wvc_threshold_select` — WVC-threshold selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel 0.10.0 WVC_pls(threshold))

## Description

Thresholded WVC-PLS selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `normalize` | `bool` | `True` | current public binding signature |
| `threshold` | `float` | `0.5` | current public binding signature |

## Explanations

### Bibliographic source

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Thresholded PLS-WVC2 (Lin et al. 2018, Equations 14, 16 and 19), as R plsVarSel `WVC_pls` with a threshold, the implementation used by Mehmood et al. (2020). On autoscaled X, the loading weights of each component whose cumulative WVC is below the threshold are set to zero, and the component is recomputed before deflation. The variables with a nonzero weight are selected. The direct C signature is (X, Y, n_components, normalize, threshold).

### Appropriate uses

Applying an explicit cutoff to WVC scores for a compact selected set.

### Limits and validation

One cutoff max(score_threshold, threshold_factor*mean_score) is used, with a min_selected fallback; no competing-rule CV selection is performed.

The primary is R plsVarSel 0.10.0 `WVC_pls(threshold = ...)` (pls 2.8-5); there is no secondary. All 62 deterministic lane cases match exact supports and traces (atol 1e-12 + rtol 1e-10; maximum absolute 1.87e-14, relative 2.24e-12). The ABI 2.28 symbol refuses. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/wvc_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_threshold_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L386) · [`n4m_feature_selection_wvc_threshold_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L777). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import WVCThreshold
```

Source signature: `WVCThreshold(*, n_components: int = 2, normalize: bool = True, threshold: float = 0.5)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L722)).

**R (source-verified):** [`wvc_threshold_select(X, Y, n_components = 2L, normalize = TRUE, threshold = 0.5)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- wvc_threshold_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`wvc_threshold_select(X, Y, n_components, normalize, threshold)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/wvc_threshold_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel 0.10.0 WVC_pls(threshold) (R, established-package): R plsVarSel 0.10.0 (Liland, Mehmood, Sæbø) on pls 2.8-5, R 4.3.3: WVC_pls with a threshold, applied to the weights before deflation. The native and published calls use the same calibration matrix.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_plsvarsel_published.py:test_plsvarsel_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)