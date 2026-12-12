# `wvc_select` — WVC — Weighted Variable Contribution

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference** (plsVarSel 0.10.0 WVC_pls)

## Description

WVC weighted-variable-component top-k

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `normalize` | `bool` | `True` | current public binding signature |

## Explanations

### Bibliographic source

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

### Mathematical principle

Centre and sample-standardize X. For the single response, normalize each residual cross-covariance vector into the next PLS weight and deflate X and y. Pool squared weights with the WVC2 component energy factors and optionally divide each component's score column by its maximum. Rank variables using the final component's cumulative WVC2 scores. No singular-value decomposition or cross-validation occurs in this selector.

### Appropriate uses

Ranking wavelengths by the shipped weighted variable-contribution score across sequential PLS1 components.

### Limits and validation

The implementation uses PLS weights, score energy, and residual energy; it performs no SVD and should not be interpreted as a singular-value criterion.

The primary is R `plsVarSel::WVC_pls` 0.10.0 with threshold unset. All 62 cases matched exact support, the final scores, the exposed cumulative score entries, and sign-aligned W, P and Q at atol 1e-12 + rtol 1e-10 (maximum absolute 6.67e-15, relative 7.25e-12). The current ABI exposes the first p entries of the row-major p-by-A cumulative score buffer. The former `pls` 2.8-5 `_WvcScoresPlsReference` remains an equivalent-on-domain secondary for the selected mask. The older plsVarSel-based registry comparison that sums the score columns has known divergence. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/wvc_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L342). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import WVC
```

Source signature: `WVC(top_k: int, *, n_components: int = 2, normalize: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L693)).

**R (source-verified):** [`wvc_select(X, Y, n_components, top_k = 10L, normalize = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`wvc_select(X, Y, n_components, top_k, normalize)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/wvc_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel 0.10.0 WVC_pls (R, established-package): R 4.3.3, pls 2.8-5. Threshold unset. Rank the final cumulative WVC2 score on sample-standardized X. The 62 single-response band fits cover one and two components with exact support and numeric parity after latent-sign alignment.. The native and published calls use the same calibration matrix.

- **Secondary** — pls 2.8-5 oscorespls.fit (_WvcScoresPlsReference) (R) · `equivalent-on-domain` · measured in the campaign: Exact selected mask in 62 single-response band cases with one and two components. This adapter emits only the mask.

- **Secondary** — plsVarSel 0.10.0 WVC_pls with summed score columns (R) · `known-divergence` · measured in the campaign: The historical secondary adapter sums cumulative score columns before ranking. Native ranks only the final cumulative score column.

- **Parity evidence** — Exact selected indices and elementwise atol=1e-12 + rtol=1e-10 on numeric fields. `benchmarks/cross_binding/tests/test_selector_deterministic_published.py:test_deterministic_published_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)