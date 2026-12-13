# `wvc_select` — WVC — Weighted Variable Contribution

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · [Qualification](#qualification)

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

Rank variables using the final component's cumulative WVC2 scores. The native top-k selection can normalize each component's score column by its maximum. No singular-value decomposition or cross-validation occurs in this selector.

### Appropriate uses

Ranking wavelengths by the shipped weighted variable-contribution score across sequential PLS1 components.

### Limits and validation

The implementation uses PLS weights, score energy, and residual energy; it performs no SVD and should not be interpreted as a singular-value criterion.

No published implementation verified. plsVarSel::WVC_pls returns cumulative scores. The former adapter applies its own top-k rule.

### Implementation

The native implementation is in `cpp/src/core/wvc_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).

## Qualification

No published implementation verified. plsVarSel::WVC_pls returns cumulative scores. The former adapter applies its own top-k rule.

One component and two equal-variance orthogonal predictors, with and without normalization.
Closed-form scores from the 3:4 covariance ratio and exact support [1].

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_reference_selection_witnesses.py:test_wvc_top_k_single_component`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L371). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import WVC
```

Source signature: `WVC(top_k: int, *, n_components: int = 2, normalize: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L698)).

**R (source-verified):** [`wvc_select(X, Y, n_components, top_k = 10L, normalize = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`wvc_select(X, Y, n_components, top_k, normalize)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/wvc_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)