# `wvc_select` — WVC — Weighted Variable Contribution

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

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

Andries, J. P. M. & Vander Heyden, Y. (2011). *Improved variable reduction in partial least squares modelling based on predictive-property-ranked variables and adaptation of partial least squares complexity*. Analytica Chimica Acta 705(1–2), 292–305. Verified primary link: [https://doi.org/10.1016/j.aca.2011.06.037](https://doi.org/10.1016/j.aca.2011.06.037).

### Mathematical principle

The code runs sequential PLS1/NIPALS: for each component it normalizes $w=X^\top y$, forms $t=Xw$, estimates loadings, and accumulates score/residual energy terms. For feature $j$, WVC is $\sqrt{p\sum_a ee_a w_{ja}^2 ss_a / \sum_a ee_a ss_a}$, optionally normalized before returning the `top_k` scores. No singular-value decomposition or cross-validation occurs in this selector.

### Appropriate uses

Ranking wavelengths by the shipped weighted variable-contribution score across sequential PLS1 components.

### Limits and validation

The implementation uses PLS weights, score energy, and residual energy; it performs no SVD and should not be interpreted as a singular-value criterion.

### Implementation

`cpp/src/core/wvc_selection.cpp` implements the PLS1 weight/score/loading loop and its cumulative WVC formula. Treat the ranking as an implementation-specific component contribution; the threshold selector is a separate method with its own cutoff rule.

### Sources and provenance

Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_wvc_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L289). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import WVC
```

Source signature: `WVC(top_k: int, *, n_components: int = 2, normalize: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L619)).

**R (source-verified):** [`wvc_select(X, Y, n_components, top_k = 10L, normalize = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`wvc_select(X, Y, n_components, top_k, normalize)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/wvc_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::oscorespls.fit on standardized X. The squared loading weights are pooled with each component's score energy times its fourth-power Y loading.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::WVC_pls` — weighted-variable-component scoring.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)