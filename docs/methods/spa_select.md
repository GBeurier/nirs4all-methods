# `spa_select` — SPA — Successive Projections Algorithm

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

SPA Successive Projections (§18 Phase 5e)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |

## Explanations

### Bibliographic source

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. Verified primary link: [https://doi.org/10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

### Mathematical principle

SPA is a greedy forward selector that seeks **minimally collinear** features. Starting from the feature with largest coefficient (or user-supplied seed), at each step it adds the feature whose direction is **maximally orthogonal** to all previously-selected features. Formally, at step $m$ it picks $j^{\star} = \arg\max_j \| \mathbf{P}_{S_{m-1}}^{\perp} \mathbf{x}_j \|_2$, where $\mathbf{P}_{S}^{\perp}$ projects onto the orthogonal complement of the span of the already-selected features.

This produces a feature subset that is well-conditioned for downstream regression: the inverse $(\mathbf{X}_S^{\top}\mathbf{X}_S)^{-1}$ has small condition number by construction. SPA is therefore particularly effective when followed by MLR (or PLS with very few components) on the selected subset.

Stops at a user-specified top-$k$. Computational cost: $O(k\, n\, p)$.

### Appropriate uses

Selecting minimally collinear wavelengths for compact spectrometer or interpretable calibration designs.

### Limits and validation

SPA's projection criterion is only indirectly response-aware and the starting variable/target subset size can change the result.

### Implementation

`n4m_feature_selection_spa_select`. Reference: R `plsVarSel`.

### Sources and provenance

Current implementation: [cpp/src/core/spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L115). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import SPA
```

Source signature: `SPA(top_k: int, *, n_components: int = 2)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L109)).

**R (source-verified):** [`spa_select(X, Y, n_components, top_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/selectors.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`spa_select(X, Y, n_components, top_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/spa_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R SIMPLS coefficient magnitudes initialize the search. Independent QR projections on sample-standardized columns select the remaining features.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::spa_pls` — Successive Projections Algorithm.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)