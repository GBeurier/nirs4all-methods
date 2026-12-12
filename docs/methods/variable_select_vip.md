# `variable_select_vip` — VIP (Variable Importance in Projection)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

VIP top-k variable selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `rank_method` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. Verified primary link: [https://doi.org/10.1016/S0169-7439(01)00155-1](https://doi.org/10.1016/S0169-7439(01)00155-1).

### Mathematical principle

Wold VIP weights the squared, normalized NIPALS loading weights by the response energy explained by each component. SIMPLS uses its projection weights orthonormalized in component order for the same calculation.

### Appropriate uses

Ranking wavelengths by their aggregate contribution to response-oriented PLS components.

### Limits and validation

VIP is model-dependent and correlated variables can share or exchange importance; a threshold of one is heuristic.

### Implementation

`n4m_feature_selection_variable_select_rank` with metric=VIP. Reference: R `plsVarSel 0.10.0`.

### Sources and provenance

Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_variable_select_rank`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L81). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.ranking import VariableSelect
```

Source signature: `VariableSelect(top_k: int, *, n_components: int = 2, rank_method: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L93)).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::kernelpls.fit loading weights normalized by component, pooled across response variables using explained response energy.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::VIP` ranking on `pls::plsr(method='kernelpls', scale=FALSE)` — matches the pls4all kernel-PLS path used by `_variable_select_rank_pls4all(rank_method=0)`. The top-k indices are returned (1-based -> 0-based in the loader).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)