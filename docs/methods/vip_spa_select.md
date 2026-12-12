# `vip_spa_select` — VIP-seeded SPA

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

VIP_SPA — VIP-mask then SPA greedy

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `vip_threshold` | `float` | `0.3` | current public binding signature |
| `seed` | `int` | `7` | registry benchmark cell value |

## Explanations

### Bibliographic source

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

### Mathematical principle

Fit centred, unscaled SIMPLS and retain columns with VIP strictly above `vip_threshold`, falling back to the highest VIP if the mask is empty. Seed the projection chain with the largest VIP, then add the masked raw X column with the greatest residual norm until `top_k` or the eligible count is reached.

### Appropriate uses

Seeding a low-collinearity SPA wavelength sequence from a response-aware VIP ranking.

### Limits and validation

The hybrid is heuristic with no single canonical estimator; VIP and SPA tuning must be repeated within validation folds.

The current primary is R `pls` 2.8-5 (`_VipSpaPlsReference`, 8/8 archived exact masks). Python `auswahl::VIP_SPA` 0.9.0 with scikit-learn 1.4.2 remains a known-divergence secondary. At a cutoff of 0.3 its VIP scores and mask match, but its SPA starts chains at multiple columns and chooses by PLS CV. Support returned **PRIMARY FAIL**. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/vip_spa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/vip_spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vip_spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_vip_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L495). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import VIPSPA
```

Source signature: `VIPSPA(top_k: int, *, n_components: int = 2, vip_threshold: float = 0.3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L817)).

**R (source-verified):** [`vip_spa_select(X, Y, n_components, vip_threshold = 0.3, top_k = 10L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`vip_spa_select(X, Y, n_components, vip_threshold, top_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/vip_spa_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_auswahl`** (python · auswahl) — `auswahl` 0.9.0 · diagnostic comparison — Python `auswahl.VIP_SPA` from LSX-UniWue. Same VIP scoring and 0.3 threshold as pls4all; auswahl enumerates every candidate SPA start and picks the CV-best, pls4all takes argmax-VIP within the mask. Mask metric.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit; Wold VIP on the SIMPLS projection weights orthonormalised in component order (the loading weights W). SPA starts at maximum VIP and chooses the largest raw residual projection norm.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)