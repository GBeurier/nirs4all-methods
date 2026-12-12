# `vip_spa_select` — VIP-seeded SPA

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel 0.10.0 VIP + spa.m (gui_spa))

## Description

VIP_SPA — VIP-mask then SPA greedy

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `vip_threshold` | `float` | `1.0` | current public binding signature |
| `m_min` | `int` | `1` | current public binding signature |
| `m_max` | `int` | `0` | current public binding signature |
| `autoscaling` | `bool` | `False` | current public binding signature |
| `elimination` | `bool` | `True` | current public binding signature |

## Explanations

### Bibliographic source

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

Galvão, R. K. H., Araújo, M. C. U., Fragoso, W. D., Silva, E. C., José, G. E., Soares, S. F. C. & Paiva, H. M. (2008). *A variable elimination method to improve the parsimony of MLR models using the successive projections algorithm*. Chemometrics and Intelligent Laboratory Systems 92(1), 83–91. DOI [10.1016/j.chemolab.2007.12.004](https://doi.org/10.1016/j.chemolab.2007.12.004).

### Mathematical principle

A composition of VIP (Wold et al. 2001) and SPA (Araújo et al. 2001, Galvão et al. 2008). No paper defines a VIP-SPA procedure: auswahl's VIP_SPA carries no reference, and a literature search found none. The VIP scores of the `n_components` centred, unscaled PLS fit of the calibration rows keep the columns with VIP > `vip_threshold`, with a default of 1, the usual VIP cut. If no column passes, the column with the largest VIP is kept alone. The SPA of selection.spa (the authors' spa.m) then runs on those columns with the same calibration/validation rows and options. `m_max` is capped at the SPA limit on the candidates, because the candidate count depends on the data.

### Appropriate uses

Seeding a low-collinearity SPA wavelength sequence from a response-aware VIP ranking.

### Limits and validation

Apply VIP and SPA tuning inside each validation fold. The primary composes R plsVarSel 0.10.0 VIP with the authors' SPA code in GNU Octave 10.3. All 68 current campaign cases pass. auswahl 0.9.0 is a secondary with known divergence: its fixed VIP threshold and PLS CV criterion produce different masks and selected sets although matched scalar VIP scores agree.

Primary: R `plsVarSel::VIP` 0.10.0 (kernel PLS) on the calibration rows, followed by the authors' spa.m (gui_spa.zip, same pins as selection.spa) in GNU Octave on the VIP-selected columns. Secondary, known-divergence and measured only: Python `auswahl::VIP_SPA` 0.9.0. It has no paper citation and the public documentation omits the combined selector. Its fixed threshold of 0.3 and PLS CV scoring produce different selected sets in both fixed-cardinality designs even though the VIP scores agree to 1.78e-15. Exact against the primary on the 68 deterministic lane cases, covering VIP scores and mask, selection, chains, PRESS, phase-2 support, PRESS scree and critical PRESS (atol 1e-12 + rtol 1e-10; docs/parity/selector_published_references.md).

### Implementation

The native implementation is in `cpp/src/core/vip_spa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/vip_spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vip_spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_vip_spa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L559) · [`n4m_feature_selection_vip_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L732). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import VIPSPA
```

Source signature: `VIPSPA(*, n_components: int = 2, vip_threshold: float = 1.0, m_min: int = 1, m_max: int = 0, autoscaling: bool = False, elimination: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L870)).

**R (source-verified):** [`vip_spa_select(X, Y, n_components, vip_threshold = 1.0, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`vip_spa_select(X, Y, n_components, vip_threshold, m_min, m_max, ... autoscaling, elimination)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/vip_spa_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel 0.10.0 VIP + spa.m (gui_spa) (R + GNU Octave, authors-code): R plsVarSel 0.10.0 VIP (pls 2.8-5 kernel PLS) for the VIP mask, then Araújo/Galvão spa.m, projections_qr.m and validation.m from gui_spa.zip (the previous version at https://www.ele.ita.br/~kawakami/spa/, files pinned by SHA-256, not redistributed: no license), GNU Octave 10.3 with statistics 1.7.7. The native and published calls use the same calibration matrix.

- **Secondary** — auswahl 0.9.0 VIP_SPA (Python) · `known-divergence` · measured in the campaign: auswahl VIP_SPA masks the columns whose VIP is not above a hard-coded 0.3 and runs its fixed-length PLS-scored SPA; it cites no paper, and its SPA has no MLR PRESS over the chain length and no elimination.

- **Parity evidence** — VIP mask, selected variables and chains equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_spa_published.py:test_spa_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)