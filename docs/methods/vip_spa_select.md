# `vip_spa_select` — VIP-seeded SPA

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel 0.10.0 VIP + spa.m (gui_spa))

## Description

VIP_SPA — VIP-mask then SPA greedy

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `vip_threshold` | `double` | `1.0` | Minimum VIP score required to enter the SPA candidate pool. |
| `validation_fold` | `int` | `-1` |  |
| `m_min` | `int` | `1` |  |
| `m_max` | `int` | `0` |  |
| `autoscaling` | `bool` | `False` |  |
| `elimination` | `bool` | `True` |  |
| `profile` | `enum` | `vip_then_authors_spa` | Choices: vip_then_authors_spa, auswahl_0_9 |
| `top_k` | `int` | `0` | Number of features to retain. |
| `cv` | `int` | `5` |  |
| `scale` | `bool` | `True` |  |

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

Apply VIP and SPA tuning inside each validation fold. The primary composes R plsVarSel 0.10.0 VIP with the authors' SPA code in GNU Octave 10.3. All 68 primary campaign cases pass. The auswahl 0.9.0 profile uses a fixed VIP threshold of 0.3 followed by fixed-length chains scored by PLS cross-validation.

profile=auswahl_0_9 follows auswahl 0.9.0 VIP_SPA. Compute VIP on the full calibration fit, retain only VIP > 0.3, and apply fixed-length auswahl SPA to the surviving raw columns. Re-resolve unspecified cardinality on the screened matrix and require at least one unused screened column. No dedicated paper defines the composition. Set top_k (zero takes half of the survivors), n_components, cv and scale. The VIP threshold and MLR and elimination parameters govern vip_then_authors_spa.

The primary reference composes R plsVarSel 0.10.0 VIP with the authors’ SPA GUI in GNU Octave. The primary evidence covers 68 calibration cases.

### Implementation

The native implementation is in `cpp/src/core/vip_spa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/vip_spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vip_spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_vip_spa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L571) · [`n4m_feature_selection_vip_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L744). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import VIPSPA
```

Source signature: `VIPSPA(*, n_components: int = 2, vip_threshold: float = 1.0, m_min: int = 1, m_max: int = 0, autoscaling: bool = False, elimination: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L879)).

**R (source-verified):** [`vip_spa_select(X, Y, n_components, vip_threshold = 1.0, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`vip_spa_select(X, Y, n_components, vip_threshold, m_min, m_max, ... autoscaling, elimination)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/vip_spa_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Compatibility profiles** use the generic selector for `selection.vip_spa`. In Python, call `n4m.roles.method_class(method_id)(profile=..., ...).fit(X, y)`. In R, call `n4m_constructor(method_id)(profile=..., ...)` and pass the result to `n4m_estimator_fit`. The stochastic selectors accept `draws` during fit.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel 0.10.0 VIP + spa.m (gui_spa) (R + GNU Octave, composed-primitives): Composition of R plsVarSel 0.10.0 VIP (pls 2.8-5 kernel PLS) and the Araújo/Galvão spa.m pipeline from gui_spa.zip, through GNU Octave 10.3 and statistics 1.7.7. The component papers describe VIP and SPA separately.. The native and published calls use the same calibration matrix.

- **Secondary** — auswahl 0.9.0 VIP_SPA (Python) · `equivalent-on-domain` with `profile=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 7.11e-15, max rel 1.35e-14, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — VIP mask, selected variables and chains equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_spa_published.py:test_spa_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)