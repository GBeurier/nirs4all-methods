# `vip_spa_select` — VIP-seeded SPA

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (auswahl::VIP_SPA)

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
| `procedure` | `enum` | `qr_prefix_mlr` | Choices: qr_prefix_mlr, fixed_length_pls |
| `top_k` | `int` | `0` | Number of features to retain. |
| `cv` | `int` | `5` |  |
| `scale` | `bool` | `True` |  |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 VIP_SPA | `procedure=fixed_length_pls` | `vip_threshold=0.3` |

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

Apply VIP and SPA tuning inside each validation fold. Stock auswahl 0.9.0 VIP_SPA qualifies its own fixed VIP threshold of 0.3 and fixed-length chains scored by PLS cross-validation.

preset=auswahl_0_9 follows auswahl 0.9.0 VIP_SPA. Compute VIP on the full calibration fit, retain only VIP > 0.3, and apply fixed-length auswahl SPA to the surviving raw columns. Re-resolve unspecified cardinality on the screened matrix and require at least one unused screened column. No dedicated paper defines the composition. Set top_k (zero takes half of the survivors), n_components, cv and scale. The VIP threshold and MLR and elimination parameters govern vip_then_authors_spa.

The primary is stock auswahl 0.9.0 VIP_SPA on four single-response designs. The default VIP-then-authors-SPA profile has no verified published implementation.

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

**R (source-verified):** [`vip_spa_select(X, Y, n_components = 2L, vip_threshold = 1.0, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- vip_spa_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`vip_spa_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/vip_spa_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.vip_spa_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — auswahl::VIP_SPA (Python, established-package): Use preset=auswahl_0_9. Stock auswahl 0.9.0 VIP_SPA owns screening and selection. Exact support on four single-response designs. The reported diagnostic mask is derived from the observed VIP scores. The native and published calls use the same calibration matrix.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)