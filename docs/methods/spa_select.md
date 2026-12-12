# `spa_select` — SPA — Successive Projections Algorithm

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (spa.m (gui_spa))

## Description

SPA Successive Projections

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `m_min` | `int` | `1` | current public binding signature |
| `m_max` | `int` | `0` | current public binding signature |
| `autoscaling` | `bool` | `False` | current public binding signature |
| `elimination` | `bool` | `True` | current public binding signature |
| `n_components` | `int` | `4` | registry benchmark cell value |

## Explanations

### Bibliographic source

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

Galvão, R. K. H., Araújo, M. C. U., Fragoso, W. D., Silva, E. C., José, G. E., Soares, S. F. C. & Paiva, H. M. (2008). *A variable elimination method to improve the parsimony of MLR models using the successive projections algorithm*. Chemometrics and Intelligent Laboratory Systems 92(1), 83–91. DOI [10.1016/j.chemolab.2007.12.004](https://doi.org/10.1016/j.chemolab.2007.12.004).

Paiva, H. M., Soares, S. F. C., Galvão, R. K. H. & Araújo, M. C. U. (2012). *A graphical user interface for variable selection employing the Successive Projections Algorithm*. Chemometrics and Intelligent Laboratory Systems 118, 260–266. DOI [10.1016/j.chemolab.2012.05.014](https://doi.org/10.1016/j.chemolab.2012.05.014).

### Mathematical principle

The authors' spa.m (Araújo et al. 2001, with the variable elimination of Galvão et al. 2008). X is mean-centred, and divided by its sample standard deviation with `autoscaling`. From every start column k, which is first rescaled to twice the largest column norm, the projection chain is the column-pivot order of a QR factorisation (LAPACK dgeqp3/dlaqp2 order, first m_max pivots). Each chain prefix of m_min..m_max columns is scored by the PRESS of an MLR with intercept on raw X: on the validation rows, or by leave-one-out cross-validation without them. The first minimum over the prefix length, then over the start, gives the phase-2 subset. The elimination ranks its columns by |b_j·s_j| of the calibration MLR and keeps the smallest number of most relevant columns, at least m_min, whose PRESS falls below PRESS_min·F_0.75(e, e), with e the number of prediction errors. `m_max = 0` selects min(N − 2, K) with leave-one-out and min(N − 1, K) with a validation set. The authors also allow N − 1 under leave-one-out, which gives underdetermined fits; the native method refuses it. The estimator role takes the validation rows from `fold_ids == validation_fold`, or uses leave-one-out when `validation_fold` is −1.

### Appropriate uses

Selecting minimally collinear wavelengths for compact spectrometer or interpretable calibration designs.

### Limits and validation

SPA's projection criterion is only indirectly response-aware and the starting variable/target subset size can change the result.

Primary: the authors' spa.m with projections_qr.m and validation.m from gui_spa.zip ("previous version" at https://www.ele.ita.br/~kawakami/spa/, zip SHA-256 23d40b7936022824dbdbe40ff07375d263fce3a3334049196a84d5092d16a6e8, spa.m SHA-256 fd33d143035dad5f0a93334b79ea18501321617ee5600fa230f1d0b7e1bdb173), run unchanged in GNU Octave with statistics 1.7.7 (finv). The current GUI ships as p-code and is not runnable. The sources carry no redistribution licence: they are pinned by hash and fetched at run time, never committed. Secondaries, both known-divergence and measured only: R `plsVarSel::spa_pls` 0.10.0, which is sub-window permutation analysis (SwPA-PLS), a different method under the same acronym; Python `auswahl::SPA` 0.9.0, which keeps fixed-length chains on raw X and scores them by PLS cross-validation, without the MLR PRESS over chain length or the elimination. Exact against the primary on the 62 deterministic lane cases, covering the selection, chains, PRESS, phase-2 support, PRESS scree and critical PRESS (atol 1e-12 + rtol 1e-10; docs/parity/selector_published_references.md).

### Implementation

The native implementation is in `cpp/src/core/spa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_spa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L151) · [`n4m_feature_selection_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L724). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import SPA
```

Source signature: `SPA(*, m_min: int = 1, m_max: int = 0, autoscaling: bool = False, elimination: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L124)).

**R (source-verified):** [`spa_select(X, Y, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/selectors.R).

```r
library(n4m)
result <- spa_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`spa_select(X, Y, m_min, m_max, autoscaling, elimination)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/spa_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — spa.m (gui_spa) (GNU Octave, authors-code): Araújo/Galvão spa.m, projections_qr.m and validation.m from gui_spa.zip (the previous version at https://www.ele.ita.br/~kawakami/spa/, files pinned by SHA-256, not redistributed: no license), GNU Octave 10.3 with statistics 1.7.7. The native and published calls use the same calibration matrix.

- **Secondary** — plsVarSel 0.10.0 spa_pls (R) · `known-divergence` · measured in the campaign: plsVarSel spa_pls is sub-window permutation analysis, a different method sharing the acronym, not the successive projections algorithm of Araújo et al. (2001).

- **Secondary** — auswahl 0.9.0 SPA (Python) · `known-divergence` · measured in the campaign: auswahl SPA scores fixed-length projection chains on raw X by PLS cross-validation; it has no MLR PRESS over the chain length and no elimination phase (Galvão et al. 2008).

- **Parity evidence** — Selected variables and chains equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_spa_published.py:test_spa_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::spa_pls` — sub-window permutation analysis, a different method under the SPA acronym (known divergence).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)