# `spa_select` — SPA — Successive Projections Algorithm

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (octave::spa.m (stock))

## Description

SPA Successive Projections

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `validation_fold` | `int` | `-1` |  |
| `m_min` | `int` | `1` |  |
| `m_max` | `int` | `0` |  |
| `autoscaling` | `bool` | `False` |  |
| `elimination` | `bool` | `True` |  |
| `procedure` | `enum` | `qr_prefix_mlr` | Choices: qr_prefix_mlr, fixed_length_pls |
| `top_k` | `int` | `0` | Number of features to retain. |
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `cv` | `int` | `5` |  |
| `scale` | `bool` | `True` |  |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 SPA | `procedure=fixed_length_pls`, `null_projection=first_remaining` | — |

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

preset=auswahl_0_9 follows auswahl 0.9.0 SPA. Start a fixed-length chain at each raw column. For a normalized residual direction u, subtract u times its dot product with each remaining column; the first largest residual norm determines the next wavelength. Rank complete chains by mean fold MSE from contiguous K-fold PLS. Keep the first minimum-scoring chain and return the support in input order. Choose top_k (zero takes half), n_components, cv and scale. Scaling acts on PLS calibration only; m_min, m_max, autoscaling and elimination govern the authors’ profile.

Primary reference is the authors’ SPA GUI in GNU Octave. R plsVarSel 0.10.0 spa_pls is sub-window permutation analysis, a different method.

### Implementation

The native implementation is in `cpp/src/core/spa_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spa_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_spa_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L151) · [`n4m_feature_selection_spa_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L737). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import SPA
```

Source signature: `SPA(*, m_min: int = 1, m_max: int = 0, autoscaling: bool = False, elimination: bool = True)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L124)).

**R (source-verified):** [`spa_select(X, Y, m_min = 1L, m_max = 0L, autoscaling = FALSE, elimination = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- spa_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`spa_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/spa_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.spa_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — octave::spa.m (stock) (GNU Octave, authors-code): Original gui_spa.zip SHA-256-pinned spa.m, projections_qr.m and validation.m in GNU Octave 10.3.0 with statistics 1.7.7. Plotting and progress shims only. Both returned support sets are measured. The 56 archived holdout and leave-one-out cases compare both supports exactly. The native and published calls use the same calibration matrix.

- **Secondary** — plsVarSel 0.10.0 spa_pls (R) · `known-divergence` · measured in the campaign: The package correctly cites Li et al. 2010 and describes sub-window permutation analysis. Its spa_pls identifier shares the acronym used for successive projections but uses Monte Carlo sub-sampling and paired Wilcoxon tests.

- **Secondary** — auswahl 0.9.0 SPA (Python) · `equivalent-on-domain` with `preset=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 7.11e-15, max rel 3.51e-16, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — Both support sets match exactly in all 56 cells. Projection and PRESS traces remain native diagnostics. `benchmarks/cross_binding/tests/test_selector_spa_published.py:test_spa_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::spa_pls` — sub-window permutation analysis, a different method under the SPA acronym (known divergence).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)