# `sipls_select` — siPLS — Synergy Interval PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (iToolbox sipls.m)

## Description

siPLS synergistic interval selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `interval_width` | `int` | `10` | current public binding signature |
| `combination_size` | `int` | `2` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Munck, L., Pram Nielsen, J., Møller, B., Jacobsen, S., Søndergaard, I., Engelsen, S. B., Nørgaard, L. & Bro, R. (2001). *Exploring the phenotypic expression of a regulatory proteome-altering gene by spectroscopy and chemometrics*. Analytica Chimica Acta 446(1-2), 169–184. DOI [10.1016/S0003-2670(01)01056-X](https://doi.org/10.1016/S0003-2670(01)01056-X).

Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & Engelsen, S. B. (2000). *Interval Partial Least-Squares Regression (iPLS): A Comparative Chemometric Study with an Example from Near-Infrared Spectroscopy*. Applied Spectroscopy 54(3), 413–419. DOI [10.1366/0003702001949500](https://doi.org/10.1366/0003702001949500).

### Mathematical principle

Implements Nørgaard's iToolbox `sipls.m`. Partition the columns into disjoint intervals of `interval_width`, with a shorter tail when needed. Enumerate every combination of `combination_size` intervals in lexicographic order. Each model mean-centres X and autoscales Y within each calibration segment, fits NIPALS PLS with 1 to `n_components` components and is scored at the first local minimum of its pooled RMSECV. The combination with the lowest score wins, the first one on ties. `rmse_by_combination` and `components_by_combination` give the score and component count of every combination.

### Appropriate uses

Evaluating combinations of a small number of spectral intervals for interpretable regional models.

### Limits and validation

Combination count grows rapidly and results depend on the initial interval grid and validation split.

The primary is the authors' iToolbox `sipls.m` in GNU Octave 10.3, files pinned by SHA-256 and never redistributed: all 62 lane cases match exact supports and every trace within atol 1e-12 + rtol 1e-10. `sipls.m` lists its ten best models, so the comparison uses designs with at least ten combinations. R `mdatools` 0.15.0 has no siPLS. See the [published selector protocol](../parity/selector_published_references.md#deterministic-selectors).

### Implementation

The native implementation is in `cpp/src/core/sipls_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/sipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/sipls_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_sipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L418). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import SiPLS
```

Source signature: `SiPLS(*, n_components: int = 2, interval_width: int = 10, combination_size: int = 2, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L633)).

**R (source-verified):** [`sipls_select(X, Y, n_components, interval_width = 10L, combination_size = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`sipls_select(X, Y, n_components, interval_width, combination_size)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/sipls_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — iToolbox sipls.m (GNU Octave, authors-code): Nørgaard's iToolbox sipls.m (github.com/ucph-chemometrics/iToolbox at 6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba, files pinned by SHA-256, not redistributed: no license), GNU Octave 10.3. The native and published calls use the same calibration matrix.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_itoolbox_published.py:test_itoolbox_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)