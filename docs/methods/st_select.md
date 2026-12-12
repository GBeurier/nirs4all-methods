# `st_select` — ST-PLS — Soft-threshold PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::stpls)

## Description

ST-PLS soft-thresholded sparse PLS

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `5` | current public binding signature |
| `shrink` | `—` | `(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)` | current public binding signature |
| `n_segments` | `int` | `10` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Sæbø, S., Almøy, T., Aarøe, J. & Aastveit, A. H. (2008). *ST-PLS: a multi-directional nearest shrunken centroid type classifier via PLS*. Journal of Chemometrics 22(1), 54–62. Verified primary link: [https://doi.org/10.1002/cem.1101](https://doi.org/10.1002/cem.1101).

### Mathematical principle

For each shrinkage s of the `shrink` grid and each component, the loading weight w = X'u / max |X'u| of the centred, deflated X is soft-thresholded (|w_j| < s gives 0, otherwise sign(w_j)(|w_j| − s)) and normalised; t = X w and the deflation follow PLS. Several responses iterate u from the response of largest sum of squares until the scores converge. `n_segments` random CV segments give the PRESS of every (components, shrinkage) pair; the pair of least PRESS summed over responses is refitted on all rows, and the variables with a nonzero coefficient for some response are selected.

### Appropriate uses

Sparse PLS by soft-thresholding the loading weights, with the (components, shrinkage) pair chosen by cross-validated PRESS.

### Limits and validation

The variables kept depend on the shrinkage grid and the random CV segments; the CV minimum over the grid is optimistic.

### Implementation

`cpp/src/core/st_selection.cpp`. Primary reference: R plsVarSel 0.10 `stpls` (`stpls.fit` with CV PRESS; pls 2.8-5); no secondary reference. The direct C function takes `n_components`, the `shrink` array, `n_segments` and the `seed` of the CV segments. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/st_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/st_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_st_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L487) · [`n4m_feature_selection_st_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L624). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import ST
```

Source signature: `ST(*, n_components: int = 5, shrink = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_segments: int = 10, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L578)).

**R (source-verified):** [`st_select(X, Y, n_components = 5L, shrink = c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_segments = 10L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- st_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`st_select(X, Y, n_components, shrink, n_segments, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/st_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::stpls (R, authors-code): R plsVarSel 0.10.0 (Liland, Mehmood, Saebo) on pls 2.8-5: stpls (Saebo et al. 2008), CV segment draws recorded. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_st_plsvarsel`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)