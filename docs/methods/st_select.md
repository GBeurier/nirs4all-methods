# `st_select` — ST-PLS — Soft-threshold PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (plsVarSel::stpls (validation='CV') PRESS and coefficients)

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

The direct function takes n_components, a shrink grid, n_segments and the seed used to generate CV segments.

### Sources and provenance

Current implementation: [cpp/src/core/st_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/st_selection.cpp).

## Qualification

Primary reference: plsVarSel::stpls (validation='CV') PRESS and coefficients 0.10.0.
Partial output, single response. stpls(y ~ X, ncomp=n_components, shrink, validation='CV', segments=n_segments) with the recorded pls::cvsegments permutation injected through draws: cv_press over the whole (shrink, component) grid, and coefficients and selected_indices (nonzero coefficients) of the stpls fit at the first minimum of that PRESS (component varying fastest). The minimum search is the ST-PLS selection rule applied to the package PRESS.

Orthogonal predictors, one component and shrink=0.
Exact support [0] and coefficients [3, 0].

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_reference_selection_witnesses.py:test_st_select_unshrunk_orthogonal_single_component`


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_st_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L499) · [`n4m_feature_selection_st_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L636). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import ST
```

Source signature: `ST(*, n_components: int = 5, shrink = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_segments: int = 10, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L578)).

**R (source-verified):** [`st_select(X, Y, n_components = 5L, shrink = c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), n_segments = 10L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- st_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`st_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/st_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.st_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — plsVarSel::stpls (validation='CV') PRESS and coefficients (R, established-package): 4 cells on the band 40 x 30 and latent-reflectance 40 x 120 designs, two grids each: maximum absolute 6.22e-15, maximum budget ratio 0.00121. CRAN plsVarSel 0.10.0 on pls 2.8-5, R 4.3.3. benchmarks/cross_binding/tests/test_partial_output_references.py::test_partial_output_reference. Native output compared with the recorded reference draws injected.

- **Parity evidence** — Every element within atol 1e-12 + rtol 1e-10 (maximum 6.2e-15); exact support. `benchmarks/cross_binding/tests/test_partial_output_references.py:test_partial_output_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)