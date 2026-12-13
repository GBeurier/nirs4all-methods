# `stability_select` — MC-UVE (Monte-Carlo coefficient stability)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 mcuvepls)

## Description

MC-UVE coefficient-stability selection

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `pretreatment` | `str` | `'center'` | current public binding signature |
| `n_runs` | `int` | `1000` | current public binding signature |
| `ratio` | `float` | `0.75` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Cai, W., Li, Y. & Shao, X. (2008). *A variable selection method based on uninformative variable elimination for multivariate calibration of near-infrared spectra*. Chemometrics and Intelligent Laboratory Systems 90(2), 188–194. Verified primary link: [https://doi.org/10.1016/j.chemolab.2007.10.001](https://doi.org/10.1016/j.chemolab.2007.10.001).

### Mathematical principle

Each of `n_runs` Monte Carlo runs draws a random permutation of the m rows and keeps the first floor(m * `ratio`) as a calibration subset. A PLS model with min(m, p, `n_components`) components is fitted on it after centering or autoscaling, and its regression coefficients on the pretreated scale are stored. The reliability index of variable j is the mean of its coefficients divided by their sample standard deviation; the `top_k` variables of largest |reliability index| are selected, and the libPLS ranking by decreasing signed index is returned as `sorted_variables`.

### Appropriate uses

Ranking wavelengths by the stability of their PLS coefficient over Monte Carlo calibration subsets (MC-UVE) and keeping a fixed number of them.

### Limits and validation

The paper eliminates low-stability variables, but no published package implements its cutoff: libPLS returns a ranking only, so the native method keeps a declared `top_k` of the largest |mean/sd| rather than a threshold. One response only. The Monte Carlo subsets are drawn from the training rows, so the selector must be refitted inside each outer validation fold.

### Implementation

`cpp/src/core/stability_selection.cpp` uses the Monte Carlo fit of libPLS 1.95 `mcuvepls`, replayed in GNU Octave. Recorded draws qualify the reliability index, coefficient means and standard deviations, and the signed ranking at atol 1e-12 + rtol 1e-10. Methods applies its own absolute-reliability top-k cutoff. R plsVarSel `mcuve_pls` is a known divergence because it uses artificial noise variables. [Published selector protocol](../parity/selector_published_references.md).

### Sources and provenance

Current implementation: [cpp/src/core/stability_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/stability_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_stability_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L106) · [`n4m_feature_selection_stability_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L755). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import Stability
```

Source signature: `Stability(top_k: int, *, n_components: int = 2, pretreatment: str = 'center', n_runs: int = 1000, ratio: float = 0.75, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L155)).

**R (source-verified):** [`stability_select(X, Y, n_components = 2L, top_k, pretreatment = c("center", "autoscaling"), n_runs = 1000L, ratio = 0.75, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`stability_select(X, Y, n_components, top_k, pretreatment, n_runs, ratio, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/stability_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 mcuvepls (GNU Octave, established-package): libPLS 1.95 mcuvepls in GNU Octave 10.3.0, with recorded randperm draws. Absolute-RI top-k support is defined by the native estimator. Native output compared with the recorded reference draws injected.

- **Secondary** — plsVarSel · stability (R) · `known-divergence` · measured in the campaign: The package cites Centner UVE and appends artificial unit-range noise, then thresholds real reliabilities by noise reliability.

- **Parity evidence** — Signed ranking is exact and numeric fields use atol 1e-12 plus rtol 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_stability_libpls_mcuvepls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)