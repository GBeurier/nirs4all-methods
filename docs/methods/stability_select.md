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

`cpp/src/core/stability_selection.cpp`, the Monte Carlo loop of libPLS 1.95 `mcuvepls`; `top_k` is required. Primary reference: libPLS 1.95 `mcuvepls`, run in GNU Octave. Secondary references: R plsVarSel `mcuve_pls`, known-divergence (Centner's UVE with artificial noise variables), and the former R pls fold restatement, known-divergence. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the reliability index, coefficient means and standard deviations, the signed ranking and the selected variables agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/stability_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/stability_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_stability_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L106) · [`n4m_feature_selection_stability_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L743). Use the linked public header for the exact signature, configuration, and result handles.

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

- 📐 **Primary** — libPLS 1.95 mcuvepls (GNU Octave, established-package): libPLS 1.95 mcuvepls.m (H. D. Li, Y. Z. Liang group; no code by Cai et al. found), GNU Octave 10.3; randperm recorded; top_k of |mean/sd| is the declared selection rule. Native output compared with the recorded reference draws injected.

- **Secondary** — plsVarSel · stability (R) · `known-divergence` · measured in the campaign: plsVarSel::mcuve_pls is Centner's UVE: it appends artificial noise variables and thresholds by their reliability, with iterative elimination; Cai et al.'s MC-UVE ranks the real variables only.

- **Secondary** — pls::simpls.fit (_StabilityPlsReference) (R) · `known-divergence` · measured in the campaign: Former primary, composed from pls::simpls.fit: it restated the pre-2.29 native (mean/sd of coefficients over three contiguous calibration folds, several responses), not Monte Carlo sampling of calibration rows.

- **Parity evidence** — Selected variables and sorted variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_stability_libpls_mcuvepls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)