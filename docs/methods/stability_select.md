# `stability_select` — MC-UVE (Monte-Carlo coefficient stability)

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

Stability/MCUVE selection (§18 Phase 5c)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `top_k` | `int` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `n_iterations` | `int` | `50` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Cai, W., Li, Y. & Shao, X. (2008). *A variable selection method based on uninformative variable elimination for multivariate calibration of near-infrared spectra*. Chemometrics and Intelligent Laboratory Systems 90(2), 188–194. Verified primary link: [https://doi.org/10.1016/j.chemolab.2007.10.001](https://doi.org/10.1016/j.chemolab.2007.10.001).

### Mathematical principle

For every supplied validation fold, the routine fits the configured model on that fold's training rows and stores its coefficients. For each feature and target it calculates $|\bar b|/s_b$; the feature score is the largest of those ratios across targets, and the `top_k` largest scores are returned. The supplied folds, rather than bootstrap resampling or a frequency threshold, define the repeats.

### Appropriate uses

Ranking a fixed number of wavelengths by coefficient signal-to-fold-variation when a validation plan is already available.

### Limits and validation

This routine returns exactly `top_k` features and supplies no selection frequency or error-control threshold. Correlated wavelengths can exchange signal across folds, inflating coefficient variation and changing the rank; the validation plan must be nested inside model assessment.

### Implementation

`cpp/src/core/stability_selection.cpp` computes sample mean and sample standard deviation of each fitted coefficient over `plan.folds`, takes the maximum target-specific ratio, then stable-sorts it. It is not a bootstrap stability-selection implementation.

### Sources and provenance

Current implementation: [cpp/src/core/stability_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/stability_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_stability_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L94). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import Stability
```

Source signature: `Stability(top_k: int, *, n_components: int = 2, n_iterations: int = 50, seed: int = 0, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L129)).

**R (source-verified):** [`stability_select(X, Y, n_components, top_k = 10L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`stability_select(X, Y, n_components, top_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/stability_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · exact selected-variable set (Jaccard = 1) — R pls::simpls.fit on the shared three contiguous calibration folds. Scores are the maximum over responses of absolute mean divided by sample SD.

- 📐 **`ref.r_plsvarsel`** (R · plsvarsel) — `plsVarSel` 0.10.0 · diagnostic comparison — R `plsVarSel::mcuve_pls` Monte-Carlo UVE. Returns the selected indices (no separate score buffer is exposed by the package; we just use the survivor list).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)