# `irf_select` — Interval Random Frog (IRF) selection

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 irf)

## Description

Interval Random Frog

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `10` | Number of latent components extracted (k). |
| `pretreatment` | `enum` | `center` | Choices: center, autoscaling |
| `n_iterations` | `int` | `1000` | Number of selection iterations or Monte-Carlo passes. |
| `window_size` | `int` | `10` | Length of the moving window for recursive / interval-random-frog models. |
| `initial_intervals` | `int` | `20` | Number of seed intervals for the interval-random-frog walk. |
| `seed` | `int` | `0` | Random seed for reproducible sampling/initialization. |
| `procedure` | `enum` | `rmsecv_chain` | Choices: rmsecv_chain, mse_chain |
| `variance_factor` | `double` | `0.3` |  |
| `subset_expansion_factor` | `int` | `3` |  |
| `acceptance_factor` | `double` | `0.1` |  |
| `cv` | `int` | `10` |  |
| `interval_output` | `enum` | `best_prefix_union` | Choices: best_prefix_union, greedy_disjoint |
| `n_intervals_to_select` | `int` | `1` |  |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 IntervalRandomFrog | `procedure=mse_chain`, `interval_output=greedy_disjoint`, `exhausted_windows=first` | `pretreatment=autoscaling`, `cv=5` |
| `auswahl_0_9_center` | Centered PLS, auswahl 0.9.0 IntervalRandomFrog | `procedure=mse_chain`, `interval_output=greedy_disjoint`, `exhausted_windows=first` | `cv=5` |

## Explanations

### Bibliographic source

Yun, Y.-H. et al. (2013). *An efficient method of wavelength interval selection based on random frog for multivariate spectral calibration*. Spectrochimica Acta Part A 111, 31--36. DOI [10.1016/j.saa.2013.03.083](https://doi.org/10.1016/j.saa.2013.03.083). The shipped libPLS-compatible path may differ in details; it is not the random-forest IRF of Basu et al.

### Mathematical principle

IRF partitions the ordered variables into sliding intervals, uses absolute PLS coefficients to score them, and proposes random changes to the active interval subset. Cross-validated RMSE accepts or rejects proposals and selection frequencies summarize the sampled chain.

### Appropriate uses

Searching contiguous wavelength intervals with random-frog proposals and a PLS cross-validation objective.

### Limits and validation

IRF here means Interval Random Frog: it uses no random forest or interaction-aware tree importance, and depends on interval width and chain mixing.

### Implementation

`cpp/src/core/irf_selection.cpp` contains no decision trees or random-forest feature importance. Interval width, proposal count, seed, and chain mixing determine the frequency estimates.

### Sources and provenance

Current implementation: [cpp/src/core/irf_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/irf_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_irf_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L207) · [`n4m_feature_selection_irf_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L550). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import IRF
```

Source signature: `IRF(*, n_components: int = 10, pretreatment: str = 'center', n_iterations: int = 1000, window_size: int = 10, initial_intervals: int = 20, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L845)).

**R (source-verified):** [`irf_select(X, Y, n_components = 10L, pretreatment = "center", n_iterations = 1000L, window_size = 10L, initial_intervals = 20L, seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- irf_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`irf_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/irf_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.irf_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 irf (GNU Octave, authors-code): libPLS 1.95 irf.m (Y.-H. Yun, first author of Yun et al. 2013), GNU Octave 10.3; randperm/randn/rand recorded Stochastic recorded-draw replay; the native fit receives the package RNG records. Native output compared with the recorded reference draws injected.

- **Secondary** — auswahl 0.9.0 IntervalRandomFrog (Python) · `equivalent-on-domain` with `preset=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. Greedy exclusion must leave the requested number of disjoint windows. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 0, max rel 0, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_selector_irf_published.py:test_irf_primary`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)