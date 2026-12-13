# `scars_select` — SCARS — Stability-CARS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · [Qualification](#qualification)

## Description

SCARS stability + CARS

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_folds` | `int` | `5` | current public binding signature |
| `pretreatment` | `str` | `'center'` | current public binding signature |
| `n_loops` | `int` | `50` | current public binding signature |
| `n_monte_carlo` | `int` | `100` | current public binding signature |
| `sample_ratio` | `float` | `0.7` | current public binding signature |
| `lv_rule` | `str` | `'one_sd'` | current public binding signature |
| `cv_order` | `str` | `'sorted'` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Zheng, K., Li, Q., Wang, J., Geng, J., Cao, P., Sui, T., Wang, X. & Du, Y. (2012). *Stability competitive adaptive reweighted sampling (SCARS) and its applications to multivariate calibration of NIR spectra*. Chemometrics and Intelligent Laboratory Systems 112, 48–54. Verified primary link: [https://doi.org/10.1016/j.chemolab.2012.01.002](https://doi.org/10.1016/j.chemolab.2012.01.002).

### Mathematical principle

Each of the `n_loops` loops (N) fits PLS on `n_monte_carlo` random subsets of floor(n · `sample_ratio`) rows. The stability of variable j is |mean(b_j)| / sd(b_j) over these fits. Enforced selection keeps the K = round(p r_i) most stable variables, with r_i = a e^(−k i) for i = 1..N, a = (p/2)^(1/(N−1)) and k = ln(p/2)/(N−1), so r_1 = 1 and r_N = 2/p. Adaptive reweighted sampling then draws p indices with replacement, weighted by stability, and their distinct values form the loop's subset. Each subset is cross-validated as in CARS (`n_folds`, `cv_order`, `lv_rule`); the selection is the subset of the first minimum RMSECV.

### Appropriate uses

CARS with coefficient stability over Monte Carlo fits, rather than coefficient magnitude, as the competition weight.

### Limits and validation

The paper leaves choices about scheduling and defaults open. The lowest observed RMSECV over the search can be optimistic.

### Implementation

The native kernel uses one draw stream for calibration subsets and adaptive resampling. The source header records the native schedule and defaults.

### Sources and provenance

Current implementation: [cpp/src/core/scars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/scars_selection.cpp).

## Qualification

No published implementation verified for Zheng et al.'s stability-weighted resampling procedure. The libPLS CARS implementations rank by coefficient magnitude.


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_scars_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L226) · [`n4m_feature_selection_scars_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L699). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import SCARS
```

Source signature: `SCARS(*, n_components: int = 2, n_folds: int = 5, pretreatment: str = 'center', n_loops: int = 50, n_monte_carlo: int = 100, sample_ratio: float = 0.7, lv_rule: str = 'one_sd', cv_order: str = 'sorted', seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L312)).

**R (source-verified):** [`scars_select(X, Y, n_components = 2L, n_folds = 5L, pretreatment = c("center", "autoscaling"), n_loops = 50L, n_monte_carlo = 100L, sample_ratio = 0.7, lv_rule = c("one_sd", "minimum"), cv_order = c("sorted", "random", "original"), seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

```r
library(n4m)
result <- scars_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`scars_select(X, Y, n_components, n_folds, pretreatment, n_loops, ... n_monte_carlo, sample_ratio, lv_rule, cv_order, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/scars_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)