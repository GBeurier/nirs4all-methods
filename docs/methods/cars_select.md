# `cars_select` — CARS — Competitive Adaptive Reweighted Sampling

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 carspls)

## Description

CARS competitive adaptive reweighted sampling

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_folds` | `int` | `5` | current public binding signature |
| `pretreatment` | `str` | `'center'` | current public binding signature |
| `n_runs` | `int` | `50` | current public binding signature |
| `lv_rule` | `str` | `'one_sd'` | current public binding signature |
| `cv_order` | `str` | `'sorted'` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |

## Explanations

### Bibliographic source

Li, H., Liang, Y., Xu, Q. & Cao, D. (2009). *Key wavelengths screening using competitive adaptive reweighted sampling method for multivariate calibration*. Analytica Chimica Acta 648(1), 77–84. Verified primary link: [https://doi.org/10.1016/j.aca.2009.06.046](https://doi.org/10.1016/j.aca.2009.06.046).

### Mathematical principle

With A = min(n, p, `n_components`) and Q = floor(0.9 n), each of the `n_runs` runs draws Q calibration rows (Monte Carlo sampling) and fits PLS on the current variables, after centring or autoscaling (`pretreatment`). The exponentially decreasing function keeps the K = round(p a e^(−k(i+1))) largest absolute regression coefficients, with a = (p/2)^(1/(N−1)) and k = ln(p/2)/(N−1); adaptive reweighted sampling then draws p indices with replacement, weighted by those coefficients, and their distinct values form the next subset. Each run's subset is cross-validated with `n_folds` folds (rows sorted by y, permuted or kept, `cv_order`); its RMSECV is the minimum over components or the one-standard-deviation choice (`lv_rule`). The selection is the subset of the first minimum RMSECV over the runs.

### Appropriate uses

Competitive wavelength reduction by Monte Carlo PLS fits, an exponentially decreasing retained fraction and adaptive reweighted sampling.

### Limits and validation

CARS is stochastic and keeps the subset of least RMSECV among many, so that RMSECV is optimistic; nested or external validation is required.

### Implementation

`cpp/src/core/cars_selection.cpp`, the libPLS 1.95 `carspls` algorithm with `originalVersion = 1`, including the libPLS `plscv` fold layout. Primary reference: libPLS 1.95 `carspls`, run in GNU Octave with the statistics package. Secondary references, all known-divergence: auswahl CARS (different sampling and fold design, not run), R carsAlgo 0.5.0 `fit` (its own feature budget and coefficient-weighted draws) and R enpls 6.1.1 `enpls.fs` (Monte Carlo ensemble importance without the CARS elimination path). The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/cars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/cars_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_cars_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L169) · [`n4m_feature_selection_cars_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L635). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import CARS
```

Source signature: `CARS(*, n_components: int = 2, n_folds: int = 5, pretreatment: str = 'center', n_runs: int = 50, lv_rule: str = 'one_sd', cv_order: str = 'sorted', seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L250)).

**R (source-verified):** [`cars_select(X, Y, n_components = 2L, n_folds = 5L, pretreatment = c("center", "autoscaling"), n_runs = 50L, lv_rule = c("one_sd", "minimum"), cv_order = c("sorted", "random", "original"), seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/selectors.R).

```r
library(n4m)
result <- cars_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`cars_select(X, Y, n_components, n_folds, pretreatment, n_runs, ... lv_rule, cv_order, seed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/cars_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 carspls (GNU Octave, authors-code): libPLS 1.95 (H. D. Li) carspls, originalVersion 1, GNU Octave 10.3; rand/randn/randperm/randsample recorded. Native output compared with the recorded reference draws injected.

- **Secondary** — enpls 6.1.1 enpls.fs (R) · `known-divergence` · not run: enpls.fs ranks variables by Monte Carlo ensemble importance; it has no CARS elimination schedule.

- **Secondary** — carsAlgo 0.5.0 fit (R) · `known-divergence` · not run: carsAlgo uses its own exponential feature budget and coefficient-weighted draws instead of the libPLS EDF schedule and adaptive reweighted sampling.

- **Secondary** — auswahl CARS (version not pinned; not installed) (Python) · `known-divergence` · not run: auswahl CARS uses its own sampling and fold design; it is not run.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_cars_libpls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)