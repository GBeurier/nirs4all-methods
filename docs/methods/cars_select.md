# `cars_select` — CARS — Competitive Adaptive Reweighted Sampling

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 carspls)

## Description

CARS competitive adaptive reweighted sampling

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `n_folds` | `int` | `5` | Number of cross-validation folds used inside the selector. |
| `pretreatment` | `enum` | `center` | Choices: center, autoscaling |
| `n_runs` | `int` | `50` |  |
| `lv_rule` | `enum` | `one_sd` | Choices: one_sd, minimum |
| `cv_order` | `enum` | `sorted` | Choices: sorted, random, original |
| `seed` | `int` | `0` | Random seed for reproducible sampling/initialization. |
| `procedure` | `enum` | `single_chain` | Choices: single_chain, independent_fixed_size_chains, replicate_path |
| `top_k` | `int` | `0` | Number of features to retain. |
| `n_sample_runs` | `int` | `100` |  |
| `n_cars_runs` | `int` | `20` |  |
| `fit_samples_ratio` | `double` | `0.9` |  |
| `max_iter` | `int` | `100` | Maximum iterations for iterative solvers. |
| `n_monte_carlo` | `int` | `50` |  |
| `n_variables_ratio_start` | `double` | `1.0` |  |
| `n_variables_ratio_end` | `double` | `0.0` |  |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 CARS | `procedure=independent_fixed_size_chains` | `pretreatment=autoscaling` |
| `carsalgo_0_5` | carsAlgo 0.5.0 fit.CARSAlgorithm | `procedure=replicate_path` | — |
| `carsalgo_0_5_no_plot` | carsAlgo 0.5.0 fit with plot=FALSE in a clean R session | `procedure=replicate_path`, `plot_result=unassigned` | — |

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

`cpp/src/core/cars_selection.cpp`, the libPLS 1.95 `carspls` algorithm with `originalVersion = 1`, including the libPLS `plscv` fold layout. Primary reference: libPLS 1.95 `carspls`, run in GNU Octave with the statistics package. The explicit auswahl and carsAlgo profiles fit their own sampling and CV paths. R enpls 6.1.1 enpls.fs is an ensemble-importance selector. The native result is proven against the primary reference with its recorded random draws injected through the `draws` fit input: the selected variables and the exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector published references](../parity/selector_published_references.md)).

### Sources and provenance

Current implementation: [cpp/src/core/cars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/cars_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_cars_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L169) · [`n4m_feature_selection_cars_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L648). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import CARS
```

Source signature: `CARS(*, n_components: int = 2, n_folds: int = 5, pretreatment: str = 'center', n_runs: int = 50, lv_rule: str = 'one_sd', cv_order: str = 'sorted', seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L250)).

**R (source-verified):** [`cars_select(X, Y, n_components = 2L, n_folds = 5L, pretreatment = "center", n_runs = 50L, lv_rule = "one_sd", cv_order = "sorted", seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/legacy_selectors_generated.R).

```r
library(n4m)
result <- cars_select(X, Y)
```

**MATLAB / Octave (source-verified):** [`cars_select(X, Y, varargin)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/cars_select.m).

```matlab
addpath('bindings/matlab')
result = n4m.cars_select(X, Y);
```

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 carspls (GNU Octave, authors-code): libPLS 1.95 (H. D. Li) carspls, originalVersion 1, GNU Octave 10.3; rand/randn/randperm/randsample recorded. Native output compared with the recorded reference draws injected.

- **Secondary** — enpls 6.1.1 enpls.fs (R) · `known-divergence` · not run: enpls.fs ranks variables from Monte Carlo ensemble importance and has no CARS removal path.

- **Secondary** — carsAlgo 0.5.0 fit.CARSAlgorithm (R) · `equivalent-on-domain` with `preset=carsalgo_0_5`. R 4.3.3 and pls 2.8-5. Finite, single-response designs with successful, full-rank calibration and CV fits and recorded semantic sample results. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 8.88e-16, max rel 6.22e-16, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Secondary** — auswahl 0.9.0 CARS (Python) · `equivalent-on-domain` with `preset=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 3.55e-15, max rel 6.9e-16, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_cars_libpls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)