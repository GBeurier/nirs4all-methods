# `cars_select` — CARS — Competitive Adaptive Reweighted Sampling

_Group_: **Variable selector** · _Registry tolerance_: `0.0`

## Description

CARS competitive adaptive reweighted sampling

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `n_iterations` | `int` | `50` | current public binding signature |
| `min_features` | `int \| None` | `None` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |
| `seed` | `int` | `0` | current public binding signature |
| `top_k` | `int` | `15` | registry benchmark cell value |

## Explanations

### Bibliographic source

Li, H., Liang, Y., Xu, Q. & Cao, D. (2009). *Key wavelengths screening using competitive adaptive reweighted sampling method for multivariate calibration*. Analytica Chimica Acta 648(1), 77–84. Verified primary link: [https://doi.org/10.1016/j.aca.2009.06.046](https://doi.org/10.1016/j.aca.2009.06.046).

### Mathematical principle

CARS is one of the most widely-used spectroscopic variable selectors. It runs $M$ iterations of: (1) draw a Monte-Carlo subsample, (2) fit PLS, (3) compute coefficient weights $w_j = |b_j| / \sum |b_j|$, (4) keep a shrinking fraction of features ranked by weighted competitive sampling — features compete stochastically with probability proportional to $w_j$.

The retention fraction shrinks **exponentially**: $r_m = \exp(-\mu(m - 1))$ with $\mu$ chosen so that two features survive at the final iteration. The iteration whose surviving subset minimises CV-RMSE is returned.

CARS combines deterministic exponential decay with stochastic competition; the latter prevents premature elimination of correlated features. Practically very robust to noise.

### Appropriate uses

Competitive wavelength reduction through repeated Monte Carlo PLS fits and adaptive elimination.

### Limits and validation

CARS is stochastic and optimizes a validation criterion over many subsets, so nested or external validation is required.

### Implementation

`n4m_feature_selection_cars_select`. Reference: R `enpls 6.1.1` (`enpls.fs(method='mc')` is the closest analogue).

### Sources and provenance

Current implementation: [cpp/src/core/cars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/cars_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_cars_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L124). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import CARS
```

Source signature: `CARS(*, n_components: int = 2, n_iterations: int = 50, min_features: int | None = None, n_folds: int = 3, seed: int = 0)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L197)).

**R (source-verified):** [`cars_select(X, Y, n_components, n_iterations = 50L, min_features = 5L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/selectors.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`cars_select(X, Y, n_components, n_iterations, min_features)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/cars_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.matlab_libpls`** (matlab · libpls) — `libPLS` 1.95 · diagnostic comparison — Octave-bridged libPLS 1.95 `carspls(X, y, A, fold, method, num)`, simplified mode with five folds and MT19937 seed 0. Methods uses different elimination, validation and random draws.

- 📐 **`ref.r_carsalgo`** (R · carsAlgo) — `carsAlgo` 0.5.0 and `pls` 2.8-5 · external comparison — Runs stock CARS with 50 Monte Carlo runs per iteration, the case's fold count and component cap, and its recorded seed. The package uses its own feature budget and coefficient-weighted draws. Set agreement is measured independently for each scenario. [Package reference](https://cran.r-project.org/web/packages/carsAlgo/refman/carsAlgo.html)

- 📐 **`ref.r_enpls`** (R · enpls) — `enpls` 6.1.1 · diagnostic comparison — R `enpls::enpls.fs(method='mc')` ranks ensemble variable importance. It uses a different selection rule from CARS.

- 📐 **`ref.r_pls`** (R · pls) — `pls` 2.8-5 · adapted control — The qualification harness applies the Methods coefficient-pruning and validation rules around `pls::simpls.fit`. This tests the declared policy on matched inputs. The stock `pls` package supplies the fit primitive.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)
