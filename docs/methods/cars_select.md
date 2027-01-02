# `cars_select` — CARS — Competitive Adaptive Reweighted Sampling

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · Package comparison with `preset="libpls_1_95"`.

## Description

Identify wavelengths with strong PLS coefficients through repeated competitive sampling.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_folds` | `int` | `5` | Number of cross-validation folds used inside the selector. Minimum `2`. |
| `pretreatment` | `enum` | `"center"` | Center or autoscale the calibration block. Values are `center`, `autoscaling`. |
| `n_runs` | `int` | `50` | Number of repeated randomized models or searches used to estimate the final ranking. Minimum `2`. |
| `lv_rule` | `enum` | `"one_sd"` | With `one_sd`, choose the smallest component count whose mean squared CV error is at most the minimum plus the sample standard deviation of the individual squared errors at that minimum (divisor n − 1). With `minimum`, take the first minimum. Values are `one_sd`, `minimum`. |
| `cv_order` | `enum` | `"sorted"` | Ordering of calibration observations before assigning cross-validation segments. Values are `sorted`, `random`, `original`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `procedure` | `enum` | `"single_chain"` | Run a single shrinking chain, independent fixed-size chains, or a replicate path with fixed centering. Values are `single_chain`, `independent_fixed_size_chains`, `replicate_path`. |
| `top_k` | `int` | `0` | Target number of wavelengths in the auswahl preset. Zero takes half. Minimum `0`. |
| `n_sample_runs` | `int` | `100` | Maximum weighted elimination steps per auswahl run. Minimum `2`. |
| `n_cars_runs` | `int` | `20` | Number of independent auswahl elimination paths. Minimum `1`. |
| `fit_samples_ratio` | `double` | `0.9` | Fraction in (0, 1] used for each coefficient fit. The single chain draws floor(n × fit_samples_ratio) rows, at least three. |
| `max_iter` | `int` | `100` | Maximum number of outer elimination iterations in carsAlgo. Minimum `1`. |
| `n_monte_carlo` | `int` | `50` | Calibration subsamples per elimination iteration in carsAlgo. Minimum `1`. |
| `n_variables_ratio_start` | `double` | `1.0` | Initial fraction for a geometric schedule. Set the end fraction to request both endpoints. Minimum `0`. Maximum `1`. |
| `n_variables_ratio_end` | `double` | `0.0` | Final fraction retained before adaptive sampling. Zero uses the paper endpoints 1 and 2/p in the default chain. Minimum `0`. Maximum `1`. |
| `preset` | `enum` | `"none"` | The libpls_1_95 preset ranks coefficients in the original units of X even after autoscaling. The auswahl_0_9 preset uses independent chains and carsalgo_0_5 uses centred replicates. Values are `none`, `auswahl_0_9`, `carsalgo_0_5`, `carsalgo_0_5_no_plot`, `libpls_1_95`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `auswahl_0_9` | auswahl 0.9.0 CARS | `procedure=independent_fixed_size_chains` | `pretreatment=autoscaling` |
| `carsalgo_0_5` | carsAlgo 0.5.0 fit.CARSAlgorithm | `procedure=replicate_path` | — |
| `carsalgo_0_5_no_plot` | carsAlgo 0.5.0 fit with plot=FALSE in a clean R session | `procedure=replicate_path` | — |
| `libpls_1_95` | libPLS 1.95 carspls, coefficients ranked in the units of X | — | — |

## Explanations

### Bibliographic source

Li, H., Liang, Y., Xu, Q. & Cao, D. (2009). *Key wavelengths screening using competitive adaptive reweighted sampling method for multivariate calibration*. Analytica Chimica Acta 648(1), 77–84. DOI [https://doi.org/10.1016/j.aca.2009.06.046](https://doi.org/10.1016/j.aca.2009.06.046).

### Mathematical principle

Each single-chain round fits PLS on a random sample of rows. Rank wavelengths by absolute coefficients after the chosen pretreatment. With autoscaling these are coefficients in standard deviation units. Apply an exponentially decreasing cutoff, then draw p indices with replacement in proportion to the surviving magnitudes. Their distinct values form the next subset. Return the first subset with minimum RMSECV over the rounds. Following [Li et al. (2009), Fig. 3](https://pubmed.ncbi.nlm.nih.gov/19616692/), score the newly drawn set each time, including the final draw. In contrast, `libpls_1_95` scores each incoming set, starts its decay one step ahead and omits the last draw from scoring.

For $N$ Monte Carlo rounds and $p$ initial wavelengths, index rounds $i=0,\ldots,N-1$. The exponential schedule targets $p(2/p)^{i/(N-1)}$ wavelengths before integer rounding. In each round, fit up to $A$ PLS components to the calibration subsample and rank the wavelengths still under consideration by absolute coefficients. The auswahl 0.9.0 adaptation runs independent paths to a target size. Each step retains a weighted base sample of size $k$ without replacement and adds weighted draws with replacement. Lowest mean fold MSE selects among final supports. The carsAlgo 0.5.0 path instead schedules $\lceil(p/4)\exp(-t/2)\rceil$ variables at iteration $t$ and advances with the best of several Monte Carlo subsets scored by pooled RMSECV.

### Appropriate uses

Identify wavelengths with strong PLS coefficients through repeated competitive sampling.

### Limits and validation

Competitive wavelength reduction by Monte Carlo PLS fits, an exponentially decreasing retained fraction and adaptive reweighted sampling.

CARS is stochastic and keeps the subset of least RMSECV among many, so that RMSECV is optimistic; nested or external validation is required.

### Implementation

The calculation is implemented in `cpp/src/core/cars_selection.cpp`.

### Sources and provenance

Current implementation: [cpp/src/core/cars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/cars_selection.cpp).

## Qualification

Comparison with [libPLS 1.95 carspls](https://doi.org/10.1016/j.chemolab.2018.03.003) using `preset="libpls_1_95"`.

**Compared outputs**  
Selected variables, coefficients, RMSECV and retained ratio per run.

`benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_cars_libpls`


### API and bindings

**C ABI:** [`n4m_feature_selection_cars_select_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L169) · [`n4m_feature_selection_cars_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L648). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`CARS(*, n_components=2, n_folds=5, pretreatment='center', n_runs=50, lv_rule='one_sd', cv_order='sorted', seed=0, procedure='single_chain', top_k=0, n_sample_runs=100, n_cars_runs=20, fit_samples_ratio=0.9, max_iter=100, n_monte_carlo=50, n_variables_ratio_start=1, n_variables_ratio_end=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L8771).

```python
from n4m.roles import CARS

model = CARS()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_cars(n_components = 2L, n_folds = 5L, pretreatment = "center", n_runs = 50L, lv_rule = "one_sd", cv_order = "sorted", seed = 0L, procedure = "single_chain", top_k = 0L, n_sample_runs = 100L, n_cars_runs = 20L, fit_samples_ratio = 0.9, max_iter = 100L, n_monte_carlo = 50L, n_variables_ratio_start = 1.0, n_variables_ratio_end = 0.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2031).

```r
library(n4m)
spec <- n4m_cars()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.cars');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`CARS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8889).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.CARS();
let selected;
try {
  model.fit(X_train, y_train);
  selected = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "selection.cars";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)