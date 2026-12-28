# `cars_select` — CARS — Competitive Adaptive Reweighted Sampling

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · _Parity reference_: **published reference, recorded draws** (libPLS 1.95 carspls)

## Description

CARS competitive adaptive reweighted sampling

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_folds` | `int` | `5` | Number of cross-validation folds used inside the selector. Minimum `2`. |
| `pretreatment` | `enum` | `"center"` | Center or autoscale the calibration block. Values are `center`, `autoscaling`. |
| `n_runs` | `int` | `50` | Number of repeated randomized models or searches used to estimate the final ranking. Minimum `2`. |
| `lv_rule` | `enum` | `"one_sd"` | Criterion used to choose the number of latent variables from the cross-validation trace. Values are `one_sd`, `minimum`. |
| `cv_order` | `enum` | `"sorted"` | Ordering of calibration observations before assigning cross-validation segments. Values are `sorted`, `random`, `original`. |
| `seed` | `int` | `0` | Seed that makes random draws reproducible. Minimum `0`. |
| `procedure` | `enum` | `"single_chain"` | Run a single shrinking chain, independent fixed-size chains, or a replicate path with fixed centering. Values are `single_chain`, `independent_fixed_size_chains`, `replicate_path`. |
| `top_k` | `int` | `0` | Target number of wavelengths in the auswahl preset. Zero takes half. Minimum `0`. |
| `n_sample_runs` | `int` | `100` | Maximum weighted elimination steps per auswahl run. Minimum `2`. |
| `n_cars_runs` | `int` | `20` | Number of independent auswahl elimination paths. Minimum `1`. |
| `fit_samples_ratio` | `double` | `0.9` | Fraction of training rows sampled for each single-chain or independent-chain coefficient fit. Minimum `0`. Maximum `1`. |
| `max_iter` | `int` | `100` | Maximum number of outer elimination iterations in carsAlgo. Minimum `1`. |
| `n_monte_carlo` | `int` | `50` | Calibration subsamples per elimination iteration in carsAlgo. Minimum `1`. |
| `n_variables_ratio_start` | `double` | `1.0` | Initial fraction for a geometric schedule. Set the end fraction to request both endpoints. Minimum `0`. Maximum `1`. |
| `n_variables_ratio_end` | `double` | `0.0` | Final fraction retained before adaptive sampling. Zero keeps the published libPLS schedule with unit start. Minimum `0`. Maximum `1`. |
| `preset` | `enum` | `"none"` | auswahl_0_9 uses independent fixed-size chains with autoscaling. carsalgo_0_5 selects the centered replicate path. Values are `none`, `auswahl_0_9`, `carsalgo_0_5`, `carsalgo_0_5_no_plot`. |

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

**Python (source-verified):** [`CARS(*, n_components=2, n_folds=5, pretreatment='center', n_runs=50, lv_rule='one_sd', cv_order='sorted', seed=0, procedure='single_chain', top_k=0, n_sample_runs=100, n_cars_runs=20, fit_samples_ratio=0.9, max_iter=100, n_monte_carlo=50, n_variables_ratio_start=1, n_variables_ratio_end=0, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7901).

```python
from n4m.roles import CARS

model = CARS()
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_cars(n_components = 2L, n_folds = 5L, pretreatment = "center", n_runs = 50L, lv_rule = "one_sd", cv_order = "sorted", seed = 0L, procedure = "single_chain", top_k = 0L, n_sample_runs = 100L, n_cars_runs = 20L, fit_samples_ratio = 0.9, max_iter = 100L, n_monte_carlo = 50L, n_variables_ratio_start = 1.0, n_variables_ratio_end = 0.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1971).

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

**JavaScript / WASM (source-verified):** [`CARS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8592).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS 1.95 carspls (GNU Octave, authors-code): libPLS 1.95 (H. D. Li) carspls, originalVersion 1, GNU Octave 10.3; rand/randn/randperm/randsample recorded. Native output compared with the recorded reference draws injected.

- **Secondary** — carsAlgo 0.5.0 fit.CARSAlgorithm (R) · `equivalent-on-domain` with `preset=carsalgo_0_5`. R 4.3.3 and pls 2.8-5. Finite, single-response designs with successful, full-rank calibration and CV fits and recorded semantic sample results. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 8.88e-16, max rel 6.22e-16, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Secondary** — auswahl 0.9.0 CARS (Python) · `equivalent-on-domain` with `preset=auswahl_0_9`. auswahl 0.9.0 with NumPy 1.26.4 and scikit-learn 1.4.2, fixed PLS parameters and finite single-response designs with numerically resolved comparisons. 4/4 ordered supports exact. Compared numeric fields across all four designs: max abs 3.55e-15, max rel 6.9e-16, within atol 1e-12 + rtol 1e-10. Live comparison in benchmarks/cross_binding/tests/test_selector_package_profiles.py.

- **Parity evidence** — Selected variables equal; every compared trace within absolute tolerance 1e-12 plus relative tolerance 1e-10. `benchmarks/cross_binding/tests/test_qualify_selector_published.py:test_cars_libpls`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)