# `paired_bootstrap` — n4m.stats.paired_bootstrap

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.paired_bootstrap` · _Catalog id_: `diagnostics.paired_bootstrap`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`PairedBootstrap(*, metric='mean_score', interval='bca', confidence=0.95, n_resamples=9999, seed=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3078).

```python
from n4m.roles import PairedBootstrap

result = PairedBootstrap().run(scores)
```

scores holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.

**R (source-verified):** [`n4m_paired_bootstrap(metric = "mean_score", interval = "bca", confidence = 0.95, n_resamples = 9999L, seed = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1065).

```r
library(n4m)
spec <- n4m_paired_bootstrap()
result <- n4m_run(spec, scores)
```

scores holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.paired_bootstrap', scores);
```

scores holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.

**JavaScript / WASM (source-verified):** [`PairedBootstrap.run(scores)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3254).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PairedBootstrap().run(scores);
```

Use matrices with rows, cols and a row-major Float64Array named data. scores holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.paired_bootstrap";
let inputs = FitInputs::new(x);
let result = run_procedure(&ctx, id, None, &inputs)?;
let interval = result.double_matrix("interval")?;
```

Represent matrices with n4m::MatrixRef. x holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `metric` | `enum` | `"mean_score"` | Metric of each model. mean_score averages the columns of X, which are then scores and need no y. The others compare the predictions in X with y. accuracy counts equal values. Values are `mean_score`, `rmse`, `mae`, `r2`, `accuracy`. |
| `interval` | `enum` | `"bca"` | Kind of the interval. bca is the default of scipy.stats.bootstrap. Values are `bca`, `percentile`, `basic`. |
| `confidence` | `double` | `0.95` | Confidence level of the interval. Minimum `0.0`. Maximum `1.0`. |
| `n_resamples` | `int` | `9999` | Number of resamples. Minimum `2`. Maximum `10000000`. |
| `seed` | `int` (optional) | `0` | Seed of the draws. The same seed gives the draws of numpy.random.default_rng in scipy.stats.bootstrap. Minimum `0`. |

A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.

## Explanations

### Bibliographic source

Efron, B. (1987). Better Bootstrap Confidence Intervals. Journal of the American Statistical Association 82(397), 171-185. [DOI](https://doi.org/10.1080/01621459.1987.10478410). For groups: Field, C. A. and Welsh, A. H. (2007). Bootstrapping clustered data. Journal of the Royal Statistical Society Series B 69(3), 369-390. [DOI](https://doi.org/10.1111/j.1467-9868.2007.00593.x).

### Mathematical principle

Draw the samples, or complete groups of samples, with replacement and with both models together. Compute the metric of each model on each resample. The interval comes from the distribution of the differences, first model minus second.

### Appropriate uses

Comparison of two models on one test set or on out-of-fold predictions, with repeated scans or samples of one origin kept together.

### Limits and validation

The interval concerns the two fitted models. Small samples can give intervals that are too narrow. In simulations, nominal 95% intervals covered the true difference in 85%, 92% and 95% of runs with 8, 10 and 40 independent samples. Coverage was 82% with five groups and 90–95% with 10–40 groups. Ignoring groups with shared errors reduced coverage to 63–81%. These rates depend on the data.

### Implementation

The defaults and the draws are those of `scipy.stats.bootstrap`, so the same seed gives the same resamples. A resample without a defined $R^2$ is left out and counted.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/paired_bootstrap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/paired_bootstrap_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_paired_bootstrap.py

## Catalog note

Confidence interval of the difference between two models scored on the same samples. X has two columns, one for each model, and y the reference values. The samples of a group are drawn together. The defaults are those of scipy.stats.bootstrap, with the same draws for the same seed.


_See also_: [methods index](index.md).