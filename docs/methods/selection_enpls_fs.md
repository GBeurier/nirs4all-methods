# `enpls_fs` — n4m.feature_selection.wrapper.enpls_fs

_Namespace_: **`n4m.feature_selection.wrapper`** · _Fully-qualified_: `n4m.feature_selection.wrapper.enpls_fs` · _Catalog id_: `selection.enpls_fs`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`EnplsFs(*, top_k=None, max_components=0, cv_folds=5, n_runs=500, ratio=0.8, resampling='mc', seed=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L7966).

```python
from n4m.roles import EnplsFs

model = EnplsFs(top_k=4)
model.fit(X_train, y_train)
selected = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_enpls_fs(top_k = NULL, max_components = 0L, cv_folds = 5L, n_runs = 500L, ratio = 0.8, resampling = "mc", seed = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1967).

```r
library(n4m)
spec <- n4m_enpls_fs(top_k = 5)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'selection.enpls_fs');
step.params = struct('top_k', 5);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`EnplsFs.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L8615).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.EnplsFs({ top_k: 4 });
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
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "selection.enpls_fs";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("top_k", 4)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let selected = model.selected_indices()?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `top_k` | `int` (required) | `—` | Number of predictors retained in descending importance, with ties in input order. Minimum `1`. |
| `max_components` | `int` | `0` | Maximum candidate rank. Zero uses the dimension and CV-fold limit. Minimum `0`. |
| `cv_folds` | `int` | `5` | Number of randomly assigned cross-validation folds within each replicate. Minimum `2`. |
| `n_runs` | `int` | `500` | Number of replicate coefficient vectors aggregated into the importance scores. Minimum `2`. |
| `ratio` | `double` | `0.8` | Row fraction for Monte Carlo sampling. The row count rounds to even at exact ties. Minimum `0.0`. Maximum `1.0`. |
| `resampling` | `enum` | `"mc"` | Monte Carlo samples distinct rows. Bootstrap draws the original row count with replacement. Values are `mc`, `boot`. |
| `seed` | `int` | `0` | Seed for native row samples and CV segments. Minimum `0`. |

## Explanations

### Bibliographic source

Cao, D.-S., Liang, Y.-Z., Xu, Q.-S., Yun, Y.-F. & Li, H.-D. (2011). *Toward better QSAR/QSPR modeling: simultaneous outlier detection and variable selection using distribution of model features*. Journal of Computer-Aided Molecular Design 25(1), 67–80. [DOI](https://doi.org/10.1007/s10822-010-9401-1).

Xiao, N., Cao, D.-S., Li, M.-Z. & Xu, Q.-S. (2025). *enpls: Ensemble Partial Least Squares Regression*, 6.1.1. [Package DOI](https://doi.org/10.32614/CRAN.package.enpls).

### Mathematical principle

Fit a sequence of PLS1 models on resampled rows. Autoscale each replicate's predictors with its sample standard deviations. Choose the component count by adjusted CV RMSEP over positive component counts. The adjusted MSEP adds the full-fit training MSE to PRESS/n and subtracts the fold-size-weighted all-row MSE of the fold fits. Score feature j as |mean(b_j)|/sd(b_j), with sample SD over the resampled coefficients. The coefficient matrix is on the replicate-standardized predictor scale.

### Appropriate uses

Rank bands or descriptors by the magnitude and persistence of their PLS coefficients under row resampling. Choose top_k on training data before evaluating a new calibration.

### Limits and validation

One numeric response. Constant columns in a replicate prevent scaling. Correlated bands can exchange importance. The serial enpls 6.1.1 enpls.fs implementation is primary. Bootstrap and Monte Carlo comparisons cover ordered selection, tuned components, coefficients and importance. The package returns scores in input order and ranks them for display.

### Implementation

Python uses `n4m.roles.method_class('selection.enpls_fs')(top_k=...)` and R uses `n4m::n4m_constructor('selection.enpls_fs')(top_k=...)`. Both use the generic selector fit and transform declared in [estimator.h](../abi/estimator_roles.md) (`cpp/include/n4m/estimator.h`). Set max_components=0 for the CV rank limit, cv_folds=5 and n_runs=500 by default. resampling='mc' uses ratio=0.8 by default and rounds ties to even, while resampling='boot' samples n rows with replacement. seed drives the native stream. Optional draws contain all row samples, then all CV permutations, with zero-based positions.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/enpls_selection.cpp

## Catalog note

Estimate feature importance from the distribution of PLS1 coefficients across
resampled calibration sets. Each replicate standardizes X with sample SD,
centers y and chooses the first positive component count minimizing adjusted
CV RMSEP. Importance is abs(mean coefficient) divided by sample SD across
replicates. The selector returns the first top_k features in descending score
order, breaking ties by input index. The primary enpls.fs returns the score
vector and the coefficient matrix. Its print method supplies the score order.
The serial CRAN implementation is the published specification for the
concrete defaults; the Cao et al. paper supplies the population-model basis.


_See also_: [methods index](index.md).