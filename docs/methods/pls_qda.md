# `pls_qda` — PLS-QDA

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference** (rchemo::plsqda)

## Description

Classify spectra when the classes have different covariance structures in PLS score space.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `solver` | `enum` | `"simpls"` | Fit SIMPLS scores or use SVD PLS2 with the rchemo preset. Values are `simpls`, `pls2`. |
| `preset` | `enum` | `"none"` | rchemo uses SVD PLS2 scores before quadratic discriminant analysis. Values are `none`, `rchemo`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `rchemo` | rchemo 0.1-4 plsqda (plskern PLS2) | `solver=pls2` | — |

## Explanations

### Bibliographic source

Pérez-Enciso, M. & Tenenhaus, M. (2003). *Prediction of clinical outcome with microarray data: a partial least squares discriminant analysis (PLS-DA) approach*. Human Genetics 112, 581--592. DOI [10.1007/s00439-003-0921-9](https://doi.org/10.1007/s00439-003-0921-9). Background on PLS-DA.

### Mathematical principle

PLS first supplies a low-dimensional supervised score space. QDA then estimates a separate mean and sample covariance for each class and compares Gaussian discriminant scores including the empirical log class prior.

For score row $t$, class score mean $\mu_c$, prior $\pi_c$ and class covariance $\Sigma_c$, choose the class maximizing

$$
\log\pi_c-\tfrac12\log|\Sigma_c|-\tfrac12(t-\mu_c)^\top\Sigma_c^{-1}(t-\mu_c).
$$

Each class needs enough independent calibration observations to estimate covariance at the chosen score rank.

### Appropriate uses

Classify spectra when the classes have different covariance structures in PLS score space.

Classification on PLS scores when class-specific covariance matrices are supported by enough samples.

Class priors are empirical in the current implementation; class-specific covariance estimates can be singular or unstable for small classes.

### Limits and validation

With `preset="rchemo"`, the six comparisons with R rchemo 0.1-4 use three classes and one to three components. Each class must have enough independent scores to estimate its covariance.

### Implementation

The default fit uses SIMPLS scores. Each class has its own score covariance.

Use `preset="rchemo"` to compare labels with R rchemo 0.1-4 `plsqda`. The preset uses SVD PLS2 scores, empirical priors and unscaled blocks.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [rchemo::plsqda 0.1-4](https://github.com/cran/rchemo/blob/0.1-4/R/plsprobda.R) using `preset="rchemo"`.


### API and bindings

**C ABI:** [`n4m_estimators_pls_qda_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L49). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSQDA(*, n_components=2, solver='simpls', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4111).

```python
from n4m.roles import PLSQDA

import numpy as np

class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.
model = PLSQDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_qda(n_components = 2L, solver = "simpls", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1239).

```r
library(n4m)
spec <- n4m_pls_qda()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.classification.pls_qda');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`PLSQDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4405).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSQDA();
let classes;
try {
  model.fit(X_train, class_ids);
  classes = model.predictLabels(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.classification.pls_qda";
let inputs = FitInputs::new(x).labels(&labels);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predicted_labels = model.predict_labels(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer label per row. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)