# `pls_lda` — PLS-LDA

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference** (rchemo::plslda)

## Description

Classify spectra by applying a pooled-covariance discriminant rule after supervised PLS compression.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `solver` | `enum` | `"simpls"` | Fit SIMPLS scores or use SVD PLS2 with the rchemo preset. Values are `simpls`, `pls2`. |
| `preset` | `enum` | `"none"` | rchemo uses SVD PLS2 scores before linear discriminant analysis. Values are `none`, `rchemo`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `rchemo` | rchemo 0.1-4 plslda (plskern PLS2) | `solver=pls2` | — |

## Explanations

### Bibliographic source

Barker, M. & Rayens, W. (2003). *Partial least squares for discrimination*. Journal of Chemometrics 17(3), 166--173. DOI [10.1002/cem.785](https://doi.org/10.1002/cem.785).

### Mathematical principle

Fit PLS to indicator-coded class labels, then estimate class score means and one pooled within-class covariance for linear discriminant classification.

For score vector $t$, class mean $\mu_c$, prior $\pi_c$ and common covariance $\Sigma$, choose the class maximizing $t^\top\Sigma^{-1}\mu_c-\tfrac12\mu_c^\top\Sigma^{-1}\mu_c+\log\pi_c$. Exponentiate these discriminants and divide by their sum to get the pooled Gaussian posterior.

### Appropriate uses

Classify spectra by applying a pooled-covariance discriminant rule after supervised PLS compression.

Use when classes are approximately separated by linear boundaries in a small set of PLS scores. The pooled within-class score covariance needs sufficient calibration rank. Logistic regression also gives linear boundaries in fixed scores, while QDA allows quadratic boundaries.

### Limits and validation

With `preset="rchemo"`, all held-out labels agree with R rchemo 0.1-4 in the six comparisons. The pooled score covariance must be nonsingular.

### Implementation

The default fit uses SIMPLS scores. Both logistic regression and LDA on these scores give linear boundaries. QDA allows curved boundaries.

Use `preset="rchemo"` to compare labels with R rchemo 0.1-4 `plslda`. The preset uses SVD PLS2 scores, empirical priors and unscaled blocks.

### Sources and provenance

Current implementation: [cpp/src/core/pls_lda.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_lda.cpp).

## Qualification

Comparison with [rchemo::plslda 0.1-4](https://github.com/cran/rchemo/blob/0.1-4/R/plsprobda.R) using `preset="rchemo"`.


### API and bindings

**C ABI:** [`n4m_estimators_pls_lda_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L68). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSLDA(*, n_components=2, solver='simpls', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4230).

```python
from n4m.roles import PLSLDA

import numpy as np

class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.
model = PLSLDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_lda(n_components = 2L, solver = "simpls", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1263).

```r
library(n4m)
spec <- n4m_pls_lda()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.classification.pls_lda');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`PLSLDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4451).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSLDA();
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
let id = "models.classification.pls_lda";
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