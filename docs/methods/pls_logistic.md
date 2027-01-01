# `pls_logistic` — PLS-logistic regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Estimate class probabilities from a supervised low-dimensional representation of the spectra.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `max_iter` | `int` | `500` | Maximum number of Newton iterations before the fit fails. Minimum `1`. |

## Explanations

### Bibliographic source

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17–46. [https://doi.org/10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

### Mathematical principle

The implementation extracts a fixed PLS score matrix, then fits a ridge-regularized multinomial logistic model on those scores with Newton updates and a softmax likelihood. Unlike iterative PLS-GLR variants, it does not recompute PLS directions from an IRLS working response.

For score row $t$ and class $c$ with coefficients $\beta_c$ and intercept $b_c$, compute

$$
p_c(t)=\frac{\exp(b_c+t^\top\beta_c)}{\sum_d\exp(b_d+t^\top\beta_d)}.
$$

Fit the head by minimizing $-\sum_i\log p_{y_i}(t_i)+(10^{-4}/2)\sum_c\|\beta_c\|_2^2$, where $y_i$ is the class of observation $i$. Predict the class with the highest probability.

### Appropriate uses

Estimate class probabilities from a supervised low-dimensional representation of the spectra.

Use this model for class probabilities with linear decision boundaries. Select the number of components within training folds.

### Limits and validation

Choose the component count within training folds. The lowest class code has a fixed zero logit. With three or more classes, changing the baseline can change the penalized probabilities. The slope penalty is fixed at 1e-4. The fit fails if Newton iteration has not converged by `max_iter`.

### Implementation

The baseline class has zero intercept and zero slopes. The remaining intercepts are free.

No published implementation verified. Searched plsRglm and Bioconductor gpls. Both implement PLS–GLM fitting procedures rather than multinomial logistic regression on a fixed SIMPLS score matrix with a free intercept and slope penalty.

### Sources and provenance

Current implementation: [cpp/src/core/pls_logistic.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_logistic.cpp).

## Qualification

Comparison with sklearn.cross_decomposition.PLSRegression + sklearn.linear_model.LogisticRegression.


### API and bindings

**C ABI:** [`n4m_estimators_pls_logistic_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L87). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSLogistic(*, n_components=2, max_iter=500)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4089).

```python
from n4m.roles import PLSLogistic

import numpy as np

class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.
model = PLSLogistic()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_logistic(n_components = 2L, max_iter = 500L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1233).

```r
library(n4m)
spec <- n4m_pls_logistic()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.classification.pls_logistic');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`PLSLogistic.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4363).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSLogistic();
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
let id = "models.classification.pls_logistic";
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