# `pls_logistic` — PLS-logistic regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

PLS-Logistic — Logistic regression on PLS scores

> **Registry note** — Strict parity uses SIMPLS and an independent SciPy fit of the baseline-class ridge softmax score equations.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `max_iter` | `int` | `500` | Maximum iterations for iterative solvers. Minimum `1`. |

## Explanations

### Bibliographic source

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17–46. Verified primary link: [https://doi.org/10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

### Mathematical principle

The implementation extracts a fixed PLS score matrix, then fits a ridge-regularized multinomial logistic model on those scores with Newton updates and a softmax likelihood. Unlike iterative PLS-GLR variants, it does not recompute PLS directions from an IRLS working response.

### Appropriate uses

Multiclass probabilistic classification with a linear softmax model on a fixed PLS score representation.

### Limits and validation

The softmax head uses fixed PLS scores, free intercepts and a slope penalty of 1e-4. The component count needs validation.

### Implementation

Probabilities are produced by the multinomial softmax head in `cpp/src/core/pls_logistic.cpp`. Component count, regularization, and convergence settings all affect calibration.

### Sources and provenance

Current implementation: [cpp/src/core/pls_logistic.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_logistic.cpp).

## Qualification

The primary reference uses sklearn.cross_decomposition.PLSRegression + sklearn.linear_model.LogisticRegression (composed stock primitives).
Binary class labels from normalized one-component PLS scores with unpenalized intercept and slope penalty 1e-4.

Baseline logit equals zero and posterior probabilities sum to one.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_pls_logistic_baseline_and_posterior_normalization`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_logistic_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L87). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSLogistic(*, n_components=2, max_iter=500)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4083).

```python
from n4m.roles import PLSLogistic

model = PLSLogistic()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_logistic(n_components = 2L, max_iter = 500L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1229).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)