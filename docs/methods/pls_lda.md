# `pls_lda` — PLS-LDA

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (rchemo::plslda)

## Description

PLS-LDA — LDA on PLS scores

> **Registry note** — Centered unscaled SIMPLS followed by shared-covariance moment LDA with empirical priors.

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

PLS-LDA is a two-stage classifier: first project $\mathbf{X}$ into the PLS latent space using one-hot encoded class labels as $\mathbf{Y}$, then fit Linear Discriminant Analysis on the resulting scores $\mathbf{T} = \mathbf{X}\mathbf{W}$.

LDA in the latent space is well-conditioned (the score matrix has $k \ll p$ columns by construction), and the PLS projection has already aligned the latent axes with the class separation direction. This is more robust than applying LDA directly to high-dimensional $\mathbf{X}$, where the within-class covariance is singular.

The decision boundary is **linear in the latent space** (and therefore also linear in the original feature space via $\mathbf{W}$). For non-linear class boundaries use PLS-QDA or PLS-logistic.

### Appropriate uses

Multiclass classification using supervised PLS scores followed by a shared-covariance Gaussian discriminant.

### Limits and validation

LDA covariance assumptions apply in score space; score extraction and class imbalance must be handled inside validation.

### Implementation

The public estimator centers X and the one-hot response, extracts unscaled SIMPLS scores, and fits a shared-covariance LDA with empirical class priors. Qualification compares R `pls::simpls.fit` and `MASS::lda(method='moment')`. The scikit-learn default NIPALS pipeline is measured as a diagnostic.

### Sources and provenance

Current implementation: [cpp/src/core/pls_lda.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_lda.cpp).

## Qualification

Primary reference: rchemo::plslda 0.1-4.
Resolved one-hot PLS2 scores, proportional priors, no X or Y scaling and nonsingular class covariance estimates.

[Package source or manual](https://github.com/cran/rchemo/blob/0.1-4/R/plsprobda.R)

preset=rchemo; nlv=n_components; prior=prop; Xscaling=Yscaling=none. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.

Two 50 × 14 calibration designs, three ordered classes with unequal counts and one to three components.
Held-out class labels in the sorted label encoding.

6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_lda_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L68). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSLDA(*, n_components=2, solver='simpls', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4048).

```python
from n4m.roles import PLSLDA

model = PLSLDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_lda(n_components = 2L, solver = "simpls", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1227).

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

**JavaScript / WASM (source-verified):** [`PLSLDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4326).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — rchemo::plslda (R, established-package): preset=rchemo; nlv=n_components; prior=prop; Xscaling=Yscaling=none. 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 6/6 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 0 and relative 0. `benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)