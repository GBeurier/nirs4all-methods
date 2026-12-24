# `ecr` — ECR — Elastic Component Regression

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference, recorded draws** (libPLS::ecr + ecrpred)

## Description

Elastic Component Regression

> **Registry note** — Stock libPLS ecr and ecrpred, without scaling, in GNU Octave.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `alpha` | `double` | `0.5` | Mixture of predictor variance and predictor–response association in the centred eigenproblem. Minimum `0.0`. Maximum `1.0`. |
| `preset` | `enum` | `"none"` | The libpls_1_95 preset selects the relative-change rule. Values are `none`, `libpls_1_95`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `libpls_1_95` | libPLS 1.95 ecr (powermethod relative eigenvector change) | `eigenvector_stop=relative_change` | — |

## Explanations

### Bibliographic source

Li, H.-D., Liang, Y.-Z. & Xu, Q.-S. (2010). *Uncover the path from PCR to PLS via elastic component regression*. Chemometrics and Intelligent Laboratory Systems 104(2), 341--346. DOI [10.1016/j.chemolab.2010.08.003](https://doi.org/10.1016/j.chemolab.2010.08.003).

### Mathematical principle

For each component the implementation forms $\mathbf H=(1-\alpha)\mathbf X^T\mathbf X+\alpha(\mathbf X^T\mathbf Y)(\mathbf X^T\mathbf Y)^T$, takes its dominant eigenvector, computes the corresponding scores and loadings, and sequentially deflates X and Y. alpha therefore interpolates the implemented variance and squared-covariance criteria.

### Appropriate uses

Supervised dimension reduction that explicitly blends X variance and X--Y covariance before regression.

### Limits and validation

alpha changes the eigensystem and must be validated; endpoint interpretations assume the implemented scaling and sequential deflation.

### Implementation

The earlier scalar formula mixing $w^TX^TXw$ with $w^TX^TY$ was dimensionally incomplete for multivariate Y. The matrix H above is the authoritative implemented criterion.

### Sources and provenance

Current implementation: [cpp/src/core/ecr.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ecr.cpp).

## Qualification

Primary reference: libPLS::ecr + ecrpred 1.95.
Centered PLS1 with preset=libpls_1_95. Map n_components to A and pass alpha unchanged.

[Package source or manual](https://www.libpls.net/)

Centered PLS1 with preset=libpls_1_95. Map n_components to A and pass alpha unchanged. The power iteration stops at relative change 1e-10.
Held-out predictions.

Predictions for alpha=0, 0.5 and 1. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_ecr_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L419). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ECR(*, n_components=2, alpha=0.5, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5115).

```python
from n4m.roles import ECR

model = ECR()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ecr(n_components = 2L, alpha = 0.5, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1417).

```r
library(n4m)
spec <- n4m_ecr()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.ecr');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`ECR.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5550).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ECR();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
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
let id = "models.specialized.ecr";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`ecr(X, y, *, alpha: float = 0.5, n_components: int = 2)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8876). Import it with `from n4m.estimators.regression.latent import ecr`. It has the parameters of this signature and not those of the table.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — libPLS::ecr + ecrpred (GNU Octave, authors-code): The relative eigenvector change criterion of libPLS powermethod.m gives maximum absolute error 2.67e-15 on three synthetic and one sampled reflectance case.. The native and published calls use the same calibration matrix.

- **Parity evidence** — Predictions for alpha=0, 0.5 and 1. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)