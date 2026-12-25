# `fused_sparse_pls` — Fused-sparse PLS

_Group_: **Sparse** · _Registry tolerance_: `1e-10`
 · **Original Methods operation**

## Description

Fused sparse PLS (§7)

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `l1_lambda` | `double` | `0.05` | Strength of post-fit whole-matrix coefficient shrinkage. Minimum `0.0`. |
| `fusion_lambda` | `double` | `0.05` | Strength of successive neighbour averaging applied to interior wavelength coefficients. Minimum `0.0`. |

## Explanations

### Bibliographic source

Original n4m post-fit heuristic built on Sijmen de Jong (1993), *SIMPLS: An alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263. https://doi.org/10.1016/0169-7439(93)85002-X.

### Mathematical principle

After SIMPLS and whole-matrix coefficient shrinkage, four fixed passes smooth adjacent coefficient rows. Each pass updates all interior coefficients from the preceding pass and fixes the endpoints. The qualification witness applies the fourth power of the smoothing matrix to the coefficients of R pls::simpls.fit 2.8-5.

### Appropriate uses

Exploratory smoothing of adjacent regression coefficients for ordered spectral variables.

### Limits and validation

This is four fixed neighbour-averaging passes, not a fused-lasso/total-variation optimizer; l1_lambda uses post-SIMPLS group shrinkage.

### Implementation

`l1_lambda` shrinks the full predictive coefficient matrix as one group before four neighbour-averaging passes. `fusion_lambda` controls the strength of the n4m smoothing heuristic.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

original (no external reference). The native post-fit heuristic shrinks SIMPLS coefficients and applies four simultaneous neighbor-averaging passes. The closed-form three-feature and zero-coefficient limits are checked in bindings/python/tests/test_catalog_analytic_profiles.py::test_fused_sparse_pls_three_feature_fusion_has_closed_form.

Three features with closed-form affine coefficients and four smoothing passes.
Closed-form fused coefficients and predictions.

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_catalog_analytic_profiles.py:test_fused_sparse_pls_three_feature_fusion_has_closed_form`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_fused_sparse_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L273). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FusedSparsePLS(*, n_components=2, l1_lambda=0.05, fusion_lambda=0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4996).

```python
from n4m.roles import FusedSparsePLS

model = FusedSparsePLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_fused_sparse_pls(n_components = 2L, l1_lambda = 0.05, fusion_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1393).

```r
library(n4m)
spec <- n4m_fused_sparse_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.sparse.fused_sparse_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`FusedSparsePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5413).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FusedSparsePLS();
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
let id = "models.sparse.fused_sparse_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)