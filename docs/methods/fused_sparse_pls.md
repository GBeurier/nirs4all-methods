# `fused_sparse_pls` — SIMPLS with global shrinkage and coefficient smoothing

_Group_: **Regularised** · _Registry tolerance_: `1e-10`
 · **Original Methods operation**

## Description

Shrink a PLS calibration and smooth its coefficient profiles across neighbouring wavelengths.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `l1_lambda` | `double` | `0.05` | Whole-matrix shrinkage in coefficient units. Retune when the units of X or Y change. Minimum `0.0`. |
| `fusion_lambda` | `double` | `0.05` | Strength of successive neighbour averaging applied to interior wavelength coefficients. Minimum `0.0`. |

## Explanations

### Bibliographic source

Original n4m post-fit heuristic built on Sijmen de Jong (1993), *SIMPLS: An alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263. https://doi.org/10.1016/0169-7439(93)85002-X.

### Mathematical principle

Fit SIMPLS, shrink the entire coefficient matrix together, then perform four simultaneous neighbour-averaging passes on interior rows. Both endpoints remain fixed during smoothing.

For the fitted matrix $B$ and shrinkage strength $\lambda_s$, first multiply $B$ by $\max(0,1-\lambda_s/\|B\|_F)$ when $B$ is nonzero. For fusion strength $\lambda_f$, set $\rho=\lambda_f/(1+\lambda_f)$ and update each interior coefficient row $b_j$ from the previous pass as $(1-\rho)b_j+\rho(b_{j-1}+b_{j+1})/2$.

### Appropriate uses

Shrink a PLS calibration and smooth its coefficient profiles across neighbouring wavelengths.

Use this smoothing heuristic for ordered wavelengths. It does not solve the fused lasso or select individual wavelengths. A large enough penalty sets the whole coefficient matrix to zero.

### Limits and validation

Compare with unmodified SIMPLS on held-out spectra. Both penalties at zero leave the fitted coefficients unchanged.

### Implementation

The fit centres predictors and responses without scaling. Smoothing leaves the endpoints unchanged.

No published implementation verified. The SIMPLS-based coefficient shrinkage and four neighborhood smoothing passes form a native heuristic.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI:** [`n4m_estimators_fused_sparse_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L273). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FusedSparsePLS(*, n_components=2, l1_lambda=0.05, fusion_lambda=0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5272).

```python
from n4m.roles import FusedSparsePLS

model = FusedSparsePLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_fused_sparse_pls(n_components = 2L, l1_lambda = 0.05, fusion_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1437).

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

**JavaScript / WASM (source-verified):** [`FusedSparsePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5645).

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

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)