# `gpr_pls` — Gaussian Process on PLS scores

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Model a nonlinear response to spectra using a Gaussian process on supervised PLS scores.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `length_scale` | `double` | `1.0` | Distance in PLS score space governing how rapidly the Gaussian kernel decays. Minimum `0.0`. |
| `noise_level` | `double` | `0.001` | Noise variance in squared response units relative to unit signal variance. It is added to the kernel diagonal. Minimum `0.0`. |

## Explanations

### Bibliographic source

Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §6.4 (Gaussian Processes). — combined with a preliminary PLS dimensionality reduction for spectroscopy. [https://link.springer.com/book/9780387310732](https://link.springer.com/book/9780387310732).

### Mathematical principle

Centre X and y without scaling. Fit a Gaussian process on the SIMPLS scores using a unit signal variance and fixed length scale and noise variance.

On score vectors $t_i,t_j$ use the unit-amplitude kernel $K_{ij}=\exp[-\|t_i-t_j\|^2/(2\ell^2)]$ with length scale $\ell$. Solve $(K+\sigma_n^2 I)a=y-\bar y$, where $\sigma_n^2$ is the diagonal noise level. For query score $t$, predict $\bar y+\sum_i a_i\exp[-\|t-t_i\|^2/(2\ell^2)]$.

### Appropriate uses

Model a nonlinear response to spectra using a Gaussian process on supervised PLS scores.

Use for a single response. Each SIMPLS score column has unit Euclidean norm, so its root mean square is $1/\sqrt n$. Retune `length_scale` when the calibration size changes.

### Limits and validation

Antisymmetric centered targets on symmetric rank-one predictors give the target mean at the origin.

### Implementation

The fit uses the supplied kernel settings without optimizing marginal likelihood.

No published implementation verified. Searched scikit-learn GaussianProcessRegressor and KF- PLS. A fit of centered SIMPLS before a fixed RBF Gaussian process with white noise is required.

### Sources and provenance

Current implementation: [cpp/src/core/gpr_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/gpr_pls.cpp).

## Qualification

Comparison with sklearn PLSRegression + GaussianProcessRegressor.


### API and bindings

**C ABI:** [`n4m_estimators_gpr_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L311). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GPRPLS(*, n_components=2, length_scale=1, noise_level=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5515).

```python
from n4m.roles import GPRPLS

model = GPRPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_gpr_pls(n_components = 2L, length_scale = 1.0, noise_level = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1493).

```r
library(n4m)
spec <- n4m_gpr_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.gpr_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`GPRPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5925).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.GPRPLS();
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
let id = "models.specialized.gpr_pls";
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