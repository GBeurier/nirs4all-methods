# `kernel_pls_rbf` — Centered-Gram SIMPLS kernel regression

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference** (rchemo::dkplsr)

## Description

Fit a nonlinear spectral calibration by extracting PLS components from a centred kernel Gram matrix.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `kernel` | `enum` | `"rbf"` | Similarity function used to build the predictor Gram matrix. Values are `linear`, `rbf`, `polynomial`, `sigmoid`. |
| `gamma` | `double` | `0.0` | Kernel coefficient used by the nonlinear kernels. A zero value uses the reciprocal predictor count. Minimum `0.0`. |
| `coef0` | `double` | `1.0` | Independent term in polynomial / sigmoid kernels. |
| `degree` | `int` | `3` | Degree of the polynomial kernel (ignored otherwise). Minimum `1`. |
| `gram_centering` | `enum` | `"double"` | Center the Gram matrix on both sides or only down each column. Values are `double`, `column`. |
| `solver` | `enum` | `"simpls"` | Use SIMPLS or, with column centering, SVD PLS2. Values are `simpls`, `pls2`. |
| `scale_y` | `bool` | `false` | Divide each centered target by its training sample standard deviation and return predictions in original units. |
| `preset` | `enum` | `"none"` | rchemo fits SVD PLS2 to the column-centered Gram matrix. Values are `none`, `rchemo`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `rchemo` | rchemo 0.1-4 dkplsr | `gram_centering=column`, `solver=pls2` | — |

## Explanations

### Bibliographic source

Sijmen de Jong (1993). *SIMPLS: An alternative approach to partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 18(3), 251–263. https://doi.org/10.1016/0169-7439(93)85002-X.

### Mathematical principle

Form the linear, RBF, polynomial or sigmoid Gram matrix of calibration rows, centre it, and fit SIMPLS in Gram coordinates. Predict from each query's kernel similarities to the retained calibration rows. The fit uses unscaled spectra. With `gamma=0` it sets $\gamma=1/p$ for $p$ columns. Tune the kernel on validation data or standardize the columns within each training fold.

For $n$ training rows and $K_{ij}=k(x_i,x_j)$, set $H=I-\mathbf1\mathbf1^\top/n$ and fit the dual coefficient matrix $A$ to $K_c=HKH$. Add the training response mean to the training-centred cross-kernel row times $A$ for prediction. The kernel functions on spectra $x,z$ are $x^\top z$, $e^{-\gamma\|x-z\|^2}$, $(\gamma x^\top z+c_0)^d$ and $\tanh(\gamma x^\top z+c_0)$ for linear, RBF, polynomial and sigmoid, respectively. Here $c_0$ is the kernel offset and $d$ the polynomial degree.

### Appropriate uses

Fit a nonlinear spectral calibration by extracting PLS components from a centred kernel Gram matrix.

Use when spectral similarity is informative. Prediction requires the calibration rows. The Gram matrix requires storage proportional to the square of the sample count.

### Limits and validation

With the rchemo preset, 22 of 24 comparisons meet the tolerance. For the other two sigmoid fits, with two and three components, rchemo 0.1-4 predictions differ more from the high-precision PLS2 calculation.

### Implementation

The centred Gram matrix is the predictor matrix for SIMPLS. Bilateral kernel deflation is available in [Rosipal–Trejo kernel PLS](models_pls_kernel_rosipal_trejo.md).

The comparison with R rchemo 0.1-4 `dkplsr` uses `preset="rchemo"` and uniform weights. This fits SVD PLS2 to the column-centred Gram matrix. The default uses SIMPLS and double centring.

### Sources and provenance

Current implementation: [cpp/src/core/kernel_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp).

## Qualification

Comparison with [rchemo::dkplsr 0.1-4](https://github.com/cran/rchemo/blob/0.1-4/R/dkplsr.R) using `preset="rchemo"`.


### API and bindings

**C ABI:** [`n4m_estimators_kernel_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L215). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`KernelPLS(*, n_components=2, kernel='rbf', gamma=0, coef0=1, degree=3, gram_centering='double', solver='simpls', scale_y=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4865).

```python
from n4m.roles import KernelPLS

model = KernelPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kernel(n_components = 2L, kernel = "rbf", gamma = 0.0, coef0 = 1.0, degree = 3L, gram_centering = "double", solver = "simpls", scale_y = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1381).

```r
library(n4m)
spec <- n4m_kernel()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.kernel');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`KernelPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5205).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.KernelPLS();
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
let id = "models.pls.kernel";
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