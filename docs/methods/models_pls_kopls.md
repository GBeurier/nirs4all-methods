# `kopls` — n4m.estimators.regression.latent.kopls

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.kopls` · _Catalog id_: `models.pls.kopls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`KOPLS(*, n_components=1, n_orthogonal=1, kernel='rbf', gamma=0, coef0=1, degree=3, scale_y=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4811).

```python
from n4m.roles import KOPLS

model = KOPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kopls(n_components = 1L, n_orthogonal = 1L, kernel = "rbf", gamma = 0.0, coef0 = 1.0, degree = 3L, scale_y = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1365).

```r
library(n4m)
spec <- n4m_kopls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.kopls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`KOPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5150).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.KOPLS();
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
let id = "models.pls.kopls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `1` | Predictive count up to the resolved response rank. Minimum `1`. |
| `n_orthogonal` | `int` | `1` | Number of orthogonal score projections. Minimum `0`. |
| `kernel` | `enum` | `"rbf"` | Linear, radial basis or polynomial kernel. Values are `linear`, `rbf`, `polynomial`. |
| `gamma` | `double` | `0.0` | Positive kernel multiplier. Zero requests the reciprocal of the predictor count. Minimum `0.0`. |
| `coef0` | `double` | `1.0` | Additive constant in the polynomial kernel. |
| `degree` | `int` | `3` | Positive integer exponent of the polynomial kernel. Minimum `1`. |
| `scale_y` | `bool` | `false` | Standardize responses using training sample standard deviations. |

## Explanations

### Bibliographic source

Rantalainen et al. (2007). Kernel-based orthogonal projections to latent structures. [DOI](https://doi.org/10.1002/cem.1071).

### Mathematical principle

Compute predictive directions in the reproducing kernel space. At each orthogonal step remove the normalized score of the residual kernel most strongly associated with the predictive scores. The fit uses unscaled spectra. With `gamma=0` it sets $\gamma=1/p$ for $p$ columns. Tune the kernel on validation data or standardize the columns within each training fold.

For spectra $x,z$ the linear kernel is $x^\top z$, the RBF kernel is $\exp(-\gamma\|x-z\|^2)$ and the polynomial kernel is $(\gamma x^\top z+c_0)^d$. For centered Gram matrix $K$ take leading singular vectors $C$ and values $S$ of $Y^T K Y$. Form $U=YC$ and $T=KU S^{-1/2}$. Extract the leading direction of $T^T(K-TT^T)T$, normalize the corresponding residual score and deflate the kernel and scores. The final regression uses $T^+ U C^T$.

### Appropriate uses

Model a nonlinear response while filtering orthogonal score variation.

Select the kernel and both ranks on training folds. Keep the training predictors private when exporting the model.

### Limits and validation

The training Gram matrix needs quadratic space. Fitted models retain the training predictors. Unresolved directions cause a numerical refusal.

### Implementation

The native implementation tracks each score as a dual vector and saves the combined regression map. A query only needs its kernel row against training predictors.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

## Qualification

Comparison with [ml-pls KOPLS 4.4.1](https://www.npmjs.com/package/ml-pls/v/4.4.1).

## Catalog note

K-OPLS on a centered Gram matrix. Retains training rows for kernel evaluation. Predictive component count cannot exceed resolved response rank.


_See also_: [methods index](index.md).