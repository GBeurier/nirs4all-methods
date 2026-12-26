# `kernel_pls_rosipal_trejo` — n4m.estimators.regression.kernel.kernel_pls_rosipal_trejo

_Namespace_: **`n4m.estimators.regression.kernel`** · _Fully-qualified_: `n4m.estimators.regression.kernel.kernel_pls_rosipal_trejo` · _Catalog id_: `models.pls.kernel_rosipal_trejo`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`KernelRosipalTrejo(*, n_components=2, kernel='rbf', gamma=0, coef0=1, degree=3, deflation='bilateral')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4705).

```python
from n4m.roles import KernelRosipalTrejo

model = KernelRosipalTrejo()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kernel_rosipal_trejo(n_components = 2L, kernel = "rbf", gamma = 0.0, coef0 = 1.0, degree = 3L, deflation = "bilateral")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1347).

```r
library(n4m)
spec <- n4m_kernel_rosipal_trejo()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.kernel_rosipal_trejo');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`KernelRosipalTrejo.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5067).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.KernelRosipalTrejo();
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
let id = "models.pls.kernel_rosipal_trejo";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `kernel` | `enum` | `"rbf"` | Similarity function used to construct the Gram matrix. Values are `linear`, `rbf`, `polynomial`. |
| `gamma` | `double` | `0.0` | Nonlinear kernel coefficient. A zero value uses the reciprocal predictor count. Minimum `0.0`. |
| `coef0` | `double` | `1.0` | Additive constant in the polynomial kernel. Minimum `0.0`. |
| `degree` | `int` | `3` | Degree of the polynomial kernel (ignored otherwise). Minimum `1`. |
| `deflation` | `enum` | `"bilateral"` | Use bilateral kernel-and-response deflation (default), or response-only updates with a fixed Gram matrix. Values are `bilateral`, `response_only`. |

## Explanations

### Bibliographic source

Rosipal, R. and Trejo, L. J. (2001). Kernel Partial Least Squares Regression in Reproducing
Kernel Hilbert Space. Journal of Machine Learning Research 2, 97–123.
[Publication](https://www.jmlr.org/papers/v2/rosipal01a.html).

### Mathematical principle

Centre the training Gram matrix and targets. The default bilateral deflation updates both the Gram matrix and response residuals, with up to 500 score iterations per component. Response-only mode keeps the centred Gram matrix fixed, with up to 1,000 score iterations.

At each step let $t$ be the unit kernel score and $Q=I-tt^\top$. Bilateral deflation uses $K\leftarrow QKQ$ and $Y\leftarrow QY$. Response-only mode applies $Q$ to the response residual only. The prediction is the centred cross-Gram row times fitted dual coefficients plus the training response mean.

### Appropriate uses

Calibrate possibly nonlinear spectral responses using iterated latent scores in kernel space.

Use when a nonlinear relation is plausible and retaining calibration spectra is acceptable. The Gram matrix grows quadratically with the number of training spectra. Tune kernel parameters and latent rank inside the validation design.

### Limits and validation

Both package comparisons passed the strict budget on six held-out cells. The rchemo checks
used `tol=1e-13` and `maxit=500` and the maximum absolute difference was 1.44e-13. See the
<a href="../divergence-register.html#kernel-pls-bigplsr-response-deflation">deflation convention</a>.

### Implementation

Use the generic regressor through `KernelRosipalTrejo` in Python, `n4m_kernel_rosipal_trejo`
in R or the [public C estimator
API](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h).

Use `deflation=bilateral` with uniform row weights in the primary R `rchemo::kplsr` 0.1-4
comparison. Use `deflation=response_only` to match secondary R bigPLSR 0.7.2
`pls_fit(algorithm='rkhs', backend='arma')` with the centred Gram held fixed.

### Sources and provenance

https://www.jmlr.org/papers/v2/rosipal01a.html; https://search.r-project.org/CRAN/refmans/rchemo/html/kplsr.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp

## Catalog note

>-


_See also_: [methods index](index.md).