# `n_pls` — N-way PLS (trilinear PLS, Bro 1996)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference** (N-way Toolbox 3.5 npls + npred)

## Description

Predict responses from multiway spectra while retaining their experimental mode structure.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `mode_j` | `int` (required) | `—` | Length of the second mode (J) of the 3-way input tensor. Minimum `1`. |
| `mode_k` | `int` (required) | `—` | Length of the third mode (K) of the 3-way input tensor. Minimum `1`. |

## Explanations

### Bibliographic source

Bro, R. (1996). Multiway calibration. Multilinear PLS. Journal of Chemometrics 10(1), 47-61.
[DOI](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C).

Andersson, C. A. & Bro, R. (2000). The N-way Toolbox for MATLAB. Chemometrics and Intelligent
Laboratory Systems 52(1), 1-4. [DOI](https://doi.org/10.1016/S0169-7439(00)00071-X).

Kossaifi, J., Panagakis, Y., Anandkumar, A. & Pantic, M. (2019). TensorLy: tensor learning in
Python. Journal of Machine Learning Research 20(26), 1-6.
[Publication](https://jmlr.org/papers/v20/18-277.html).

### Mathematical principle

Flatten each $J\times K$ spectrum in column order $jK+k$. Centre X and Y across calibration
samples. For each component, take the dominant left singular vector of the current $X^\top
Y$, reshape it and obtain the two mode weights from its leading singular pair. Regress the
predictor and response residuals on the resulting score and deflate both. For several
responses the native two-SVD extraction differs from the score iteration used by the N-way
Toolbox.

For sample $i$ with matrix slice $X_i$ and mode weights $u,v$, a trilinear score is $u^\top X_i v$. The mode weights describe separate experimental axes in the spectral tensor.

### Appropriate uses

Predict responses from multiway spectra while retaining their experimental mode structure.

Use for three-way spectra when preserving each measurement mode is important for calibration. Validate the separable component rank inside training folds. A flattened linear calibration may be preferable when the modes do not have a meaningful joint structure.

### Limits and validation

On two 40 × 6 × 5 tensors with one response, one to three components and 12 held-out rows,
all six comparisons passed with the N-way Toolbox (maximum absolute 1.8e-15) and TensorLy
CP-PLSR (2.67e-15 absolute, 2.97e-14 relative).

### Implementation

The generic NPLS regressor stores the affine prediction coefficients in flattened
channel coordinates. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/tensor_pls.cpp).

For N-way Toolbox 3.5 `npls` and `npred` in GNU Octave 10.3.0, match the two mode sizes and component count. Centre both training and query data using training means. Restore the response mean to the predictions. See the [N-way Toolbox](https://ucphchemometrics.com/nway/).

### Sources and provenance

Current implementation: [cpp/src/core/tensor_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/tensor_pls.cpp).

## Qualification

Comparison with [N-way Toolbox 3.5 npls + npred](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1<47::AID-CEM400>3.0.CO;2-C).


### API and bindings

**C ABI:** [`n4m_estimators_n_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L197). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`NPLS(*, n_components=2, mode_j=None, mode_k=None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5661).

```python
from n4m.roles import NPLS

mode_j, mode_k = 6, 5  # X_train has 6 * 5 columns.
model = NPLS(mode_j=mode_j, mode_k=mode_k)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Each row is a flattened sample of dimensions mode_j by mode_k. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_tensor_pls(n_components = 2L, mode_j = NULL, mode_k = NULL)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1517).

```r
library(n4m)
spec <- n4m_tensor_pls(mode_j = mode_j, mode_k = mode_k)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. The two mode sizes must multiply to the number of columns.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.tensor_pls');
step.params = struct('mode_j', mode_j, 'mode_k', mode_k);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. The two mode sizes must multiply to the number of columns.

**JavaScript / WASM (source-verified):** [`NPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6086).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.NPLS({ mode_j, mode_k });
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Each row is a flattened sample of dimensions mode_j by mode_k. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "models.specialized.tensor_pls";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("mode_j", mode_j)?;
params.set_int("mode_k", mode_k)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. Each row of x is a flattened sample of dimensions mode_j by mode_k. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)