# `kernel_pls_rbf` — Centered-Gram SIMPLS kernel regression

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (rchemo::dkplsr)

## Description

Non-linear kernel PLS (RBF kernel)

> **Registry note** — R `kernlab::kernelMatrix` (RBF/poly/sigmoid) + `pls::plsr` on the centered kernel matrix. The scalar response fit stops after one component when the RBF Gram matrix is exactly the identity.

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

Kernel PLS here is ordinary partial least squares fitted on the centred Gram matrix. With training rows $x_1, \dots, x_n$, $K_{ij} = k(x_i, x_j)$ and $J$ the all-ones matrix, the centred matrix $K_c = (I - J/n) K (I - J/n)$ is the $n \times n$ design matrix of a SIMPLS regression of the centred response: the cross-covariance is $K_c^T Y_c$, each score is $t = K_c r$, and the dual coefficients $\alpha$ are the regression coefficients on that design. For new rows the implementation evaluates their kernel against every stored training row, centres that cross-kernel with the saved training row and grand means, and applies the learned dual coefficients. RBF, polynomial, and sigmoid kernels are available through the kernel configuration.

This is the estimator that R `kernlab::kernelMatrix` followed by `pls::plsr(method = "simpls")` on the centred Gram matrix computes. The related algorithm of Rosipal & Trejo (2001) scores with $t = K_c u$ and deflates the Gram matrix on both sides, $K \leftarrow (I - t t^T) K (I - t t^T)$, which is ordinary linear PLS on the predictors for a linear kernel. The estimators can agree when $K_c$ is a projector, as in the saturated RBF limit. The benchmark controls show different predictions with a linear kernel too.

### Appropriate uses

Nonlinear calibration when similarity in a chosen kernel space is scientifically plausible.

### Limits and validation

Prediction needs all training rows, costs O(n_train*n_new), and training stores an O(n_train^2) Gram matrix; kernel parameters require nested validation.

The stable catalog ID is `models.pls.kernel`. The separate bilateral-deflation fit follows Rosipal & Trejo (2001) as `models.pls.kernel_rosipal_trejo`. Results from it (for example `bigPLSR::pls_fit(algorithm = "rkhs")` 0.7.2) differ from the centered-Gram SIMPLS results. Scoped observation from the SDK comparison table: on the four archived kernel scopes (72 × 12 and 48 × 64 calibration rows; RBF with 1 component, polynomial with 2 components) the predictions of the portable C++ operation and of `bigPLSR` differ by a relative RMSE of 0.136, 0.230, 2.2e-7 and 0.402. The 2.2e-7 case is a saturated RBF Gram matrix, where the two estimators coincide. A NumPy transcription of the Rosipal & Trejo algorithm reproduces `bigPLSR` to 3e-15, and one of ordinary PLS on the centred Gram design reproduces the C++ operation to 1.2e-15. These are standalone witnesses on fixed archived inputs, not SDK archives, and an agreement or a difference on those scenarios is not an algorithm-level claim. The scope, versions and controls are in [parity/SCIENTIFIC_QUALIFICATION.md](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md) (*MIR-PLS, fused sparse PLS and kernel PLS references*) and `benchmarks/cross_binding/kernel_pls_controls.py`.

### Implementation

The fit is the SIMPLS recursion of `pls::plsr(method = "simpls")` applied to the centred Gram matrix as the design (`cpp/src/core/kernel_pls.cpp`). Out-of-sample prediction is implemented and requires the stored training predictors. Its memory is $O(n_{train}^2)$ for the Gram matrix and prediction kernel work is $O(n_{train}n_{new})$.

### Sources and provenance

Current implementation: [cpp/src/core/kernel_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp).

## Qualification

Primary reference: rchemo::dkplsr 0.1-4.
preset=rchemo. It uses column-centered Gram PLS2. Two 50 x 14 calibration designs, 15 held-out rows each, one to three components and four kernel families. The default double-centered SIMPLS has no directly verified primary.

[Package source or manual](https://github.com/cran/rchemo/blob/0.1-4/R/dkplsr.R)

nlv=n_components. krbf for RBF, kpol(degree=1, gamma=1, coef0=0) for linear, kpol for polynomial, ktanh for sigmoid. Match gamma, coef0 and degree where applicable. 22/24 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.17241e-11 and relative 2.06507e-10. The saturated seed-91 sigmoid k=2/k=3 cells exceed the strict budget (ratios 1.07 and 1.48) through cancellation of the separately formed intercept, which depends on the reference's floating-point evaluation order. Independent 50- and 80-digit PLS2 deflation confirms all Methods predictions within budget and two rchemo disagreements.

- Secondary: fastpls.PLS(method='kernelpls') 0.1.0 (`equivalent-on-domain`). RBF and polynomial kernels, scaling=none, native double-centered Gram SIMPLS, matching gamma, degree and offset.
  Stock fastPLS 0.1.0 with OpenBLAS. Twelve nonlinear held-out cells, two 27 × 8 calibration designs, one to three components and nine held-out rows. Maximum absolute error 4.67e-15.

preset=rchemo only. It uses column-centered Gram PLS2. Two 50 × 14 calibration designs, 15 held-out rows each, one to three components and four kernel families. The default double-centered SIMPLS has no directly verified primary.
Held-out predictions. Retain all measured failures.

The original campaign measured 22/24 direct agreements. After the sigmoid centering correction, both remaining cases pass MF6. On seed 91 with two and three sigmoid components, rchemo 0.1-4 is less accurate than n4m. Maximum absolute errors against the 50- and 80-digit PLS2 control are 2.6241e-12 and 8.8484e-12 for rchemo, compared with 1.3323e-15 and 4.7184e-16 for n4m.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_kernel_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L215). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`KernelPLS(*, n_components=2, kernel='rbf', gamma=0, coef0=1, degree=3, gram_centering='double', solver='simpls', scale_y=False, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4645).

```python
from n4m.roles import KernelPLS

model = KernelPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kernel(n_components = 2L, kernel = "rbf", gamma = 0.0, coef0 = 1.0, degree = 3L, gram_centering = "double", solver = "simpls", scale_y = FALSE, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1341).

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

**JavaScript / WASM (source-verified):** [`KernelPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5025).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — rchemo::dkplsr (R, established-package): nlv=n_components. krbf for RBF, kpol(degree=1, gamma=1, coef0=0) for linear, kpol for polynomial, ktanh for sigmoid. Match gamma, coef0 and degree where applicable. 22/24 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.17241e-11 and relative 2.06507e-10. The saturated seed-91 sigmoid k=2/k=3 cells exceed the strict budget (ratios 1.07 and 1.48) through cancellation of the separately formed intercept, which depends on the reference's floating-point evaluation order. Independent 50- and 80-digit PLS2 deflation confirms all Methods predictions within budget and two rchemo disagreements.. The native and published calls use the same calibration matrix.

- **Secondary** — fastpls.PLS(method='kernelpls') (Python) · `equivalent-on-domain` · registered comparison: RBF and polynomial kernels, scaling=none, native double-centered Gram SIMPLS, matching gamma, degree and offset.

- **Parity evidence** — The original campaign measured 22/24 direct agreements. After the sigmoid centering correction, both remaining cases pass MF6. On seed 91 with two and three sigmoid components, rchemo 0.1-4 is less accurate than n4m. Maximum absolute errors against the 50- and 80-digit PLS2 control are 2.6241e-12 and 8.8484e-12 for rchemo, compared with 1.3323e-15 and 4.7184e-16 for n4m. `benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)