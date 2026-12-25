# `o2pls` — O2-PLS (two-way orthogonal)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`

## Description

O2PLS — bi-directional OPLS (Trygg & Wold 2003)

> **Registry note** — `OmicsPLS::o2m` (OmicsPLS 2.1.0, R 4.3.3) is the independent qualification reference for the joint-SVD prediction profile in both execution modes. The NumPy calculation listed under registry parity references serves as an analytical control.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_predictive` | `int` | `2` | Number of joint (predictive) components shared by X and Y in O2-PLS. Minimum `1`. |
| `n_x_orthogonal` | `int` | `1` | Number of X-orthogonal components (Y-irrelevant structure in X). Minimum `0`. |
| `n_y_orthogonal` | `int` | `1` | Number of Y-orthogonal components (X-irrelevant structure in Y). Minimum `0`. |

## Explanations

### Bibliographic source

Trygg, J. & Wold, S. (2003). *O2-PLS, a two-block (X–Y) latent variable regression (LVR) method with an integral OSC filter*. Journal of Chemometrics 17(1), 53–64. DOI [10.1002/cem.775](https://doi.org/10.1002/cem.775). Implemented formulation and reference package: Bouhaddani, S. el, Uh, H.-W., Jongbloed, G., Hayward, C., Klarić, L., Kiełbasa, S. M. & Houwing-Duistermaat, J. (2018). *Integrating omics datasets with the OmicsPLS package*. BMC Bioinformatics 19, 371. DOI [10.1186/s12859-018-2371-3](https://doi.org/10.1186/s12859-018-2371-3). Both records were checked against the Crossref entry of their DOI.

### Mathematical principle

The generic role fits the joint-SVD formulation of O2PLS used by the R package OmicsPLS, not the NIPALS peel-and-fit recipe of the original article. It works on the blocks as given: nothing is centred or scaled (the stored means are zero), so centre and scale them beforehand when the model assumes it. For $n$ rows, $\mathbf X$ with $p$ columns, $\mathbf Y$ with $q$ columns, $k$ joint components and $n_x$, $n_y$ orthogonal components: (1) when an orthogonal count is nonzero, the SVD of $\mathbf Y^\top\mathbf X$ gives the leading $k+\max(n_x,n_y)$ weight vectors $\mathbf W$ (in $\mathbf X$) and $\mathbf C$ (in $\mathbf Y$); (2) the $n_x$ X-orthogonal weights $\mathbf W_\perp$ are the leading left singular vectors of the covariance between the part of $\mathbf X$ outside the span of $\mathbf W$ and the scores $\mathbf X\mathbf W$, computed in the orthogonal complement of $\mathbf W$ from a Householder QR basis; their scores $\mathbf X\mathbf W_\perp$ are regressed back on $\mathbf X$ to give the loadings $\mathbf P_\perp$ and $\mathbf X$ is replaced by $\mathbf X-\mathbf X\mathbf W_\perp\mathbf P_\perp^\top$; $\mathbf Y$ is filtered in the same way with $n_y$ components; (3) the SVD of the filtered $\mathbf Y^\top\mathbf X$ gives the final $k$ weight pairs $\mathbf W$, $\mathbf C$, the scores $\mathbf T=\mathbf X\mathbf W$ and $\mathbf U=\mathbf Y\mathbf C$, and the inner regression $\mathbf B_T$ of $\mathbf U$ on $\mathbf T$, solved from the SVD of $\mathbf T$. Prediction of Y uses the X side only, $\hat{\mathbf y}=\mathbf x\,(\mathbf I-\mathbf W_\perp\mathbf P_\perp^\top)\,\mathbf W\mathbf B_T\mathbf C^\top$, stored as one $p\times q$ coefficient matrix.

### Appropriate uses

Two-block integration that separates joint predictive covariance from block-specific structured variation.

### Limits and validation

Choose joint and orthogonal ranks within the resolved singular subspaces. The joint-SVD profile checks the requested dimensions and uses a relative singular-value cutoff of machine epsilon times the matrix dimension and largest singular value. The blocks are used as given: the fit neither centres nor scales them. The native refuses an orthogonal count above min(c - s, s), where s is the joint count plus the larger orthogonal count and c the column count of the block; the comparison runs record that `OmicsPLS::o2m` accepts such configurations, so agreement with OmicsPLS is established only inside the native domain.

Reference implementations and parity. The primary is R `OmicsPLS::o2m` 2.1.0 (R 4.3.3; established package), called with `stripped = TRUE` on the uncentred blocks and `predict(XorY = "X")`. Five configurations with 24 X columns, 40 calibration rows and 15 held-out rows, Y with 2, 3, 4, 6 and 6 columns and (joint, X-orthogonal, Y-orthogonal) counts (1,0,0), (1,1,1), (2,1,1), (2,2,2) and (2,1,2), are all within atol 1e-12 + rtol 1e-10 (max abs 6.5e-13, max rel 3.0e-11). OmicsPLS forms its orthogonal residual by subtraction, which can lose precision near the predictive subspace, whereas the native works in the orthogonal complement. The secondary is the NumPy `numpy_reference.O2PLS` (equivalent; the previous primary reference). Registry qualification compares held-out predictions on identical tall Gaussian and wide Student-t fixtures with one or two joint components in the direct and R SDK modes; the R SDK controller passes the full calibration response matrix to `OmicsPLS::o2m`, and the [R qualification driver](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/qualification_drivers/omicspls_reference.R) runs either path on the recorded arrays. Reproduce the cells with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.o2pls`. Package citation: Bouhaddani et al. (2018), DOI [10.1186/s12859-018-2371-3](https://doi.org/10.1186/s12859-018-2371-3), checked against Crossref; [OmicsPLS on CRAN](https://cloud.r-project.org/web/packages/OmicsPLS/index.html).

### Implementation

`n4m_estimators_o2pls_fit` (`fit_o2pls` in `cpp/src/core/multiblock_extensions.cpp`; Python role `n4m.roles.O2PLS`). Parameters: `n_predictive` (default 2, at least 1), `n_x_orthogonal` (default 1) and `n_y_orthogonal` (default 1). The generic estimator role selects the SVD solver, which is the joint-SVD profile described above; `N4M_SOLVER_NIPALS` in the direct C API runs the older centred peel-and-fit algorithm, the only path that fills the per-component fields `w_predictive`, `c_predictive`, `w_x_orthogonal`, `c_y_orthogonal` and `b_predictive`. The joint-SVD fit requires $k\le\min(n,p,q)$ and, when an orthogonal count is nonzero, $k+\max(n_x,n_y)\le\min(p,q)$ and each orthogonal count at most the smaller of $k+\max(n_x,n_y)$ and the block width minus $k+\max(n_x,n_y)$. A rank-deficient SVD or score regression returns a numerical-failure status; the rank test uses a relative singular-value cutoff of machine epsilon times the matrix dimension and the largest singular value. Existing serialized affine estimators replay their saved coefficients. The result holds the $p\times q$ coefficients, zero `x_mean` and `y_mean`, in-sample predictions and the RMSE.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_o2pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L30). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`O2PLS(*, n_predictive=2, n_x_orthogonal=1, n_y_orthogonal=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4303).

```python
from n4m.roles import O2PLS

model = O2PLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Use a multivariate response block y_train with at least three columns. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_o2pls(n_predictive = 2L, n_x_orthogonal = 1L, n_y_orthogonal = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1281).

```r
library(n4m)
spec <- n4m_o2pls()
fit <- n4m_estimator_fit(spec, X_train, y = Y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Use at least three columns in the paired second block.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.multiblock.o2pls');
model = n4m.RolePipeline({step});
model.fit(X_train, Y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Use at least three columns in the paired second block.

**JavaScript / WASM (source-verified):** [`O2PLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4673).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.O2PLS();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Use a multivariate response block y_train with at least three columns. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.multiblock.o2pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. Use two matched blocks x and y, each with at least three independent columns. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · python) — `numpy` 1.26.4 · strict (rmse_rel ≤ 1e-10) — Complete singular bases define the orthogonal complements. The reference uses NumPy SVD and least squares on uncentered blocks.

- 📐 **`ref.r_omicspls`** (R · r) — `OmicsPLS` 2.1.0 · diagnostic comparison — R `OmicsPLS::o2m` (Bouhaddani 2018), joint-SVD O2PLS. Explicit residual subtraction can lose precision when a block lies close to its predictive subspace.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)