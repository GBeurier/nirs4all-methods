# `o2pls` — O2-PLS (two-way orthogonal)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Resolve joint and block-specific sources of variation in two sets of spectral measurements.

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

Form the cross-product $X^\top Y$ from the supplied blocks, with no automatic centering or scaling in the joint-SVD profile. Its leading singular directions describe joint variation. Estimate the block-specific orthogonal components from the residual variation outside the shared score spaces.

### Appropriate uses

Resolve joint and block-specific sources of variation in two sets of spectral measurements.

Use two paired blocks when both contain variation unrelated to the other. The fit uses both blocks as supplied. Centre and scale them beforehand if required.

### Limits and validation

The default counts require at least four columns in each block. With $k$ joint components and $n_x,n_y$ orthogonal components, X needs at least $k+\max(n_x,n_y)+n_x$ columns and Y needs $k+\max(n_x,n_y)+n_y$. Check that the retained directions have sufficient rank.

### Implementation

The fit stores the combined linear map from X to Y.

The comparison with R OmicsPLS 2.1.0 uses `o2m` on identically prepared blocks.

### Sources and provenance

Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

## Qualification

Comparison with [OmicsPLS::o2m](https://doi.org/10.1186/s12859-018-2371-3).


### API and bindings

**C ABI:** [`n4m_estimators_o2pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/multiblock.h#L30). Use the linked public header for the exact signature, configuration, and result handles.

The default component counts require at least four columns in each block.

**Python (source-verified):** [`O2PLS(*, n_predictive=2, n_x_orthogonal=1, n_y_orthogonal=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4549).

```python
from n4m.roles import O2PLS

model = O2PLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. The default fit needs at least four columns in each block. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_o2pls(n_predictive = 2L, n_x_orthogonal = 1L, n_y_orthogonal = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1331).

```r
library(n4m)
spec <- n4m_o2pls()
fit <- n4m_estimator_fit(spec, X_train, y = Y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. The default fit needs at least four columns in each block.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.multiblock.o2pls');
model = n4m.RolePipeline({step});
model.fit(X_train, Y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. The default fit needs at least four columns in each block.

**JavaScript / WASM (source-verified):** [`O2PLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4883).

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

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The default fit needs at least four columns in each block. Keep the same columns for new samples in X_new.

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

Represent matrices with n4m::MatrixRef. Use two matched blocks x and y, each with at least four columns for the default fit. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)