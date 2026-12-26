# `opls` — Orthogonal PLS (OPLS)

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`

## Description

Orthogonal PLS (Trygg & Wold 2002)

> **Registry note** — Bioconductor `ropls::opls` is the external OPLS reference; convergence and orthogonal-component conventions may differ.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Total count of predictive and orthogonal components. Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | Standardize y columns to unit variance before fitting. |
| `pls_components` | `int` | `1` | Number of predictive components within the total count. The other components are used for orthogonal filtering. Minimum `1`. |

## Explanations

### Bibliographic source

Trygg, J. & Wold, S. (2002). *Orthogonal projections to latent structures (O-PLS)*. Journal of Chemometrics 16(3), 119--128. DOI [10.1002/cem.695](https://doi.org/10.1002/cem.695).

### Mathematical principle

OPLS rotates the standard PLS latent space so that a single direction captures all $\mathbf{Y}$-correlated variation while the remaining components capture $\mathbf{Y}$-orthogonal structural variation in $\mathbf{X}$. The resulting decomposition $\mathbf{X} = \mathbf{t}_p\mathbf{p}_p^{\top} + \mathbf{T}_o\mathbf{P}_o^{\top} + \mathbf{E}$ separates the **predictive component** $\mathbf{t}_p$ from the orthogonal block $\mathbf{T}_o$, which absorbs spectroscopic baselines, scatter and other nuisance factors that confound interpretation of the predictive loading.

Numerically OPLS proceeds by NIPALS-deflating $\mathbf{X}$ against directions orthogonal to $\mathbf{X}^{\top}\mathbf{y}$ before each new predictive component is extracted. Predictions are identical to those of a one-component PLS on the orthogonal-corrected $\mathbf{X}$; the value is in **the interpretation of the loadings**, not in better predictions per se.

OPLS shines in metabolomics and process spectroscopy where the spectra carry strong systematic but non-predictive variation; in those settings the single-vector predictive loading is far easier to relate to biology / chemistry than a multi-component PLS loading matrix.

### Appropriate uses

Separating X variation correlated with Y from orthogonal spectral variation for interpretation and linear prediction.

### Limits and validation

Orthogonal filtering is supervised and must be fitted inside each validation fold; it does not make the final predictor nonlinear.

### Implementation

`Algorithm.OPLS`, `Solver.NIPALS` and `Deflation.ORTHOGONAL`. Primary: R `ropls::opls` 1.34.0 for one response, one predictive and one orthogonal component. Centered-only and autoscaled profiles pass on held-out predictions, with max absolute 9.4e-15 at atol 1e-12 + rtol 1e-10.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_model_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/n4m.h#L437). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`OPLS(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=True, pls_components=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4788).

```python
from n4m.roles import OPLS

model = OPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_opls(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, pls_components = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1359).

```r
library(n4m)
spec <- n4m_opls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.opls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`OPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5148).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.OPLS();
let predictions, transformed;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
  transformed = model.transform(X_new);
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
let id = "models.pls.opls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_ropls`** (R · r) — `ropls` 1.34.0 · strict (rmse_rel ≤ 1e-08) — Bioconductor `ropls::opls` — OPLS reference. Permutations and plotting are disabled in benchmark timing; ropls still requires crossvalI >= 1 for a finite Q2 path.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)