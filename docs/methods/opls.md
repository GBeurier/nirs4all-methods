# `opls` — Orthogonal PLS (OPLS)

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Separate response-predictive and response-orthogonal variation in a supervised spectral calibration.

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

With predictive rank $r$, extract $k-r$ orthogonal components and then $r$ regression components from the filtered X. At each orthogonal step, estimate a predictive weight on the current X, remove its direction from the X loading, and use the resulting orthogonal direction to deflate the block. With one response, the predictive weight is proportional to $X^\top y$. With multiple responses, use the leading left singular direction of $X^\top Y$ and regress all response columns on the predictive scores.

For the default predictive rank one and total component count $k$, decompose the model-space predictor matrix as $X=t_p p_p^\top+T_oP_o^\top+E$, where $T_o$ contains $k-1$ orthogonal scores and $t_p$ is the single retained predictive score. In the multiresponse fit that score represents the leading cross-covariance direction after filtering, while other directions may also carry response-associated variation.

### Appropriate uses

Separate response-predictive and response-orthogonal variation in a supervised spectral calibration.

Separating X variation correlated with Y from orthogonal spectral variation for interpretation and linear prediction.

Orthogonal filtering is supervised and must be fitted inside each validation fold; it does not make the final predictor nonlinear.

### Limits and validation

With one response and one predictive component, OPLS rotates the latent space for interpretation. Its predictions match PLS with the same total component count and preprocessing. The fit fails if the requested components exceed the available rank. Check the rank in each training fold.

### Implementation

The comparison with R ropls 1.34.0 uses one response, one predictive component and one orthogonal component. Both centred and autoscaled fits are compared on held-out spectra.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [R ropls::opls with one predictive and one orthogonal component](https://doi.org/10.1002/cem.695).


### API and bindings

**C ABI:** [`n4m_model_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/n4m.h#L437). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`OPLS(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=True, pls_components=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4852).

```python
from n4m.roles import OPLS

model = OPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_opls(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, pls_components = 1L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1371).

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

**JavaScript / WASM (source-verified):** [`OPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5190).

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

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)