# `pls_glm` — PLS generalized linear regression

_Group_: **Classification & GLM** · _Registry tolerance_: `1e-06`

## Description

PLS-GLM (§5) — softmax/Poisson IRLS on PLS scores

> **Registry note** — Related R plsRglm; native PLS score extraction and GLM conventions are explicit.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `family` | `enum` | `"gaussian"` | Selects the response distribution and its identity, log or logit link. Values are `gaussian`, `poisson`, `binomial`. |
| `max_iter` | `int` | `25` | Maximum number of IRLS updates. Minimum `1`. |
| `tol` | `double` | `1e-08` | Tolerance on relative change in the GLM deviance between IRLS iterations. Minimum `0.0`. |

## Explanations

### Bibliographic source

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17--46. DOI [10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

### Mathematical principle

Component $k$ weights column $j$ by the coefficient of the deflated $\mathbf X_j$ in the GLM of $y$ on $(1,\mathbf t_1,\dots,\mathbf t_{k-1},\mathbf X_j)$; the normalized weights give the score $\mathbf t_k$ and $\mathbf X$ is deflated on it. A final GLM of $y$ on $(1,\mathbf T)$ with the identity, log or logit link is folded back to the input scale through $\mathbf W(\mathbf P^\top\mathbf W)^{-1}$.

### Appropriate uses

Generalized linear regression of continuous (Gaussian), count (Poisson) or proportion (binomial) responses on many collinear spectral predictors.

### Limits and validation

Weights come from one GLM fit per column and component, so the Poisson and binomial fits cost p IRLS solves per component; X is not scaled (plsRglm scaleX = FALSE), and separable binomial data make the logit coefficients diverge.

### Implementation

One model per response column, as plsRglm with scaleX = FALSE: Gaussian weights use the closed-form partial regression, Poisson and binomial weights and the final score model use IRLS as R stats::glm.fit runs it (start, at most `max_iter` steps, stop when the relative deviance change is below `tol`; defaults 25 and 1e-8, the glm.control defaults). Predictions are the mean response $g^{-1}(\mathbf X\mathbf B+b_0)$.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_glm_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L361). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSGLM(*, n_components=2, family='gaussian', max_iter=25, tol=1e-08)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4237).

```python
from n4m.roles import PLSGLM

model = PLSGLM()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_glm(n_components = 2L, family = "gaussian", max_iter = 25L, tol = 1e-08)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1263).

```r
library(n4m)
spec <- n4m_pls_glm()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.heads.pls_glm');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`PLSGLM.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4579).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSGLM();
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
let id = "models.heads.pls_glm";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_plsrglm`** (R · r) — `plsRglm` 1.7.0 · strict (rmse_rel ≤ 1e-06) — R `plsRglm::plsRglm` (Bastien, Vinzi & Tenenhaus 2005) with the `pls-glm-gaussian` / `pls-glm-poisson` family. The native n4m kernel implements the same algorithm (ABI 2.13).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)