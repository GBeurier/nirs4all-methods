# `gpr_pls` — Gaussian Process on PLS scores

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

GPR-on-PLS — RBF Gaussian Process on PLS scores (§47)

> **Registry note** — Independent sklearn PLS1 scores with unit-L2 columns, then RBF GP.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `length_scale` | `double` | `1.0` | Distance in PLS score space governing how rapidly the Gaussian kernel decays. Minimum `0.0`. |
| `noise_level` | `double` | `0.001` | Positive amount added to the kernel diagonal. Minimum `0.0`. |

## Explanations

### Bibliographic source

Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §6.4 (Gaussian Processes). — combined with a preliminary PLS dimensionality reduction for spectroscopy. Verified primary link: [https://link.springer.com/book/9780387310732](https://link.springer.com/book/9780387310732).

### Mathematical principle

The method first obtains PLS scores and performs Gaussian-process regression in that reduced space with a unit-amplitude kernel, caller-supplied length scale, and caller-supplied diagonal noise level. Posterior means follow the usual kernel solve for those fixed hyperparameters.

### Appropriate uses

Gaussian-process regression on a low-dimensional PLS representation when smooth nonlinear residual structure is expected.

### Limits and validation

length_scale and noise_level are fixed inputs, amplitude is one, and no marginal-likelihood optimizer is run; seed is currently unused.

### Implementation

No marginal-likelihood search or L-BFGS hyperparameter optimization is run. The seed is currently unused, so the documented fit is deterministic for fixed inputs and parameters.

### Sources and provenance

Current implementation: [cpp/src/core/gpr_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/gpr_pls.cpp).

## Qualification

The primary reference uses sklearn PLSRegression + GaussianProcessRegressor (composed stock primitives).

Antisymmetric centered targets on symmetric rank-one predictors give the target mean at the origin.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_gpr_pls_origin_predicts_the_response_mean_for_odd_targets`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_gpr_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L311). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GPRPLS(*, n_components=2, length_scale=1, noise_level=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5295).

```python
from n4m.roles import GPRPLS

model = GPRPLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_gpr_pls(n_components = 2L, length_scale = 1.0, noise_level = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1449).

```r
library(n4m)
spec <- n4m_gpr_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.gpr_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`GPRPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5717).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.GPRPLS();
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
let id = "models.specialized.gpr_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)