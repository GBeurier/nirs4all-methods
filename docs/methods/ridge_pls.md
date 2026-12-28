# `ridge_pls` — Ridge-augmented PLS

_Group_: **Regularised** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Ridge-augmented PLS

> **Registry note** — sklearn PLSRegression on the (X augmented with sqrt(λ)·I, Y augmented with zeros) is the standard data-augmentation trick for L2-penalized PLS. pls4all now defaults to NIPALS on the augmented matrix to match the reference bit-for-bit; SIMPLS on the same augmented matrix introduces a different FP reduction order and diverges by ~1e-3 on small sizes.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `ridge_lambda` | `double` | `0.1` | Strength of the squared coefficient penalty, introduced by augmenting the calibrated design before fitting PLS. Minimum `0.0`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | Standardize y columns to unit variance before fitting. |

## Explanations

### Bibliographic source

Hoerl, A. E. & Kennard, R. W. (1970). *Ridge regression: biased estimation for nonorthogonal problems*. Technometrics 12(1), 55–67. — combined with PLS via Tikhonov regularisation of the inner regression. Verified primary link: [https://doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634).

### Mathematical principle

The method augments the configured training design with $\sqrt{\lambda}\mathbf I_p$ rows in X and matching zero rows in Y, then fits PLS to that augmented problem. Consequently the penalty can alter the latent directions as well as shrink the final regression coefficients.

### Appropriate uses

Stabilizing latent calibration when the predictor cross-product is ill-conditioned.

### Limits and validation

The ridge penalty is applied by augmenting X and Y before PLS, so it changes latent directions as well as coefficient shrinkage.

### Implementation

The fit honours the requested centring and scaling for X and Y and the selected PLS solver. It fits the augmented matrices without re-centring and maps coefficients back to the original units.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

No published implementation verified. Searched scikit-learn PLSRegression, plsgenomics rpls and dual.spls. The augmented design, zero-augmented target and rank-truncated SIMPLS fit form this method.

- Secondary: pls::plsr(method='simpls', scale=FALSE) 2.8.5 (`equivalent-on-domain`). Parameter subdomain ridge_lambda=0, center_x=center_y=true, scale_x=scale_y=false, one response: predictions equal stock centred unscaled SIMPLS (the zero augmentation rows leave X'X and X'y unchanged). The ridge augmentation itself (ridge_lambda>0) is outside.

A centered rank-one design yields slope xᵀy/(xᵀx + λ).
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_ridge_pls_rank_one_shrinks_the_slope`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_ridge_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L115). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RidgePLS(*, n_components=2, ridge_lambda=0.1, center_x=True, scale_x=True, center_y=True, scale_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5096).

```python
from n4m.roles import RidgePLS

model = RidgePLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge_pls(n_components = 2L, ridge_lambda = 0.1, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1419).

```r
library(n4m)
spec <- n4m_ridge_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.regularized.ridge_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`RidgePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5501).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RidgePLS();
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
let id = "models.regularized.ridge_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`ridge_pls(X, y, *, ridge_lambda: float = 0.1, n_components: int = 2, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8828). Import it with `from n4m.estimators.regression.regularized import ridge_pls`. It has the parameters of this signature and not those of the table.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)