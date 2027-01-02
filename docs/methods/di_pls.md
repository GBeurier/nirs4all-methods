# `di_pls` — Domain-Invariant PLS (di-PLS)

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference** (diPLSlib.models.DIPLS)

## Description

Transfer a PLS calibration to a new spectral domain using unlabeled target-domain spectra.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `di_lambda` | `double` | `1.0` | Penalty for a covariance difference. Its effect depends on predictor and response units. Tune it by validation after choosing units. Minimum `0.0`. |
| `preset` | `enum` | `"none"` | The diplslib_2_5 preset selects the sum guard. Values are `none`, `diplslib_2_5`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `diplslib_2_5` | diPLSlib 2.5.0 DIPLS with a single target matrix | `target_deflation=nonzero_sum` | — |

## Explanations

### Bibliographic source

Nikzad-Langerodi, R., Zellinger, W., Lughofer, E. & Saminger-Platz, S. (2018). *Domain-Invariant Partial Least Squares Regression*. Analytical Chemistry 90(11), 6693–6701. [DOI 10.1021/acs.analchem.8b00498](https://doi.org/10.1021/acs.analchem.8b00498).

### Mathematical principle

Centre source and target predictors separately. Penalize directions that carry unequal covariance across the two domains using the absolute eigenvalues of their covariance difference. After each component, deflate each domain using its own scores and loadings. Use the target predictor mean when predicting in the target domain.

For source and target residual matrices $X_s,X_t$, compute $C_s=X_s^\top X_s/n_s$ and $C_t=X_t^\top X_t/n_t$. Write $C_s-C_t=U\operatorname{diag}(d)U^\top$. For the current single response residual $y$, normalize $w\propto(I+\lambda U\operatorname{diag}(|d|)U^\top/(y^\top y))^{-1}X_s^\top y$ to unit length.

### Appropriate uses

Transfer a PLS calibration to a new spectral domain using unlabeled target-domain spectra.

Use when source labels are available but the target cohort is unlabeled. Include only eligible target spectra inside each training fold when estimating the adaptation.

### Limits and validation

For a target domain with zero residual sum, check whether the scores are nonzero. The two deflation rules can give different predictions in this case.

### Implementation

The n4m fit uses the source response and a separate predictor block `X_target` to estimate
target-domain centring and the covariance penalty. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

diPLSlib 2.5.0 uses `centering=True`, `rescale="Target"`, `A=n_components` and
`l=di_lambda`, with the source predictors also passed as `xs` and one unlabeled target
array as `xt`. Its target-array branch skips deflation when the residual block sums to zero,
even with nonzero target scores. Use `preset=diplslib_2_5` for this rounding-sensitive guard. To reproduce the default, pass `xt=[X_target]` and `target_domain=1`. The list form deflates the target at every component.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

## Qualification

Comparison with [diPLSlib.models.DIPLS 2.5.0](https://di-pls.readthedocs.io/en/latest/_modules/diPLSlib/models.html).


### API and bindings

**C ABI:** [`n4m_domain_adaptation_di_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L286). Use the linked public header for the exact signature, configuration, and result handles.

The scikit-learn-compatible `n4m.roles.DIPLS` estimator accepts `fit(X_source, y_source, X_target=X_target)` and predicts fresh spectra from native input-space coefficients. The unlabeled target cohort contributes to training and must be chosen within each validation fold; it is not stored in the fitted estimator. Cross-language retraining therefore still requires the original target cohort.

**Python (source-verified):** [`DIPLS(*, n_components=2, di_lambda=1, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5768).

```python
from n4m.roles import DIPLS

model = DIPLS()
model.fit(X_train, y_train, X_target=X_target)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Use unlabelled target-domain calibration spectra in X_target. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_di_pls(n_components = 2L, di_lambda = 1.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1531).

```r
library(n4m)
spec <- n4m_di_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train, X_target = X_target)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Use unlabelled target-domain calibration spectra in X_target.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.transfer.di_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train, struct('X_target', X_target));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Use unlabelled target-domain calibration spectra in X_target.

**JavaScript / WASM (source-verified):** [`DIPLS.fit(X_train, y_train, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6179).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.DIPLS();
let predictions;
try {
  model.fit(X_train, y_train, { XTarget: X_target });
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Use unlabelled target-domain calibration spectra in X_target. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.transfer.di_pls";
let inputs = FitInputs::new(x).y(y).x_target(x_target);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Supply the second matrix as x_target. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)