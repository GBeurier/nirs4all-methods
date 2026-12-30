# `di_pls` — Domain-Invariant PLS (di-PLS)

_Group_: **Calibration transfer** · _Registry tolerance_: `1e-10`
 · _Parity reference_: **published reference, recorded draws** (diPLSlib.models.DIPLS)

## Description

Domain-invariant PLS

> **Registry note** — diPLSlib DIPLS with one target in a list and target_domain=1 for target-mean rescaling.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `di_lambda` | `double` | `1.0` | Domain-invariance penalty weight balancing covariance alignment vs response fit. Minimum `0.0`. |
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

Let $C_s,C_t$ be covariance matrices of the separately centred source and target predictors. For eigendecomposition $C_s-C_t=U\operatorname{diag}(d)U^\top$, penalize a direction $w$ using $w^\top U\operatorname{diag}(|d|)U^\top w$. This penalizes discrepancy in either direction.

### Appropriate uses

Transfer a PLS calibration to a new spectral domain using unlabeled target-domain spectra.

Use when source labels are available but the target cohort is unlabeled. Include only eligible target spectra inside each training fold when estimating the adaptation.

### Limits and validation

Seeds 341, 343 and 344 pass with maximum absolute error 4.45e-15. Seed 344 has a mirrored
target with exact zero sum. On seed 342 only the package obtains a rounded zero after the
first update. The 50- and 80-digit paper controls agree with Methods within 1.34e-15 and
differ from diPLSlib by up to 0.0016311.

### Implementation

The n4m fit uses the source response and a separate predictor block `X_target` to estimate
target-domain centring and the covariance penalty. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

diPLSlib 2.5.0 uses `centering=True`, `rescale="Target"`, `A=n_components` and
`l=di_lambda`, with the source predictors also passed as `xs` and one unlabeled target
array as `xt`. Its target-array branch skips deflation when the residual block sums to zero,
even with nonzero target scores. Use `preset=diplslib_2_5` for this rounding-sensitive guard.

For the default algorithm, the live registry passes the same block as `xt=[X_target]`
with `target_domain=1`. The list path deflates the target at every component and uses
its mean at prediction. In the 32 × 96 reflectance case (seed 24571), the array path
can skip the second deflation when the residual sum rounds to zero.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

## Qualification

Primary reference: diPLSlib.models.DIPLS 2.5.0.
Centered, unscaled PLS1 with one unlabeled target array and rescale='Target'. A=n_components and l=di_lambda. The preset diplslib_2_5 requires a nonzero sum of the target residual before deflation.

[Package source or manual](https://di-pls.readthedocs.io/en/latest/_modules/diPLSlib/models.html)

Centered, unscaled PLS1 with one unlabeled target array and rescale='Target'. A=n_components and l=di_lambda. The preset diplslib_2_5 skips deflation when the sum of the target residual is zero. This guard can depend on rounding. Tested with scikit-learn 1.7.2 and NumPy 2.4.6.
Held-out predictions.

Compare all seeds, including both guard probes 342 and 344. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_di_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L286). Use the linked public header for the exact signature, configuration, and result handles.

The scikit-learn-compatible `n4m.roles.DIPLS` estimator accepts `fit(X_source, y_source, X_target=X_target)` and predicts fresh spectra from native input-space coefficients. The unlabeled target cohort contributes to training and must be chosen within each validation fold; it is not stored in the fitted estimator. Cross-language retraining therefore still requires the original target cohort.

**Python (source-verified):** [`DIPLS(*, n_components=2, di_lambda=1, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5569).

```python
from n4m.roles import DIPLS

model = DIPLS()
model.fit(X_train, y_train, X_target=X_target)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Use unlabelled target-domain calibration spectra in X_target. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_di_pls(n_components = 2L, di_lambda = 1.0, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1503).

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

**JavaScript / WASM (source-verified):** [`DIPLS.fit(X_train, y_train, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6026).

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

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — diPLSlib.models.DIPLS (Python, authors-code): Seeds 341, 343 and 344 pass. The mirrored target of seed 344 has exact zero sum. Seed 342 yields a rounded zero in diPLSlib only. Its disagreement is measured against an independent 50- and 80-digit deflation control.. The native and published calls use the same calibration matrix.

- **Parity evidence** — Compare all seeds, including both guard probes 342 and 344. Elementwise atol 1e-12 + rtol 1e-10. `benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)