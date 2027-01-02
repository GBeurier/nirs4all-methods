# `pp_epo` — External parameter orthogonalization (EPO)

_Group_: **Feature extraction** · _C ABI_: `n4m_domain_adaptation_epo_*`

## Description

Remove spectral directions associated with a measured nuisance factor before calibration.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `scale` | `bool` | `true` | Apply the projection about the calibration column mean instead of the origin. There is no variance scaling. |
| `n_components` | `int` | `1` | Regression requires 1. In design mode leave this at 1 because the rank is automatic. In groups mode choose the number of resolved directions to remove. Minimum `1`. |
| `differences` | `enum` | `"regression"` | Regression uses one measured variable. Groups uses repeated measurements. Design projects out the resolved row space of the joint least-squares coefficients of X on the external design supplied through y. The design is centered when scale is true. Values are `regression`, `groups`, `design`. |

## API and bindings

**C ABI:** [`n4m_domain_adaptation_epo_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L32) · [`n4m_domain_adaptation_epo_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L33) · [`n4m_domain_adaptation_epo_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L34) · [`n4m_domain_adaptation_epo_fit_differences`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L55) · [`n4m_domain_adaptation_epo_fit_groups`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L50) · [`n4m_domain_adaptation_epo_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L45) · [`n4m_domain_adaptation_epo_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L48) · [`n4m_domain_adaptation_epo_n_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L59) · [`n4m_domain_adaptation_epo_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L37) · [`n4m_domain_adaptation_epo_transform_with_d`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

In regression mode, pass a nuisance variable such as temperature as the second argument. Passing the property to predict would remove its spectral signal. In one test, this reduced the R² of a regression on four principal components from 0.98 to 0.00.

**Python (source-verified):** [`EPO(*, scale=True, n_components=1, differences='regression')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6495).

```python
from n4m.roles import EPO

model = EPO()
model.fit(X_train, external_parameter)
transformed = model.transform(X_new)
```

Use one sample per row. Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_epo(scale = TRUE, n_components = 1L, differences = "regression")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1679).

```r
library(n4m)
spec <- n4m_epo()
fit <- n4m_estimator_fit(spec, X_train, y = external_parameter)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.orthogonalization.epo');
model = n4m.RolePipeline({step});
model.fit(X_train, external_parameter);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal.

**JavaScript / WASM (source-verified):** [`EPO.fit(X_train, external_parameter)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6998).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.EPO();
let transformed;
try {
  model.fit(X_train, external_parameter);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.orthogonalization.epo";
let inputs = FitInputs::new(x).y(external_parameter);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

For background on temperature correction, see Roger, Chauchard & Bellon-Maurel (2003), *EPO–PLS external parameter orthogonalisation of PLS application to temperature-independent measurement of sugar content of intact fruits*, Chemometrics and Intelligent Laboratory Systems 66(2), 191–204, https://doi.org/10.1016/S0169-7439(03)00051-0.

### Mathematical principle

Regression mode removes the direction obtained by regressing the spectra on one measured nuisance variable. Groups mode removes leading directions of within-sample differences from repeated measurements. Design mode removes all resolved directions of the joint regression of the spectra on several external variables. If the columns of $V$ are orthonormal nuisance directions estimated from calibration differences or nuisance regression, apply $(X-m)(I-VV^\top)+m$. Here $m$ is the calibration column mean when `scale` is enabled and zero otherwise.

### Appropriate uses

Removing measured instrument, temperature, moisture, or batch variation before a calibration is fitted.

### Limits and validation

The nuisance experiment must span unwanted variation without confounding analyte signal. Removing too many components deletes predictive information; EPO is stateful and must be fit within validation folds.

### Implementation

Estimate the projection on the training spectra. Apply it to new rows without supplying new nuisance measurements.

### Sources and provenance

https://doi.org/10.1016/S0169-7439(03)00051-0; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/epo.c

## Qualification

Comparison with [chemotools.projection.ExternalParameterOrthogonalization 0.0.0+c7a53094c3](https://chemotools.org/methods/generated/chemotools.projection.ExternalParameterOrthogonalization.html).

The comparison used repeated observations with group identifiers and centring enabled. It did not cover regression or design mode.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)