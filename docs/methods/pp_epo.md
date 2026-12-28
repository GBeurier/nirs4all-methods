# `pp_epo` — External parameter orthogonalization (EPO)

_Group_: **Feature extraction** · _C ABI_: `n4m_domain_adaptation_epo_*`

## Description

External Parameter Orthogonalisation (Roger et al. 2003).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `scale` | `bool` | `true` | Apply the projection about the calibration column mean instead of the origin. There is no variance scaling. |
| `n_components` | `int` | `1` | Number of latent components extracted (k). Minimum `1`. |
| `differences` | `enum` | `"regression"` | Regression uses one measured variable. Groups uses repeated measurements. Design projects out the resolved row space of the joint least-squares coefficients of X on the external design supplied through y. The design is centered when scale is true. Values are `regression`, `groups`, `design`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_domain_adaptation_epo_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L32) · [`n4m_domain_adaptation_epo_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L33) · [`n4m_domain_adaptation_epo_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L34) · [`n4m_domain_adaptation_epo_fit_differences`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L55) · [`n4m_domain_adaptation_epo_fit_groups`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L50) · [`n4m_domain_adaptation_epo_inverse_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L45) · [`n4m_domain_adaptation_epo_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L48) · [`n4m_domain_adaptation_epo_n_components`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L59) · [`n4m_domain_adaptation_epo_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L37) · [`n4m_domain_adaptation_epo_transform_with_d`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/domain_adaptation.h#L40). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`EPO(*, scale=True, n_components=1, differences='regression')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6381).

```python
from n4m.roles import EPO

model = EPO()
model.fit(X_train, y_train)
transformed = model.transform(X_new)
```

Use one sample per row. Use the measured nuisance variable as y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_epo(scale = TRUE, n_components = 1L, differences = "regression")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1659).

```r
library(n4m)
spec <- n4m_epo()
fit <- n4m_estimator_fit(spec, X_train, y = external_parameter)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Supply the measured nuisance variable for each training sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.orthogonalization.epo');
model = n4m.RolePipeline({step});
model.fit(X_train, external_parameter);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Supply the measured nuisance variable for each training sample.

**JavaScript / WASM (source-verified):** [`EPO.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6908).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.EPO();
let transformed;
try {
  model.fit(X_train, y_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Use the measured nuisance variable as y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.orthogonalization.epo";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use the measured nuisance variable as y. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Roger, Chauchard & Bellon-Maurel (2003), *EPO–PLS external parameter orthogonalisation of PLS application to temperature-independent measurement of sugar content of intact fruits*, Chemometrics and Intelligent Laboratory Systems 66(2), 191–204, https://doi.org/10.1016/S0169-7439(03)00051-0.

### Mathematical principle

EPO estimates the leading right singular vectors $P$ of a nuisance difference matrix $D$ and applies $(X-m)(I-PP^T)+m$. Here $m$ is the calibration mean when `scale` is enabled and zero otherwise. Groups mode forms $D$ by subtracting each sample's group mean from its repeated spectra. Regression mode estimates a single direction from the regression of X on a measured external parameter.

### Appropriate uses

Removing measured instrument, temperature, moisture, or batch variation before a calibration is fitted.

### Limits and validation

The nuisance experiment must span unwanted variation without confounding analyte signal. Removing too many components deletes predictive information; EPO is stateful and must be fit within validation folds.

### Implementation

The generic role accepts `differences='groups'` with group codes and optional `y`. Regression mode requires `y` and takes the measured values from `external_parameter` when supplied or a univariate `y` otherwise. The Python handle also accepts an explicit difference matrix. New rows use the fitted projection, including when a regression transform receives `external_parameter`. Paper-derived analytic witness: `bindings/python/tests/test_epo_roger.py`.

The ABI-2 implementation is the `n4m_domain_adaptation_epo_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/S0169-7439(03)00051-0; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/epo.c

## Qualification

Primary reference: chemotools.projection.ExternalParameterOrthogonalization 0.0.0+c7a53094c3.
Grouped repeated observations with scale=True and a separated nuisance subspace. Uncentered projection and parameter-regression mode use native qualification.

[Package source or manual](https://chemotools.org/methods/generated/chemotools.projection.ExternalParameterOrthogonalization.html)

The same calibration array is passed as X and X_external with sample_ids=groups; chemotools owns grouping, fit and projection.

Two seeded 48 × 30 designs with 12 groups and four repeats, one to three removed components.
Complete held-out array.

Elementwise atol 1e-12 + rtol 1e-10. Six of six pass; maximum absolute 4.41869e-14 and relative 5.70555e-12.
`benchmarks/cross_binding/tests/test_s20b_published.py:test_grouped_epo`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)