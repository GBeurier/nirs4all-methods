# `weighted_pls` — Sample-weighted PLS

_Group_: **Robust / weighted** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference, recorded draws** (ikpls.sklearn.PLS)

## Description

Sample-weighted PLS (sqrt(w)-prescaled NIPALS)

> **Registry note** — sklearn PLSRegression on the sqrt(w)-prescaled centered data is mathematically equivalent to weighted PLS. Both sides default to NIPALS, matching to ~1e-12. SIMPLS is still available as an opt-in via ``cfg.solver = pls4all.Solver.SIMPLS``.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | Standardize y columns to unit variance before fitting. |
| `ddof` | `int` | `1` | Subtract this many degrees of freedom from the positive-weight count when estimating variance. Minimum `0`. |
| `uncentered_scale` | `enum` | `"origin"` | When scaling without centering, measure spread around zero or around the weighted mean. Values are `origin`, `weighted_mean`. |
| `preset` | `enum` | `"none"` | ikpls measures uncentered spread about the weighted mean. Values are `none`, `ikpls`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `ikpls` | ikpls 6.3.0 sklearn.PLS algorithm 1 | `uncentered_scale=weighted_mean` | — |

## Explanations

### Bibliographic source

Martens, H. & Næs, T. (1989). *Multivariate Calibration*. Wiley. §4.5 'Weighted regression for non-i.i.d. errors'. Verified primary catalogue: [https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282](https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282).

### Mathematical principle

Weighted PLS applies nonnegative row weights when estimating centres and the latent regression. This changes each observation's contribution while retaining one global linear coefficient matrix.

### Appropriate uses

Calibration with known nonnegative sample reliabilities, frequency weights, or deliberate regime reweighting.

### Limits and validation

Weights change the estimand and require substantive justification; zero or extreme weights reduce effective sample size.

### Implementation

The centring and scaling flags control weighted preprocessing of X and Y. The fit multiplies the preprocessed rows by the square roots of their weights and fits PLS without re-centring. It exports a replayable affine coefficient matrix in the original coordinates.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: ikpls.sklearn.PLS 6.3.0.
Resolved one- and two-response weighted calibrations. Nonnegative weights with positive total and enough positive rows for the scaling degrees of freedom.

[Package source or manual](https://pypi.org/project/ikpls/6.3.0/)

preset=ikpls; algorithm=1; matched n_components, center_x, center_y, scale_x, scale_y and ddof. 18/18 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 8.79297e-14 and relative 9.32231e-12.

Two 50 × 14 designs with unequal weights, one to three components and scaled profiles with zero-weight rows.
Held-out predictions for centered and uncentered regressions.

18/18 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 8.79297e-14 and relative 9.32231e-12.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_weighted_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L83). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WeightedPLS(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=True, ddof=1, uncentered_scale='origin', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4949).

```python
from n4m.roles import WeightedPLS

model = WeightedPLS()
model.fit(X_train, y_train, sample_weight=sample_weight)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Supply one positive weight per calibration sample. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_weighted_pls(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, ddof = 1L, uncentered_scale = "origin", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1387).

```r
library(n4m)
spec <- n4m_weighted_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train, sample_weight = weights)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Supply a positive weight for each training sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.regularized.weighted_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train, struct('sample_weight', weights));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Supply a positive weight for each training sample.

**JavaScript / WASM (source-verified):** [`WeightedPLS.fit(X_train, y_train, { sampleWeight: sample_weight })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5378).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.WeightedPLS();
let predictions;
try {
  model.fit(X_train, y_train, { sampleWeight: sample_weight });
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Supply one positive weight per calibration sample. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.regularized.weighted_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`weighted_pls(X, y, *, sample_weights=None, n_components: int = 2, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8751). Import it with `from n4m.estimators.regression.robust import weighted_pls`. It has the parameters of this signature and not those of the table.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **Primary** — ikpls.sklearn.PLS (Python, established-package): preset=ikpls; algorithm=1; matched n_components, center_x, center_y, scale_x, scale_y and ddof. 18/18 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 8.79297e-14 and relative 9.32231e-12.. The native and published calls use the same calibration matrix.

- **Parity evidence** — 18/18 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 8.79297e-14 and relative 9.32231e-12. `benchmarks/cross_binding/tests/test_s17a_published.py:test_published_profile`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)