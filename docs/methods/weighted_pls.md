# `weighted_pls` — Sample-weighted PLS

_Group_: **Robust / weighted** · _Registry tolerance_: `1e-08`
 · _Parity reference_: **published reference** (ikpls.sklearn.PLS)

## Description

Calibrate spectra while giving each training observation a declared relative influence.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract the weighted mean of each predictor. |
| `scale_x` | `bool` | `true` | Divide each predictor by its weighted standard deviation using the positive-weight count. |
| `center_y` | `bool` | `true` | Subtract the weighted mean of each response. |
| `scale_y` | `bool` | `true` | Divide each response by its weighted standard deviation using the positive-weight count. |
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

Dayal, B. S. & MacGregor, J. F. (1997). Improved PLS algorithms. Journal of Chemometrics 11(1), 73–85. https://doi.org/10.1002/(SICI)1099-128X(199701)11:1%3C73::AID-CEM435%3E3.0.CO;2-%23

### Mathematical principle

Weighted PLS applies nonnegative row weights when estimating centres and the latent regression. This changes each observation's contribution while retaining one global linear coefficient matrix.

For each predictor or response $x$, let $m$ count the rows of positive weight. Compute $\bar x_w=\sum_i w_ix_i/\sum_iw_i$ and $s_w=\sqrt{\frac{m}{m-d}\sum_iw_i(x_i-\bar x_w)^2/\sum_iw_i}$, with $d$ equal to `ddof` (default 1). Scaling requires $m>d$. Multiply each processed row of both blocks by $\sqrt{w_i}$ before fitting without further centring.

### Appropriate uses

Calibrate spectra while giving each training observation a declared relative influence.

Calibration with known nonnegative sample reliabilities, frequency weights, or deliberate regime reweighting.

Weights change the estimand and require substantive justification; zero or extreme weights reduce effective sample size.

### Limits and validation

Weights must be finite and nonnegative. At least one row must have positive weight. Test the chosen weights on held-out rows.

### Implementation

With centring disabled the default scale is measured about zero. The ikpls 6.3.0 preset measures spread about the weighted mean. The coefficient matrix, offsets and scales give a replayable linear predictor.

Compare with ikpls 6.3.0 on one or two responses. Row weights must be nonnegative and have positive total weight. Scaling requires at least two rows of positive weight.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [ikpls.sklearn.PLS 6.3.0](https://pypi.org/project/ikpls/6.3.0/).


### API and bindings

**C ABI:** [`n4m_estimators_weighted_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L83). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`WeightedPLS(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=True, ddof=1, uncentered_scale='origin', preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5225).

```python
from n4m.roles import WeightedPLS

model = WeightedPLS()
model.fit(X_train, y_train, sample_weight=sample_weight)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Supply one positive weight per calibration sample. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_weighted_pls(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, ddof = 1L, uncentered_scale = "origin", preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1431).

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

**JavaScript / WASM (source-verified):** [`WeightedPLS.fit(X_train, y_train, { sampleWeight: sample_weight })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5610).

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

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)