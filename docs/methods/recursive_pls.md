# `recursive_pls` — Recursive (moving-window) PLS

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Recursive (moving-window) PLS

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `window_size` | `int` (required) | `—` | Number of most recent labelled rows retained in the hard-window refit. Minimum `2`. |
| `scale_x` | `bool` | `true` | Divide each centered predictor by its calibration sample standard deviation. |
| `scale_y` | `bool` | `true` | Divide each centered response by its calibration sample standard deviation. |

## Explanations

### Bibliographic source

Helland, K., Berntsen, H. E., Borgen, O. S. & Martens, H. (1992). *Recursive algorithm for partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 14(1--3), 129--137. DOI [10.1016/0169-7439(92)80098-O](https://doi.org/10.1016/0169-7439(92)80098-O).

### Mathematical principle

Process-analytical instruments produce streams of spectra under drifting conditions (changing humidity, instrument warm-up, fouling). Recursive PLS maintains a fitted model that **adapts as new samples arrive** by re-fitting on a sliding window of the most recent $w$ samples.

At time step $t$, the model is fit on $\{(\mathbf{x}_{t-w+1}, y_{t-w+1}), \ldots, (\mathbf{x}_t, y_t)\}$ and applied to incoming $\mathbf{x}_{t+1}$. Computational cost is $O(wpk)$ per step. The window width $w$ controls a stability/adaptability trade-off: short windows track drift aggressively but are noisier; long windows are stable but lag.

More sophisticated recursive variants (Qin 1998) use exponential forgetting factors instead of a hard window. pls4all's variant uses the hard-window form for deterministic parity with R `pls` rolling refits.

### Appropriate uses

Updating a linear calibration as new observations arrive.

### Limits and validation

The chronological procedure refits SIMPLS on the preceding fixed-size window for each prediction. The estimator retains the fit from the final calibration window. For the R pls 2.8-5 batch SIMPLS secondary, use the full calibration size as `window_size` and disable `scale_x` and `scale_y`. The two held-out cells agree to 5.33e-13 absolute. Shorter windows use earlier observations differently and change predictions.

### Implementation

`n4m_estimators_recursive_pls_run` (returns predictions only — no global coefficient export, since the model changes per step). The Python sklearn wrapper is an in-sample-only estimator.

### Sources and provenance

Current implementation: [cpp/src/core/recursive_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/recursive_pls.cpp).

## Qualification

No published implementation verified. Searched scikit-learn PLSRegression, R pls::plsr and the literature on Qin’s recursive PLS. Batch calls compare the fit on a presliced final window without exercising the ordered update schedule.

- Secondary: pls::plsr(method='simpls', scale=FALSE) on the final window 2.8.5 (`equivalent-on-domain`). Partial output: the fit/predict estimator with scale_x=scale_y=false and one response. Predictions equal the stock fit on the last window_size calibration rows. The chronological per-row C procedure is outside.

The final window recovers a known affine calibration independently of the dropped prefix.
The complete analytic invariant of the fixture.

Compare to the stated analytic result within the tolerance asserted by the witness.
`bindings/python/tests/test_s17a_analytic_witnesses.py:test_recursive_pls_uses_only_the_final_window`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_recursive_pls_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L51). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RecursivePLS(*, n_components=2, window_size=None, scale_x=True, scale_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5409).

```python
from n4m.roles import RecursivePLS

model = RecursivePLS(window_size=20)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_recursive(n_components = 2L, window_size = NULL, scale_x = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1467).

```r
library(n4m)
spec <- n4m_recursive(window_size = 20)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.specialized.recursive');
step.params = struct('window_size', 20);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`RecursivePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5840).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.RecursivePLS({ window_size: 20 });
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
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "models.specialized.recursive";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("window_size", 20)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
let transformed = model.transform(&ctx, x_new)?;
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