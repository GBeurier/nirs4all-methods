# `pp_airpls` — Adaptive iteratively reweighted penalized least squares (airPLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_airpls_*`

## Description

airPLS as the authors' airPLS.m (Zhang, Chen and Liang 2010).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `lam` | `double` | `1000000.0` | Strength of the Whittaker difference penalty. Minimum `0.0`. |
| `max_iter` | `int` | `50` | Maximum number of solves minus one. Minimum `1`. |
| `tol` | `double` | `0.001` | Tolerance on negative-residual mass relative to the input L1 norm. Minimum `0.0`. |
| `edge_fraction` | `double` | `0.1` | Fraction of channels at each end eligible for endpoint anchoring. Minimum `0.0`. Maximum `0.5`. |
| `edge_weight` | `double` | `0.05` | Fixed weight for eligible nonnegative residuals near the endpoints. Minimum `0.0`. |
| `endpoint_mode` | `enum` | `"edge_window"` | Use a fixed edge window by default or adaptive weights at the two endpoints as in the authors' R code. Values are `edge_window`, `adaptive_endpoints`. |
| `difference_order` | `int` | `2` | Difference penalty order, two by default or one for the R listing. Minimum `1`. Maximum `2`. |
| `preset` | `enum` | `"none"` | The authors_r preset sets adaptive endpoints and defaults to order one. The authors_m preset uses direct subtraction and the Cholesky pivot rule. Values are `none`, `authors_m`, `authors_r`. |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `authors_m` | Authors' airPLS.m 3.0.0, residual subtraction and chol acceptance | `residual_mode=subtraction`, `solve_policy=cholesky_pivots` | — |
| `authors_r` | Authors’ airPLS.R 3.0.0 (Zhang 2010) | `endpoint_mode=adaptive_endpoints` | `difference_order=1` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_airpls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L49) · [`n4m_transform_airpls_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L54) · [`n4m_transform_airpls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L58) · [`n4m_transform_airpls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L59). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AirPLS(*, lam=1000000, max_iter=50, tol=0.001, edge_fraction=0.1, edge_weight=0.05, endpoint_mode='edge_window', difference_order=2, preset='none')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5541).

```python
from n4m.roles import AirPLS

model = AirPLS()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_airpls(lam = 1000000.0, max_iter = 50L, tol = 0.001, edge_fraction = 0.1, edge_weight = 0.05, endpoint_mode = "edge_window", difference_order = 2L, preset = "none")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1503).

```r
library(n4m)
spec <- n4m_airpls()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.airpls');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`AirPLS.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6038).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AirPLS();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.baselines.airpls";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

- Zhang, Z.-M., Chen, S. & Liang, Y.-Z. (2010). Baseline correction using adaptive iteratively reweighted penalized least squares. Analyst 135(5), 1138-1146. https://doi.org/10.1039/B922045C

### Mathematical principle

As the authors' airPLS.m: for a spectrum $y$ of $n$ points, start from unit weights and solve at most `max_iter` + 1 Whittaker problems $(W+\lambda D_2^\top D_2)z=Wy$ with a second-order difference penalty. After solve $j$, with $d=y-z$ and $s=|\sum_{d_i<0} d_i|$, stop when $s<\mathrm{tol}\,\|y\|_1$; otherwise the next weights are 0 where $d_i\ge 0$, `edge_weight` on the first $\lceil n\,\mathrm{edge\_fraction}\rceil$ and the last channels from $\lfloor n-n\,\mathrm{edge\_fraction}\rfloor$ (1-based) where $d_i\ge 0$, and $\exp(j|d_i|/s)$ where $d_i<0$. The output is $y-z$.

### Appropriate uses

Removal of smooth fluorescence or background drift when peaks are expected to lie mainly above the baseline.

### Limits and validation

The defaults `edge_fraction` = 0.1 and `edge_weight` = 0.05 are the authors' edge weights (wep, p), which keep the baseline anchored at both ends; `edge_fraction` = `edge_weight` = 0 is Eq. 9 of the paper (as corrected by the authors) and the rule of pybaselines. Without edge weights a single negative residual leaves one positive weight and a singular system: such rows are refused (`N4M_ERR_NUMERICAL_FAILURE`), never returned from a rounding-determined solve. The result depends strongly on $\lambda$ and on stopping; on rows that do not converge the reweighting path is chaotic (the weights reach $e^{j}$), so solvers that differ only by rounding end on different baselines. Broad, dense or negative bands can be mistaken for baseline. Methods releases before 1.7.0 used the pybaselines rule (no edge weights, weight exponent capped at 50, early exit with fewer than two negative residuals).

### Implementation

`n4m.transform.baseline.AirPLS` and the generic role use `n4m_transform_airpls_create_v2` (`n4m_transform_airpls_create` applies the default edge weights); the loop is in `cpp/src/core/preprocessing/baselines/airpls.c`. Primary reference: the authors' airPLS.m (2011-03-30) under GNU Octave 10.3, order 2, itermax = `max_iter` + 1, wep = `edge_fraction`, p = `edge_weight`. The weight update uses the penalty product divided by positive weights to avoid cancellation. At lambda 4000, rounding the residual at a heavily weighted channel changes later weights. On 15 late rows native follows the 80-digit replay within 4.825e-09. Octave differs by 0.117 to 2.08 on 14 normal-tall rows and by 2.98e-12 on heavy-square row 5. The native results meet the Whittaker budget against the high-precision replay. Without edge weights both native and the control refuse nine singular rows. Secondaries: pybaselines 1.2.1 `airpls` (equivalent on the paper-rule option, within 1e-10 on smooth spectra) and the authors' R airPLS 3.0.0. Set `preset='authors_r'` for weights exp(j max(d⁻)/s) at both endpoints. For order two set `endpoint_mode=adaptive_endpoints` explicitly. Map `max_iter=itermax-1` and match the smoothing penalty. Six cells match at order 1 and lam 10 or order 2 and lam 1. A separate tall order-2 case at lam 10 exceeds the budget by a factor of 2.97. The [numerical stopping study](../parity/airpls_stopping.md) documents the pybaselines stopping divergence.

The ABI-2 implementation is the `n4m_transform_airpls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1039/B922045C; https://github.com/zmzhang/airPLS; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/airpls.c

### Agreement at large smoothing penalties

Large smoothing penalties make airPLS sensitive to floating-point rounding. At a penalty of 4,000, the largest differences in the earlier tests that used a scaled tolerance with pybaselines 1.2.1 ranged from 2.6e-12 to 3.8e-11. The authors' airPLS.m returns no final weights. Estimate the final condition number with a binary64 replay for rows stopping within 11 solves. For later rows use the final weights from an 80-digit replay, since rounding in the residual can alter the trajectory. See the [Protocol](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties).


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)