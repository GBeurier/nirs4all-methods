# `pp_iasls` — Improved asymmetric least-squares baseline correction (IAsLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_iasls_*`

## Description

Estimate a smooth background while discouraging rapid changes in the residual.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `lam` | `double` | `1000000.0` | Smoothing penalty. Must be greater than zero. |
| `p` | `double` | `0.01` | Weight above the baseline. Must be strictly between 0 and 1. Other channels receive `1 - p`. |
| `lam_1` | `double` | `0.0001` | Penalty on first differences of the residual. Must be greater than zero. |
| `polyorder` | `int` | `2` | Degree of the initial polynomial on channel positions mapped to $[-1,1]$. Minimum `0`. |
| `diff_order` | `int` | `2` | Order of the baseline difference penalty. Only 2 is supported. |
| `max_iter` | `int` | `50` | Maximum number of reweighting steps after the first fit. Minimum `1`. |
| `tol` | `double` | `0.001` | Relative L2 weight-change threshold for iterative baseline fitting. Minimum `0.0`. |

## API and bindings

**C ABI:** [`n4m_transform_iasls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L170) · [`n4m_transform_iasls_create_ex`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L174) · [`n4m_transform_iasls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L180) · [`n4m_transform_iasls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L181). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IAsLS(*, lam=1000000, p=0.01, lam_1=0.0001, polyorder=2, diff_order=2, max_iter=50, tol=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6213).

```python
from n4m.roles import IAsLS

model = IAsLS()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_iasls(lam = 1000000.0, p = 0.01, lam_1 = 0.0001, polyorder = 2L, diff_order = 2L, max_iter = 50L, tol = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1623).

```r
library(n4m)
spec <- n4m_iasls()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.iasls');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`IAsLS.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6646).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IAsLS();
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
let id = "preprocessing.baselines.iasls";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

- He, S., Zhang, W., Liu, L., Huang, Y., He, J., Xie, W., Wu, P. & Du, C. (2014). Baseline correction for Raman spectra using an improved asymmetric least squares method. Analytical Methods 6(12), 4402–4407. https://doi.org/10.1039/C4AY00068D

### Mathematical principle

IAsLS minimizes $\sum_i w_i^2(y_i-z_i)^2+\lambda\|D_2z\|^2+\lambda_1\|D_1(y-z)\|^2$, which adds a first-difference fidelity term controlled by `lam_1` to AsLS. The initial weights come from a polynomial fit of order `polyorder` ($w=p$ above it, $1-p$ below); each iteration solves $(\mathrm{diag}(w^2)+\lambda D_2^TD_2+\lambda_1D_1^TD_1)z=w^2y+\lambda_1D_1^TD_1y$, resets $w=p$ where $y>z$ and $1-p$ otherwise, and stops when the relative L2 change of the weights is below `tol` or after `max_iter + 1` solves. Only the second-difference order (`diff_order=2`) is implemented.

### Appropriate uses

Baseline correction when ordinary AsLS leaves peak-dependent distortion and a derivative-aware smoothness term is useful.

### Limits and validation

The initial polynomial and both penalties influence the fit. Large penalties can amplify rounding errors.

### Implementation

The initial polynomial uses channel positions scaled to $[-1,1]$. For comparison with pybaselines 1.2.1, keep `polyorder=2`.

### Sources and provenance

https://doi.org/10.1039/C4AY00068D; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/iasls.c

### Agreement at large smoothing penalties

Large smoothing penalties make IAsLS sensitive to floating-point rounding. At a penalty of 5,000, the largest differences from pybaselines 1.2.1 ranged from 2.3e-10 to 4.7e-9 across the test spectra. The comparison tolerance is scaled to the penalty as described in the [Protocol](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties).


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)