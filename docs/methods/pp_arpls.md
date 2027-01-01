# `pp_arpls` — Asymmetrically reweighted penalized least squares (arPLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_arpls_*`

## Description

Estimate a smooth baseline by downweighting positive spectral peaks using the negative residuals as a noise reference.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `lam` | `double` | `100000.0` | Smoothing penalty. Must be greater than zero. |
| `max_iter` | `int` | `50` | Maximum number of reweighting steps after the first fit. Minimum `1`. |
| `tol` | `double` | `0.001` | Relative L2 change in the current and updated baseline weights used to stop iteration. Minimum `0.0`. |

## API and bindings

**C ABI:** [`n4m_transform_arpls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L69) · [`n4m_transform_arpls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L72) · [`n4m_transform_arpls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L73). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`ArPLS(*, lam=100000, max_iter=50, tol=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5872).

```python
from n4m.roles import ArPLS

model = ArPLS()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_arpls(lam = 100000.0, max_iter = 50L, tol = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1551).

```r
library(n4m)
spec <- n4m_arpls()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.arpls');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`ArPLS.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6308).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.ArPLS();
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
let id = "preprocessing.baselines.arpls";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

- Baek, S.-J., Park, A., Ahn, Y.-J. & Choo, J. (2015). Baseline correction using asymmetrically reweighted penalized least squares smoothing. The Analyst 140(1), 250–257. https://doi.org/10.1039/C4AN01061B

### Mathematical principle

arPLS alternates a Whittaker smoothness solve $(W+\lambda D^2{}^{T}D^2)z=Wy$ with a logistic update of the weights from the statistics of the negative residuals $d=y-z$: with $m$ and $s$ their mean and sample standard deviation, $w_i=1/(1+\exp(2(d_i-(2s-m))/s))$. Positive peak residuals are progressively downweighted without a fixed asymmetry parameter. Iteration stops when the relative L2 change of the weights is below `tol`, when fewer than two residuals are negative, or after `max_iter + 1` solves.

### Appropriate uses

Automatic baseline removal for spectra with positive peaks and slowly varying backgrounds, especially when a fixed AsLS asymmetry is hard to choose.

### Limits and validation

Negative residuals should represent baseline noise. Broad bands and negative peaks can bias the fit.

### Implementation

The first fit uses unit weights. The algorithm stops early if fewer than two residuals are negative.

### Sources and provenance

https://doi.org/10.1039/C4AN01061B; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/arpls.c

### Agreement at large smoothing penalties

Large smoothing penalties make arPLS sensitive to floating-point rounding. At a penalty of 7,000, the largest differences from pybaselines 1.2.1 ranged from 1.3e-12 to 6.0e-12 across the test spectra. The comparison tolerance is scaled to the penalty as described in the [Protocol](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties).


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)