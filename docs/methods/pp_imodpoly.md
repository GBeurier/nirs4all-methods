# `pp_imodpoly` — Improved modified-polynomial baseline correction (IModPoly)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_imodpoly_*`

## Description

Estimate and subtract a smooth fluorescence background beneath noisy positive peaks.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `polyorder` | `int` | `2` | Highest degree of the polynomial used to describe the spectral background. Minimum `0`. |
| `max_iter` | `int` | `250` | Maximum iterations for iterative solvers. Minimum `1`. |
| `tol` | `double` | `0.05` | Relative residual-standard-deviation change used to stop fitting. Minimum `0.0`. |
| `mask_initial_peaks` | `bool` | `true` | Exclude channels above the initial fitted polynomial plus one residual standard deviation from later fits. |
| `deviation_points` | `enum` | `"retained"` | Channels used to estimate residual spread after the first fit. All-channel deviation still fits only the retained channels when masking is enabled. Values are `retained`, `all`. |

## API and bindings

**C ABI:** [`n4m_transform_imodpoly_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L111) · [`n4m_transform_imodpoly_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L121) · [`n4m_transform_imodpoly_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L126) · [`n4m_transform_imodpoly_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L127). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IModPoly(*, polyorder=2, max_iter=250, tol=0.05, mask_initial_peaks=True, deviation_points='retained')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6156).

```python
from n4m.roles import IModPoly

model = IModPoly()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_imodpoly(polyorder = 2L, max_iter = 250L, tol = 0.05, mask_initial_peaks = TRUE, deviation_points = "retained")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1609).

```r
library(n4m)
spec <- n4m_imodpoly()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.imodpoly');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`IModPoly.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6618).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IModPoly();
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
let id = "preprocessing.baselines.imodpoly";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003. It improves the modified polynomial fit (see ModPoly: Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518; Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009).

### Mathematical principle

Scale channel positions to $[-1,1]$. Fit a low-order least-squares polynomial, identify initial peaks by the residual spread and, by default, omit those peak locations from subsequent polynomial fits. Iteratively clip the working spectrum against the fit plus its residual standard deviation.

### Appropriate uses

Automatic subtraction of smooth fluorescence backgrounds under positive Raman-like bands, including noisy spectra.

### Limits and validation

Masking must leave at least `polyorder + 1` channels. Broad peaks can bias the polynomial.

### Implementation

To use the deviation and stopping settings of pybaselines 1.2.1, set `deviation_points="all"` and `tol=0.001`. By default, the deviation uses retained channels after masking and the tolerance is 0.05.

### Sources and provenance

https://doi.org/10.1366/000370207782597003; https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/imodpoly.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)