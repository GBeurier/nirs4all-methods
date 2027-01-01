# `pp_beads` — Baseline estimation and denoising with sparsity (BEADS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_beads_*`

## Description

Remove a slowly varying background from spectra with sparse positive peaks.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `lam_0` | `double` | `100.0` | Penalty on peak amplitude, in intensity units. Must be greater than zero. |
| `lam_1` | `double` | `0.5` | Penalty on first differences, in intensity units. Must be greater than zero. |
| `lam_2` | `double` | `0.5` | Penalty on second differences, in intensity units. Must be greater than zero. |
| `max_iter` | `int` | `50` | Last update index, counted from zero. With zero tolerance the solver performs max_iter + 1 updates. Minimum `1`. |
| `tol` | `double` | `0.001` | Relative change in the BEADS objective used to stop iteration. Zero disables early stopping. Minimum `0.0`. |

## API and bindings

**C ABI:** [`n4m_transform_beads_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L196) · [`n4m_transform_beads_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L200) · [`n4m_transform_beads_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L201). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`BEADS(*, lam_0=100, lam_1=0.5, lam_2=0.5, max_iter=50, tol=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5919).

```python
from n4m.roles import BEADS

model = BEADS()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_beads(lam_0 = 100.0, lam_1 = 0.5, lam_2 = 0.5, max_iter = 50L, tol = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1563).

```r
library(n4m)
spec <- n4m_beads()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.beads');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`BEADS.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6375).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.BEADS();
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
let id = "preprocessing.baselines.beads";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Ning, X., Selesnick, I. W. and Duval, L. (2014). Chromatogram baseline estimation and
denoising using sparsity (BEADS). Chemometrics and Intelligent Laboratory Systems 139,
156–167. [DOI](https://doi.org/10.1016/j.chemolab.2014.09.014).

### Mathematical principle

Subtract a parabola through the two endpoints. Fit a sparse peak signal using a first-order high-pass filter with a cutoff of 0.005 cycles per channel and asymmetry 6.

Let $y_c$ be the input after subtracting the endpoint parabola, $H$ the high-pass filter and $x$ the fitted sparse peak signal. Fit $x$ using the high-pass residual and penalties on its amplitude and first and second differences. Stop when the relative change in the objective falls below tolerance. Return $x+H(y_c-x)$, so high-frequency residual detail is retained.

### Appropriate uses

Remove a slowly varying background from spectra with sparse positive peaks.

Use for background removal under isolated peaks. High-frequency noise remains in the output.

### Limits and validation

The penalties depend on the intensity unit. For absorbances near 1, `lam_0=100` can suppress the peak estimate almost completely. The output then resembles a linear high-pass filter and can show negative lobes. On simulated peaks of this size, `lam_0=0.01` reduced the distortion.

### Implementation

The BEADS transformer fits each trace independently and returns the baseline-corrected
signal. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c).

Each update solves a banded least-squares problem by QR. See the [solver sensitivity study](../parity/beads_solver_sensitivity.md).

### Sources and provenance

https://doi.org/10.1016/j.chemolab.2014.09.014; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c

## Qualification

Comparison with [pybaselines.Baseline.beads (baseline) 1.2.1](https://pybaselines.readthedocs.io/en/latest/generated/api/pybaselines.Baseline.beads.html).

The comparison used `lam_0=0.15`, `lam_1=lam_2=0.5` and 30 updates. The largest absolute difference on the uniform test data was 0.00132, outside the stated tolerance.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)