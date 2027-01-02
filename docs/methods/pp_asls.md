# `pp_asls` — Asymmetric least-squares baseline correction (AsLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_asls_*`

## Description

Estimate and subtract a smooth background while downweighting likely positive peaks.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `lam` | `double` | `1000000.0` | Smoothing penalty. Must be greater than zero. |
| `p` | `double` | `0.01` | Weight above the baseline. Must be strictly between 0 and 1. Other channels receive `1 - p`. |
| `max_iter` | `int` | `50` | Caps the number of baseline reweighting or clipping steps. Minimum `0`. |
| `tol` | `double` | `0.001` | Relative L2 change in the reweighted least-squares weights used to stop iteration. Minimum `0.0`. |

## API and bindings

**C ABI:** [`n4m_transform_asls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L28) · [`n4m_transform_asls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L31) · [`n4m_transform_asls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AsLS(*, lam=1000000, p=0.01, max_iter=50, tol=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5965).

```python
from n4m.roles import AsLS

model = AsLS()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_asls(lam = 1000000.0, p = 0.01, max_iter = 50L, tol = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1577).

```r
library(n4m)
spec <- n4m_asls()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.baselines.asls');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`AsLS.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6415).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AsLS();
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
let id = "preprocessing.baselines.asls";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

- Eilers, P. H. C. & Boelens, H. F. M. (2005). Baseline correction with asymmetric least squares smoothing. Technical report, Leiden University Medical Centre.
- Eilers, P. H. C. (2003). A Perfect Smoother. Analytical Chemistry 75(14), 3631–3636. https://doi.org/10.1021/ac034173t

### Mathematical principle

AsLS alternates minimization of $\sum_j w_j(y_j-z_j)^2+\lambda\|D^2z\|^2$ with $w_j=p$ for positive residuals and $w_j=1-p$ otherwise, starting from $w=1$. Each solve is a pentadiagonal system, and iteration stops when the relative L2 change of the weights is below `tol` or after `max_iter + 1` solves. The corrected spectrum is $y-z$, so narrow peaks are preserved while background curvature is suppressed.

### Appropriate uses

Baseline correction for Raman/NIR-like traces when the sign of analyte peaks is known and a controllable smoothness/asymmetry trade-off is wanted.

### Limits and validation

Tune both `lam` and `p`. Broad peaks can enter the baseline.

### Implementation

Each row starts with unit weights. The fit returns the input minus the last estimated baseline.

### Sources and provenance

https://doi.org/10.1021/ac034173t; https://pypi.org/project/pybaselines/; https://CRAN.R-project.org/package=baseline; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/asls.c

### Agreement at large smoothing penalties

A strong smoothing penalty amplifies rounding when the penalised system is solved directly. Methods centres each spectrum and refines the solution. On 120-channel spectra with penalties from 100 to 1,000,000 and a baseline of up to 60,000, its result agreed with a 40-digit solution to 1e-12. pybaselines 1.2.1 differed by 2e-12 to 3e-9 for a baseline near 1, and by 1e-7 to 5e-5 for a baseline near 60,000. The comparison tolerance is scaled to the penalty as described in the [Protocol](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties). The R baseline 1.3-7 reference is equivalent for penalties up to 100.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)