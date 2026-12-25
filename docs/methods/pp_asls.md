# `pp_asls` — Asymmetric least-squares baseline correction (AsLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_asls_*`

## Description

Asymmetric Least Squares (Eilers & Boelens 2005).

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `lam` | `double` | `1000000.0` | Strength of second-difference smoothing of the baseline. Minimum `0.0`. |
| `p` | `double` | `0.01` | Weight for a channel above the baseline, with the complementary weight used at or below it. Minimum `0.0`. Maximum `1.0`. |
| `max_iter` | `int` | `50` | Caps the number of baseline reweighting or clipping steps. Minimum `0`. |
| `tol` | `double` | `0.001` | Relative L2 change in the reweighted least-squares weights used to stop iteration. Minimum `0.0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_asls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L28) · [`n4m_transform_asls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L31) · [`n4m_transform_asls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L32). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`AsLS(*, lam=1000000, p=0.01, max_iter=50, tol=0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5611).

```python
from n4m.roles import AsLS

model = AsLS()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_asls(lam = 1000000.0, p = 0.01, max_iter = 50L, tol = 0.001)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1515).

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

**JavaScript / WASM (source-verified):** [`AsLS.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6105).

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

Both $\lambda$ and $p$ require tuning; broad peaks may enter the baseline and the binary residual weighting can converge slowly near ambiguous points. For large $\lambda$ the penalty system is ill-conditioned (condition number up to 2e8 for the Whittaker systems measured), so independent double-precision solvers agree with each other only to about 1e-10 (see the primary reference below), not to the 1e-12 budget used for well-conditioned operations.

### Implementation

`n4m.transform.baseline.AsLS` wraps `n4m_transform_asls_*`; the Whittaker system and weight updates live in `preprocessing/baselines/asls.c`. Primary reference: Python `pybaselines.Baseline.asls` (pybaselines 1.2.1, D. Erb, established package), with the same weights, second-difference penalty and relative weight-change stop; `lam`, `p`, `max_iter` and `tol` map one-to-one. Inside the budget (atol 1e-12 + rtol 1e-10) for lam up to 100 (worst ratio 0.38 on the three campaign scenarios); at the campaign setting lam 5e4 the max abs difference is 4.3e-10, 8.6e-11 and 1.6e-10 (ratios 54, 68 and 20). An exact-arithmetic replay (60 digits) of one row's weight trajectory puts the native 2.3e-10, pybaselines 2.9e-10 and R `baseline::als` 1.3e-10 from the exact solution, so no independent double-precision solver meets the budget at that penalty. Secondary reference: R `baseline::baseline(method = 'als')` (baseline 1.3-7, K. H. Liland), `equivalent-on-domain` (lam up to 100). Parity tests: `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`, `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_whittaker_baselines_at_the_campaign_penalty_are_limited_by_conditioning` and `benchmarks/cross_binding/tests/test_published_references_baselines.py::test_asls_matches_baseline_als_at_a_well_conditioned_penalty`.

The ABI-2 implementation is the `n4m_transform_asls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1021/ac034173t; https://pypi.org/project/pybaselines/; https://CRAN.R-project.org/package=baseline; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/asls.c

### Agreement at large smoothing penalties

Large smoothing penalties make AsLS sensitive to floating-point rounding. At a penalty of 50,000, the largest differences from pybaselines 1.2.1 ranged from 8.6e-11 to 4.3e-10 across the test spectra. The comparison tolerance is scaled to the penalty as described in the [Protocol](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties). The R baseline 1.3-7 reference is equivalent for penalties up to 100.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)