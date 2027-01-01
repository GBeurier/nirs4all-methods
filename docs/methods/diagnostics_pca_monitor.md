# `pca_monitor` — n4m.stats.pca_monitor

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.pca_monitor` · _Catalog id_: `diagnostics.pca_monitor`

## API surface

**C ABI:** [`n4m_stats_pca_monitor`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L754). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PCAMonitor(*, max_components=5, n_folds=5, alpha=0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3053).

```python
from n4m.roles import PCAMonitor

result = PCAMonitor().run(X, X_target=X_target)
```

Use one sample per row. Use calibration spectra in X and new spectra in X_target.

**R (source-verified):** [`n4m_pca_monitor(max_components = 5L, n_folds = 5L, alpha = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1047).

```r
library(n4m)
spec <- n4m_pca_monitor()
result <- n4m_run(spec, X, X_target = X_target)
```

Use one row per sample and one column per feature. Put reference spectra in X and new spectra in X_target.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.pca_monitor', X, struct(), X_target);
```

Use one row per sample and one column per feature. Put reference spectra in X and new spectra in X_target.

**JavaScript / WASM (source-verified):** [`PCAMonitor.run(X, undefined, { XTarget: X_target })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3241).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.PCAMonitor().run(X, undefined, { XTarget: X_target });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Use calibration spectra in X and new spectra in X_target.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.pca_monitor";
let inputs = FitInputs::new(x).x_target(x_target);
let result = run_procedure(&ctx, id, None, &inputs)?;
let monitored_t2 = result.double_matrix("monitored_t2")?;
let monitored_q = result.double_matrix("monitored_q")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use reference samples in x and samples to monitor in x_target.

**Python function:** [`pca_monitor(reference: ArrayLike, monitored: ArrayLike, max_components: int, n_folds: int, *, alpha: float = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/metrics/diagnostics.py#L597). Import it with `from n4m.metrics.diagnostics import pca_monitor`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `max_components` | `int` | `5` | Keep this many components, dropping only those below numerical resolution. No other selection is made. Minimum `1`. |
| `n_folds` | `int` | `5` | Compute out-of-fold T² and Q for the limits. Row i goes to fold i modulo n_folds. Minimum `2`. |
| `alpha` | `double` | `0.05` | Upper-tail probability for each fitted monitoring limit. Minimum `0.0`. Maximum `1.0`. |

## Explanations

### Bibliographic source

Jackson (1991), *A User's Guide to Principal Components*, Wiley, https://doi.org/10.1002/0471725331; Nomikos & MacGregor (1995), *Multivariate SPC charts for monitoring batch processes*, Technometrics 37(1), 41–59, https://doi.org/10.1080/00401706.1995.10485888.

### Mathematical principle

A PCA is fitted on the reference rows (each fit centred on its own mean), keeping the components above the eigenvalue resolution $16\,m\,\epsilon\,\lambda_1$ in every fold and full fit. For a row, $T^2=\sum_a t_a^2/\lambda_a$ and $Q$ is the squared norm of the explicit residual. Reference rows are evaluated out of fold and the limits are type-7 $(1-\alpha)$ quantiles. A monitored row is counted beyond a limit when it exceeds it by more than the tolerance $\tau=16\,m\,\epsilon\,\lambda_1/\lambda_k$ (relative for $T^2$, times the largest squared row norm for $Q$), and as within tolerance otherwise near the limit.

### Appropriate uses

Measuring how much of a new domain (another instrument, campaign or a set of new samples) lies beyond the score and residual ranges of a reference domain, with limits that do not assume normal scores and are not computed on the rows used for the fit.

### Limits and validation

Row i goes to fold i modulo `n_folds`. Adjacent scans of the same sample can enter different folds and make limits too narrow. Average replicates first. The tolerance is a conservative estimate, not a proven bound; rows within it are numerically undetermined and never reported as decisions. Limits are empirical and coarse with few reference rows; a fraction beyond a limit is descriptive, not a probability of failure. Supported domain: finite values, nonzero $|x|$ in $[2^{-256}, 2^{256}]$, spread at most $2^{32}$ (`N4M_ERR_UNSUPPORTED` otherwise); workloads above 10 billion operations or 50 million cells are refused.

### Implementation

The ABI-2 symbol `n4m_stats_pca_monitor` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` with the shared PCA helper and wrapped in JS/WASM by `statsPcaMonitor`. `parity/fixtures/domain_shift_v1.json` (exact rational inverse covariance and axis-aligned cases, NumPy `linalg.svd`) is checked by `cpp/tests/test_domain_shift.cpp`.

### Sources and provenance

https://doi.org/10.1002/0471725331; https://doi.org/10.1080/00401706.1995.10485888; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/domain_shift_v1.json

## Qualification

Primary reference: mdatools::pca and predict.pca (T2, Q, eigenvalues) 0.15.0.
Partial output: monitored_t2, monitored_q and eigenvalues of the full reference fit at the effective component count (pca(center=TRUE, scale=FALSE, method='svd'), predict on the monitored rows). Out-of-fold reference statistics, limits, counts and centroid statistics are outside.

A rank-one reference line gives zero Q on the line and squared perpendicular distance off the line. The point on the limit has an undecided alarm.

Exact discrete results and the declared floating-point budget.
`cpp/tests/test_domain_shift.cpp:analytic_cases`

## Catalog note

PCA monitoring of rows against a reference PCA: effective k = components above the eigenvalue resolution 16 m eps lambda_1 in every out-of-fold and full fit, Hotelling T2 and Q (explicit residual) of monitored rows, out-of-fold reference T2/Q whose empirical (1-alpha) type-7 quantiles are the limits, counts beyond the limits by more than a conservative tolerance tau = 16 m eps cond and counts within it (numerically undetermined, never decided), centroid shift (full, subspace, residual), centroid T2 and variance traces (each set about its own double-double centre). Supported domain: finite values, nonzero |x| in [2^-256, 2^256], spread <= 2^32. Reference gate: parity/generators/domain_shift_v1.py -> parity/fixtures/domain_shift_v1.json (rational inverse covariance and axis-aligned exact cases, numpy.linalg.svd), cpp/tests/test_domain_shift.cpp.


_See also_: [methods index](index.md).