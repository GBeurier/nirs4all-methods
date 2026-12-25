# `sweep` — n4m.model_selection.sweep.sweep

_Namespace_: **`n4m.model_selection.sweep`** · _Fully-qualified_: `n4m.model_selection.sweep.sweep` · _Catalog id_: `utilities.sweep`

## API surface

**C ABI (ABI 2):** [`n4m_model_selection_sweep_run`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`Sweep(*, cv=5, ridge_lambdas=(0.01, 0.1, 1, 10), pls_components=(1, 2, 3, 4, 5), heads='ridge', score_only=False, center_x=True, scale_x=True, center_y=True, scale_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L9177).

```python
from n4m.roles import Sweep

result = Sweep().run(X, y)
```

Use one sample per row. Put the corresponding measured responses in y.

**R (source-verified):** [`n4m_sweep(cv = 5L, ridge_lambdas = c(0.01, 0.1, 1.0, 10.0), pls_components = c(1L, 2L, 3L, 4L, 5L), heads = "ridge", score_only = FALSE, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L2161).

```r
library(n4m)
spec <- n4m_sweep()
result <- n4m_run(spec, X, y = y)
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('utilities.sweep', X, struct(), [], y);
```

Use one row per sample and one column per feature. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`Sweep.run(X, y)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L10010).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.Sweep().run(X, y);
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "utilities.sweep";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let candidate_scores = result.double_matrix("candidate_scores")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses.

**Python function:** [`sweep_run(X, y, *, cv: int = 5, fold_ids=None, ridge_lambdas=(0.01, 0.1, 1.0, 10.0), pls_components=None, heads=('ridge',), center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None, score_only: bool = False, cuda_pls_parallel_folds: bool | None = None, cuda_pls_min_device_features: int | None = None, cuda_pls_many_batched: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L6197). Import it with `from n4m.model_selection.sweep import sweep_run`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `ridge_lambdas` | `double_array` | `[0.01, 0.1, 1.0, 10.0]` | Grid of strengths for squared-coefficient regularization. Minimum `0.0`. |
| `pls_components` | `int_array` | `[1, 2, 3, 4, 5]` | Grid of latent component counts evaluated for PLS. Minimum `1`. |
| `heads` | `enum` | `"ridge"` | Model families compared on the common validation plan. Values are `ridge`, `pls`, `ridge_pls`. |
| `score_only` | `bool` | `false` | Retain comparison scores without fitting a final selected calibration. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Standardize spectral columns within each training fold. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `true` | Standardize response columns within each training fold. |

## Explanations

### Bibliographic source

No canonical scientific paper defines this orchestration utility; it is a reproducible enumeration and scoring surface.

### Mathematical principle

Evaluate every configuration in a declared finite grid under the supplied validation plan, collect scores and diagnostics, then expose a deterministic ranked table rather than silently choosing a configuration.

### Appropriate uses

Small, explicit hyperparameter or method grids where the complete candidate record is needed for audit and comparison.

### Limits and validation

A sweep increases selection-induced optimism; use nested or held-out evaluation. It cannot make an under-specified grid represent an untested method family and should not be confused with Bayesian optimization.

### Implementation

`n4m.model_selection.sweep`; C ABI `n4m_model_selection_sweep_run`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/sweep.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h

## Qualification

Primary reference: plsdof::ridge.cv 0.5-0.
Single-target Ridge with intercept, training-fold predictor population scaling and an explicit, equal-size fold partition. Native center_x=true, scale_x=true, center_y=true, scale_y=false. Use multiple positive penalties. Convert the package mean fold MSE to RMSE.

[Package source or manual](https://search.r-project.org/CRAN/refmans/plsdof/html/ridge.cv.html)

Five cross-validated RMSE values. The native singleton and other sweep profiles have analytic controls.

1/1 role comparison passed across all five penalties. Maximum absolute 1.24900e-15 and relative 8.08807e-15. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

Native Ridge/PLS candidate screen. Ridge is exact over row-additive moments when efficient and uses native dual kernels in wide regimes; compatible single-target NIPALS/regression PLS1 grids score from train/held-out moments, with a scalar host loop for medium-width CUDA builds and a device-resident cuBLAS component loop plus reused exact-CV fold workspace for very wide p>=1024 CUDA moment screens; materialized prefix scoring remains for other PLS regimes. PLS fit-cost counters are exposed as n_pls_moment_cv_fits, n_pls_moment_host_cv_fits, n_pls_moment_cuda_device_cv_fits, n_pls_materialized_cv_fits, n_pls_moment_final_fits, n_pls_moment_host_final_fits, n_pls_moment_cuda_device_final_fits and n_pls_materialized_final_fits so timing screens can distinguish moment-prefix fits, host/device PLS1 moment execution, and materialized fallback fits. The generic score_only option returns the cross-validated candidate scores and selection diagnostics, with empty coefficient and prediction matrices. Supply fold_ids as a row-aligned input to use the same calibration partition across hosts. Score-only materialized fallback cells compute held-out SSE directly from linear fits when possible, and wide dual cross-kernel Ridge cells score directly from K_cross, to avoid held-out prediction-buffer allocation. This is not stream-parallel or fused batched IKPLS yet.

_Timing benchmark_: `benchmarks/cross_binding/bench_moment_sweep_timing.py`


_See also_: [methods index](index.md).