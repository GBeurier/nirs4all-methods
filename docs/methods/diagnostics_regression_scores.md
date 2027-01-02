# `regression_scores` — n4m.stats.regression_scores

_Namespace_: **`n4m.stats`** · _Fully-qualified_: `n4m.stats.regression_scores` · _Catalog id_: `diagnostics.regression_scores`

## API surface

**C ABI:** [`n4m_stats_regression_scores`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/metrics.h#L862). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`RegressionScores(*, constant_target='finite')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L3378).

```python
from n4m.roles import RegressionScores

result = RegressionScores().run(predictions, observed)
```

Align predictions with observations. Recover R² as r2_significand × 2^r2_exponent. The exponent is usually zero.

**R (source-verified):** [`n4m_regression_scores(constant_target = "finite")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1127).

```r
library(n4m)
spec <- n4m_regression_scores()
result <- n4m_run(spec, predicted, y = observed)
```

Pair predictions with observations. Recover R² as r2_significand × 2^r2_exponent. The exponent is usually zero.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
result = n4m.procedure('diagnostics.regression_scores', predicted, struct(), [], observed);
```

Pair predictions with observations. Recover R² as r2_significand × 2^r2_exponent. The exponent is usually zero.

**JavaScript / WASM (source-verified):** [`RegressionScores.run(predictions, observed)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L3597).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.RegressionScores().run(predictions, observed);
```

Use matrices with rows, cols and a row-major Float64Array named data. Align predictions with observations. Recover R² as r2_significand × 2^r2_exponent. The exponent is usually zero.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, run_procedure};

let ctx = Context::new()?;
let id = "diagnostics.regression_scores";
let inputs = FitInputs::new(x).y(y);
let result = run_procedure(&ctx, id, None, &inputs)?;
let rmse = result.scalar("rmse")?;
let mae = result.scalar("mae")?;
```

Represent matrices with n4m::MatrixRef. x contains one column of held-out predictions in sample order. y holds the corresponding measured responses.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `constant_target` | `enum` | `"finite"` | Define the reported coefficient of determination when the target has zero variance. Values are `finite`, `ieee`, `undefined`. |

## Explanations

### Bibliographic source

Standard regression scores, summed with the error-free TwoSum transformation of Møller (1965), *Quasi double-precision in floating point addition*, BIT 5, 37–50, https://doi.org/10.1007/BF01975722.

### Mathematical principle

With residuals $e_i=y_i-\hat y_i$, $\mathrm{RMSE}=\sqrt{\sum e_i^2/n}$, $\mathrm{MAE}=\sum|e_i|/n$ and $R^2=1-\sum e_i^2/\sum (y_i-\bar y)^2$. The mean $\bar y$ is a double-double value and every deviation is explicit; all sums are double-double, so no large nearly-equal accumulations are subtracted.

### Appropriate uses

Scoring out-of-fold predictions and reference predictors (for example a fold-train mean) on identical rows.

### Limits and validation

Declared numerical domain: finite values, every nonzero $|x|$ in $[2^{-256}, 2^{256}]$ and a spread $\max|x|/\min_{x\ne0}|x|\le 2^{32}$ per vector; outside it the kernel returns `N4M_ERR_UNSUPPORTED`. RMSE and MAE have relative errors of order $n\varepsilon$, $R^2$ an absolute error of order $n\varepsilon(1+SSE/SST)$. $R^2$ is published as a significand times a power of two, so a ratio $SSE/SST\ge 2^{999}$ (possible inside the domain) is reported scaled. For a constant response, the default gives 1 for exact predictions and 0 otherwise. The `ieee` option gives scikit-learn's `force_finite=False` convention including NaN for singleton scores. The `undefined` option preserves the historical constant-target NaN convention.

### Implementation

The ABI-2 symbol `n4m_stats_regression_scores` in `n4m/metrics.h` is implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsRegressionScores`. `cpp/tests/test_group_means.cpp` checks exact dyadic scores, scale sweeps, a $2^{52}$ offset, an exact one-ulp case and the domain boundaries.

### Sources and provenance

https://doi.org/10.1007/BF01975722; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_group_means.cpp

## Qualification

Primary reference: modelskill::model_metrics 0.1.1.
Use unweighted finite pairs. Select residual R² from model_metrics and decode the native binary exponent. Use constant_target=undefined for constant targets.

[Package source or manual](https://github.com/cran/modelskill/blob/0.1.1/R/model_metrics.R)

RMSE, MAE and residual R².

5 CLI fixtures passed (maximum absolute difference 1.332e-15, maximum relative difference 1.013e-15 for nonzero reference terms). Elementwise budget 1e-12 + 1e-10 × |reference|.
`benchmarks/cross_binding/tests/test_published_diagnostics.py:test_published_diagnostic`

## Catalog note

RMSE, MAE and R2 from explicit residuals and deviations around a double-double mean, summed in double-double. Binary-exponent scaling supports extreme finite values outside the ordinary accumulation range; R2 is 1 for a perfectly predicted constant target and 0 otherwise. Select ieee for the scikit-learn force_finite=False convention or undefined for the former NaN convention. Exact dyadic, sweep, offset and extreme-scale checks in cpp/tests/test_group_means.cpp.


_See also_: [methods index](index.md).