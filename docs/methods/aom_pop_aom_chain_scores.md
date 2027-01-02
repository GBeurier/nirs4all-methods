# `aom_chain_scores` — n4m.model_selection.aom_search.aom_chain_scores

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_chain_scores` · _Catalog id_: `aom_pop.aom_chain_scores`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AomChainScores(*, chain_offsets=None, op_kinds=None, param_offsets=None, chain_params=(), cv=5, ridge_lambdas=(0.01, 0.1, 1, 10), pls_components=(), heads='ridge', center_x=True, scale_x=True, center_y=True, scale_y=True, moment_policy='auto', pls_score_mode='cv')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L146).

```python
from n4m.roles import AomChainScores

result = AomChainScores(
    chain_offsets=[0, 1, 2],
    op_kinds=[0, 7],
    param_offsets=[0, 0, 1],
    chain_params=[1.0],
).run(X, y, fold_ids=fold_ids)
```

Use one sample per row. The two operators are identity and first-degree detrending. Put the corresponding measured responses in y. Assign calibration samples to folds using codes 0 to 4.

**R (source-verified):** [`n4m_aom_chain_scores(chain_offsets = NULL, op_kinds = NULL, param_offsets = NULL, chain_params = c(), cv = 5L, ridge_lambdas = c(0.01, 0.1, 1.0, 10.0), pls_components = c(), heads = "ridge", center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, moment_policy = "auto", pls_score_mode = "cv")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L593).

```r
library(n4m)
spec <- n4m_aom_chain_scores(
  chain_offsets = c(0, 1, 2),
  op_kinds = c(0, 7),
  param_offsets = c(0, 0, 1),
  chain_params = c(1)
)
result <- n4m_run(spec, X, y = y, fold_ids = fold_ids)
```

Use one row per sample and one column per feature. Match the response to the sample rows. Assign each row to a fold from 0 to 4. This example compares unmodified spectra and linear detrending.

**MATLAB / Octave (source-verified):** [`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m).

```matlab
addpath('bindings/matlab');
params = struct( ...
    'chain_offsets', [0 1 2], ...
    'op_kinds', [0 7], ...
    'param_offsets', [0 0 1], ...
    'chain_params', [1]);
aux = struct('fold_ids', fold_ids);
result = n4m.procedure('aom_pop.aom_chain_scores', X, params, [], y, aux);
```

Use one row per sample and one column per feature. Match the response to the sample rows. Assign each row to a fold from 0 to 4. This example compares unmodified spectra and linear detrending.

**JavaScript / WASM (source-verified):** [`AomChainScores.run(X, y, { foldIds: fold_ids })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L180).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const result = new n4m.AomChainScores({
  chain_offsets: [0, 1, 2],
  op_kinds: [0, 7],
  param_offsets: [0, 0, 1],
  chain_params: [1.0],
}).run(X, y, { foldIds: fold_ids });
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The two operators are identity and first-degree detrending. Put the corresponding measured responses in y. Assign calibration samples to folds using codes 0 to 4.

**Rust (source-verified):** [`n4m::roles::run_procedure`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{FitInputs, Params, run_procedure};

let ctx = Context::new()?;
let id = "aom_pop.aom_chain_scores";
let inputs = FitInputs::new(x).y(y).fold_ids(&fold_ids);
let mut params = Params::new(&ctx, id)?;
params.set_int_array("chain_offsets", &[0, 1, 2])?;
params.set_int_array("op_kinds", &[0, 7])?;
params.set_int_array("param_offsets", &[0, 0, 1])?;
params.set_double_array("chain_params", &[1.0])?;
let result = run_procedure(&ctx, id, Some(&params), &inputs)?;
let candidate_scores = result.double_matrix("candidate_scores")?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Assign calibration rows to five folds using integers 0 to 4. The two operators are identity and first-degree detrending.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `chain_offsets` | `int_array` (required) | `—` | Boundaries separating complete preprocessing chains in the candidate bank. Minimum `0`. |
| `op_kinds` | `int_array` (required) | `—` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` (required) | `—` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `chain_params` | `double_array` | `[]` | Ordered settings for the preprocessing operations in the chain or bank. |
| `cv` | `int` | `5` | Does not change the result. The folds always come from the required `fold_ids` input. Minimum `2`. |
| `ridge_lambdas` | `double_array` | `[0.01, 0.1, 1.0, 10.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `pls_components` | `int_array` | `[]` | Candidate numbers of PLS components to evaluate. Minimum `1`. |
| `heads` | `enum` | `"ridge"` | Regression head or family of regression heads to evaluate. Values are `ridge`, `pls`, `ridge_pls`. |
| `center_x` | `bool` | `true` | Subtract calibration predictor means before fitting. |
| `scale_x` | `bool` | `true` | Divide each centred output column of the chain by its training standard deviation (divisor n for ridge and n−1 for PLS). |
| `center_y` | `bool` | `true` | Subtract calibration response means before fitting. |
| `scale_y` | `bool` | `true` | For PLS, divide centred responses by their sample standard deviations (divisor n−1). Ridge predictions are unchanged by response scaling. |
| `moment_policy` | `enum` | `"auto"` | Controls use of cross-product summaries when scoring eligible linear calibrations. Values are `auto`, `materialized`, `force`. |
| `pls_score_mode` | `enum` | `"cv"` | Select exact fold-wise cross-validation or approximate generalized cross-validation for screening. Values are `cv`, `gcv_proxy`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Compare candidate preprocessing chains crossed with their declared head settings on the same calibration population. Exact cross-validation estimates prediction error on held-out folds. A GCV option approximates prediction error for screening the PLS candidates.

Given observed $y_i$ and fold-held-out predictions $\hat y_{i,-f(i)}$ for candidate $c$, the exact squared-error score is $\sum_i(y_i-\hat y_{i,-f(i)}(c))^2$. The alternative approximate GCV score is used to screen, followed by exact validation of survivors when requested.

### Appropriate uses

Estimate the predictive error of competing preprocessing chains without choosing or refitting a final model.

Use to compare a large finite bank on the same calibration set. Approximate GCV is useful for screening candidates before a common exact cross-validation comparison.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

Generic role `aom_pop.aom_chain_scores` through C `n4m_procedure_run`, Python `n4m.roles.AomChainScores`, JS/WASM `AomChainScores`, R through its generated procedure constructor, and MATLAB/Octave `n4m.procedure`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_sweep.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/aom_adapters.cpp

## Qualification

Comparison with sklearn Ridge + NumPy finite differences.

## Catalog note

Supply a fold number for each spectrum. The result lists candidate losses without fitting a final model.

_Timing benchmark_: `benchmarks/cross_binding/run_diagnostic_qualification.py`


_See also_: [methods index](index.md).