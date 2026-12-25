# `aom_chain_scores` — n4m.model_selection.aom_search.aom_chain_scores

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_chain_scores` · _Catalog id_: `aom_pop.aom_chain_scores`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AomChainScores(*, chain_offsets=None, op_kinds=None, param_offsets=None, chain_params=(), cv=5, ridge_lambdas=(0.01, 0.1, 1, 10), pls_components=(), heads='ridge', center_x=True, scale_x=True, center_y=True, scale_y=True, moment_policy='auto', pls_score_mode='cv')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L149).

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

**R (source-verified):** [`n4m_aom_chain_scores(chain_offsets = NULL, op_kinds = NULL, param_offsets = NULL, chain_params = c(), cv = 5L, ridge_lambdas = c(0.01, 0.1, 1.0, 10.0), pls_components = c(), heads = "ridge", center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, moment_policy = "auto", pls_score_mode = "cv")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L565).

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

**JavaScript / WASM (source-verified):** [`AomChainScores.run(X, y, { foldIds: fold_ids })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L183).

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
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract calibration response means before fitting. |
| `scale_y` | `bool` | `true` | Standardize y columns to unit variance before fitting. |
| `moment_policy` | `enum` | `"auto"` | Controls use of cross-product summaries when scoring eligible linear calibrations. Values are `auto`, `materialized`, `force`. |
| `pls_score_mode` | `enum` | `"cv"` | Select exact fold-wise cross-validation or approximate generalized cross-validation for screening. Values are `cv`, `gcv_proxy`. |

## Explanations

### Bibliographic source

This original batch role exposes the Methods AOM score-only calculation. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

Given explicit chain descriptors, Ridge or PLS candidate grids, and fold IDs for the calibration population, return candidate observations ordered by chain and grid. The candidate score table contains candidate ID, chain ID, head ID, head parameter, and loss. Exact CV scores and PLS GCV proxy scores have separate declared policies.

### Appropriate uses

Score finite preprocessing banks while leaving candidate retention, exact rescoring, and final refit to the campaign scheduler.

### Limits and validation

Proxy screening can change retention. The role leaves fitted coefficients and both prediction fields empty. A named original control checks two chains and two Ridge strengths against independently fitted training folds.

### Implementation

Generic role `aom_pop.aom_chain_scores` through C `n4m_procedure_run`, Python `n4m.roles.AomChainScores`, JS/WASM `AomChainScores`, R through its generated procedure constructor, and MATLAB/Octave `n4m.procedure`.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_sweep.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/aom_adapters.cpp

## Qualification

The primary reference uses sklearn Ridge + NumPy finite differences (composed stock primitives).
Fold-local centered ridge RMSE for the identity and central difference.

## Catalog note

Score-only transport for exact or proxy-ranked explicit AOM chain batches. Fold IDs address the calibration population. This procedure never fits or returns a selected model.

_Timing benchmark_: `benchmarks/cross_binding/run_diagnostic_qualification.py`


_See also_: [methods index](index.md).