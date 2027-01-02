# `aom_chain_screen_refit` — n4m.model_selection.aom_campaign.aom_chain_screen_refit

_Namespace_: **`n4m.model_selection.aom_campaign`** · _Fully-qualified_: `n4m.model_selection.aom_campaign.aom_chain_screen_refit` · _Catalog id_: `aom_pop.aom_chain_screen_refit`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AomChainScreenRefit(*, chain_offsets=None, op_kinds=None, param_offsets=None, chain_params=(), cv=5, ridge_lambdas=(0.01, 0.1, 1, 10), pls_components=(), heads='ridge', center_x=True, scale_x=True, center_y=True, scale_y=True, moment_policy='auto', pls_score_mode='cv', top_k=50, refit_top_k=0, refit_per_head_top_k=0, final_rank=0, chain_chunk_size=4096, split_head_scoring=True, refit_execution='auto', refit_auto_max_extra_fraction=1, refit_moment_policy='inherit', final_moment_policy='inherit', cuda_pls_parallel_folds=False, cuda_pls_many_batched=False, cuda_pls_min_device_features=1024)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L220).

```python
from n4m.roles import AomChainScreenRefit

model = AomChainScreenRefit(
    chain_offsets=[0, 1, 2],
    op_kinds=[0, 7],
    param_offsets=[0, 0, 1],
    chain_params=[1.0],
)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. The two operators are identity and first-degree detrending. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_chain_screen_refit(chain_offsets = NULL, op_kinds = NULL, param_offsets = NULL, chain_params = c(), cv = 5L, ridge_lambdas = c(0.01, 0.1, 1.0, 10.0), pls_components = c(), heads = "ridge", center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, moment_policy = "auto", pls_score_mode = "cv", top_k = 50L, refit_top_k = 0L, refit_per_head_top_k = 0L, final_rank = 0L, chain_chunk_size = 4096L, split_head_scoring = TRUE, refit_execution = "auto", refit_auto_max_extra_fraction = 1.0, refit_moment_policy = "inherit", final_moment_policy = "inherit", cuda_pls_parallel_folds = FALSE, cuda_pls_many_batched = FALSE, cuda_pls_min_device_features = 1024L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L601).

```r
library(n4m)
spec <- n4m_aom_chain_screen_refit(
  chain_offsets = c(0, 1, 2),
  op_kinds = c(0, 7),
  param_offsets = c(0, 0, 1),
  chain_params = c(1)
)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. This example compares unmodified spectra and linear detrending.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_chain_screen_refit');
step.params = struct( ...
    'chain_offsets', [0 1 2], ...
    'op_kinds', [0 7], ...
    'param_offsets', [0 0 1], ...
    'chain_params', [1]);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. This example compares unmodified spectra and linear detrending.

**JavaScript / WASM (source-verified):** [`AomChainScreenRefit.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L269).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AomChainScreenRefit({
  chain_offsets: [0, 1, 2],
  op_kinds: [0, 7],
  param_offsets: [0, 0, 1],
  chain_params: [1.0],
});
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. The two operators are identity and first-degree detrending. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "aom_pop.aom_chain_screen_refit";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int_array("chain_offsets", &[0, 1, 2])?;
params.set_int_array("op_kinds", &[0, 7])?;
params.set_int_array("param_offsets", &[0, 0, 1])?;
params.set_double_array("chain_params", &[1.0])?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. The two operators are identity and first-degree detrending. Keep the same column order for new samples in x_new.

**Python function:** [`aom_chain_screen_refit_campaign(X, y, chains=None, *, profile: str = 'lab', families: dict | None = None, templates: Sequence[Sequence[str]] | None = None, max_chains: int | None = None, chain_chunk_size: int = 4096, top_k: int = 50, refit_top_k: int | None = None, refit_per_head_top_k: int | None = None, cv: int = 5, fold_ids=None, ridge_lambdas=(0.01, 0.1, 1.0, 10.0), pls_components=(1, 2, 4), heads=('ridge', 'pls'), center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None, moment_policy: str | int = 'auto', refit_moment_policy: str | int | None = None, pls_score_mode: str | int = 'cv', chain_ordering: str = 'input', split_head_scoring: str = 'off', cuda_pls_parallel_folds: bool | None = None, cuda_pls_min_device_features: int | None = None, cuda_pls_many_batched: bool | None = None, backend_cuda_available: bool | None = None, backend_min_cuda_product: int | None = None, checkpoint_path: str | Path | None = None, resume: bool = True, max_chunks_per_run: int | None = None, refit_sort_by: str | None = 'refit_cv_rmse', refit_execution: str = 'auto', refit_auto_max_extra_fraction: float = 1.0, return_predictions: bool = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L3639). Import it with `from n4m.model_selection.aom_campaign import aom_chain_screen_refit_campaign`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `chain_offsets` | `int_array` (required) | `—` | Boundaries separating complete preprocessing chains in the candidate bank. Minimum `0`. |
| `op_kinds` | `int_array` (required) | `—` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` (required) | `—` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `chain_params` | `double_array` | `[]` | Ordered settings for the preprocessing operations in the chain or bank. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `ridge_lambdas` | `double_array` | `[0.01, 0.1, 1.0, 10.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `pls_components` | `int_array` | `[]` | Candidate numbers of PLS components to evaluate. Minimum `1`. |
| `heads` | `enum` | `"ridge"` | Regression head or family of regression heads to evaluate. Values are `ridge`, `pls`, `ridge_pls`. |
| `center_x` | `bool` | `true` | Subtract calibration predictor means before fitting. |
| `scale_x` | `bool` | `true` | Divide each centred output column of the chain by its training standard deviation (divisor n for ridge and n−1 for PLS). |
| `center_y` | `bool` | `true` | Subtract calibration response means before fitting. |
| `scale_y` | `bool` | `true` | For PLS, divide centred responses by their sample standard deviations (divisor n−1). Ridge predictions are unchanged by response scaling. |
| `moment_policy` | `enum` | `"auto"` | Controls use of cross-product summaries when scoring eligible linear calibrations. Values are `auto`, `materialized`, `force`. |
| `pls_score_mode` | `enum` | `"cv"` | Use held-out PLS errors or their generalized cross-validation approximation for screening. Values are `cv`, `gcv_proxy`. |
| `top_k` | `int` | `50` | Number of best screen scores retained in each stage. Minimum `1`. |
| `refit_top_k` | `int` | `0` | Global retention quota for exact validation. Zero inherits the screen quota. Minimum `0`. |
| `refit_per_head_top_k` | `int` | `0` | Additional candidates retained per head before duplicate removal. Minimum `0`. |
| `final_rank` | `int` | `0` | Zero-based rank of the calibration selected by exact validation error. Minimum `0`. |
| `chain_chunk_size` | `int` | `4096` | Number of chains evaluated together during screening. Minimum `1`. |
| `split_head_scoring` | `bool` | `true` | Score PLS and Ridge separately during screening. |
| `refit_execution` | `enum` | `"auto"` | Choose how exact validation groups the retained candidates. Values are `auto`, `batched_score`, `union_batched_score`, `grouped_score`, `individual`. |
| `refit_auto_max_extra_fraction` | `double` | `1.0` | Allowable fractional increase in candidate evaluations when batching exact validation. Minimum `0`. |
| `refit_moment_policy` | `enum` | `"inherit"` | Use of sufficient statistics during exact validation. Values are `inherit`, `auto`, `materialized`, `force`. |
| `final_moment_policy` | `enum` | `"inherit"` | Does not change the result. It chooses how validation scores are computed, and the final fit of the chosen chain has none. Values are `inherit`, `auto`, `materialized`, `force`. |
| `cuda_pls_parallel_folds` | `bool` | `false` | Evaluate independent PLS folds concurrently on the device. |
| `cuda_pls_many_batched` | `bool` | `false` | Evaluate multiple PLS candidates together on the device. |
| `cuda_pls_min_device_features` | `int` | `1024` | Minimum spectral width for device-based PLS evaluation. Minimum `1`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Screen a declared strict-linear candidate pool using the configured inexpensive criterion, retain the candidates prescribed by the policy, then refit those candidates with exact CV before choosing the final model.

Let $C$ be the complete search bank and $S\subseteq C$ be the subset retained by the screening scores and quotas. Choose the member of $S$ minimizing exact cross-validation error and fit the chosen calibration on all available training rows.

### Appropriate uses

Reduce a large preprocessing search to a manageable set of candidates for exact validation and refitting.

Use when exact cross-validation for every candidate would be expensive. Screening can discard a genuinely strong candidate, so test how sensitive the result is to retention quotas.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

The [portable workflow
qualification](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#named-portable-aom-workflows)
covers explicit chains, head grids and retention quotas.

### Implementation

`n4m.model_selection.aom_campaign.aom_chain_screen_refit_campaign` and the named DAG-ML screen/refit recipe. The portable C++ workflow calls the DAG coordinator and the Methods batch-scoring and fixed-refit roles.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_campaign.py

## Catalog note

The default search scores every chain, keeps the best `top_k` candidates, cross-validates them and refits the winner on all rows.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_screen_refit_scaling.py`


_See also_: [methods index](index.md).