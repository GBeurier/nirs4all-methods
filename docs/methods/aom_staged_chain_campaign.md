# `aom_staged_chain_campaign` — n4m.model_selection.aom_campaign.aom_staged_chain_campaign

_Namespace_: **`n4m.model_selection.aom_campaign`** · _Fully-qualified_: `n4m.model_selection.aom_campaign.aom_staged_chain_campaign` · _Catalog id_: `aom_pop.aom_staged_chain_campaign`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AomStagedChainCampaign(*, chain_offsets=None, op_kinds=None, param_offsets=None, chain_params=(), cv=5, ridge_lambdas=(0.01, 0.1, 1, 10), pls_components=(), heads='ridge', center_x=True, scale_x=True, center_y=True, scale_y=True, moment_policy='auto', stage_offsets=None, pls_score_mode='cv', top_k=50, refit_top_k=0, refit_per_head_top_k=10, final_rank=0, chain_chunk_size=4096, split_head_scoring=True, refit_execution='auto', refit_auto_max_extra_fraction=1, refit_moment_policy='inherit', final_moment_policy='inherit', cuda_pls_parallel_folds=False, cuda_pls_many_batched=False, cuda_pls_min_device_features=1024)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L683).

```python
from n4m.roles import AomStagedChainCampaign

model = AomStagedChainCampaign(
    chain_offsets=[0, 1, 2],
    op_kinds=[0, 7],
    param_offsets=[0, 0, 1],
    stage_offsets=[0, 1, 2],
    chain_params=[1.0],
)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. The two operators are identity and first-degree detrending. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_staged_chain_campaign(chain_offsets = NULL, op_kinds = NULL, param_offsets = NULL, chain_params = c(), cv = 5L, ridge_lambdas = c(0.01, 0.1, 1.0, 10.0), pls_components = c(), heads = "ridge", center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, moment_policy = "auto", stage_offsets = NULL, pls_score_mode = "cv", top_k = 50L, refit_top_k = 0L, refit_per_head_top_k = 10L, final_rank = 0L, chain_chunk_size = 4096L, split_head_scoring = TRUE, refit_execution = "auto", refit_auto_max_extra_fraction = 1.0, refit_moment_policy = "inherit", final_moment_policy = "inherit", cuda_pls_parallel_folds = FALSE, cuda_pls_many_batched = FALSE, cuda_pls_min_device_features = 1024L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L631).

```r
library(n4m)
spec <- n4m_aom_staged_chain_campaign(
  chain_offsets = c(0, 1, 2),
  op_kinds = c(0, 7),
  param_offsets = c(0, 0, 1),
  stage_offsets = c(0, 1, 2),
  chain_params = c(1)
)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. This example compares unmodified spectra and linear detrending.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_staged_chain_campaign');
step.params = struct( ...
    'chain_offsets', [0 1 2], ...
    'op_kinds', [0 7], ...
    'param_offsets', [0 0 1], ...
    'stage_offsets', [0 1 2], ...
    'chain_params', [1]);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. This example compares unmodified spectra and linear detrending.

**JavaScript / WASM (source-verified):** [`AomStagedChainCampaign.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L738).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AomStagedChainCampaign({
  chain_offsets: [0, 1, 2],
  op_kinds: [0, 7],
  param_offsets: [0, 0, 1],
  stage_offsets: [0, 1, 2],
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
let id = "aom_pop.aom_staged_chain_campaign";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int_array("chain_offsets", &[0, 1, 2])?;
params.set_int_array("op_kinds", &[0, 7])?;
params.set_int_array("param_offsets", &[0, 0, 1])?;
params.set_int_array("stage_offsets", &[0, 1, 2])?;
params.set_double_array("chain_params", &[1.0])?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. The two operators are identity and first-degree detrending. Keep the same column order for new samples in x_new.

**Python function:** [`aom_staged_chain_campaign(X, y, stages=None, *, plan: str = 'compact_wide_lab', cv: int = 5, fold_ids=None, ridge_lambdas=(0.01, 0.1, 1.0, 10.0), pls_components=(1, 2, 4), heads=('ridge', 'pls'), top_k: int = 50, refit_top_k: int | None = None, refit_per_head_top_k: int | None = 10, families: dict | None = None, templates: Sequence[Sequence[str]] | None = None, max_chains: int | None = None, chain_chunk_size: int = 4096, checkpoint_dir: str | Path | None = None, resume: bool = True, max_chunks_per_run: int | None = None, center_x: bool | None = None, scale_x: bool | None = None, scale_x_values: Sequence[bool | None] | None = None, center_y: bool | None = None, scale_y: bool | None = None, moment_policy: str | int = 'auto', refit_moment_policy: str | int | None = None, pls_score_mode: str | int = 'cv', chain_ordering: str = 'input', split_head_scoring: str = 'off', backend_cuda_available: bool | None = None, backend_min_cuda_product: int | None = None, cuda_pls_parallel_folds: bool | None = None, cuda_pls_min_device_features: int | None = None, cuda_pls_many_batched: bool | None = None, refit_sort_by: str | None = 'refit_cv_rmse', refit_execution: str = 'auto', refit_auto_max_extra_fraction: float = 1.0, return_predictions: bool = False, impact: bool = True, rank_diagnostics: bool = True, impact_top_k: int | None = None, X_audit=None, y_audit=None, audit_top_k: int | None = None, return_stage_screens: bool = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L4208). Import it with `from n4m.model_selection.aom_campaign import aom_staged_chain_campaign`. It has the parameters of this signature and not those of the table.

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
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract calibration response means before fitting. |
| `scale_y` | `bool` | `true` | Standardize y columns to unit variance before fitting. |
| `moment_policy` | `enum` | `"auto"` | Controls use of cross-product summaries when scoring eligible linear calibrations. Values are `auto`, `materialized`, `force`. |
| `stage_offsets` | `int_array` (required) | `—` | Boundaries between successive stages of the chain bank. Minimum `0`. |
| `pls_score_mode` | `enum` | `"cv"` | Use held-out PLS errors or their generalized cross-validation approximation for screening. Values are `cv`, `gcv_proxy`. |
| `top_k` | `int` | `50` | Number of best screen scores retained in each stage. Minimum `1`. |
| `refit_top_k` | `int` | `0` | Global retention quota for exact validation. Zero inherits the screen quota. Minimum `0`. |
| `refit_per_head_top_k` | `int` | `10` | Additional candidates retained per head before duplicate removal. Minimum `0`. |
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

No single canonical paper defines this staged orchestration layer. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

Run several declared score-only strict-chain screens, merge and deduplicate their retained candidates, then exact-CV-refit the retained union. Optional impact and rank diagnostics compare screen and refit evidence.

### Appropriate uses

Campaigns that need resumable, auditable search across compact, wide, or focused strict-linear banks.

### Limits and validation

Stage labels and external audits must not choose the winner; only train-side exact-CV refit may do so. The [portable workflow qualification](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#named-portable-aom-workflows) covers a complete sequence of explicitly declared stages.

### Implementation

`n4m.model_selection.aom_campaign.aom_staged_chain_campaign` and the named DAG-ML staged recipe. The portable C++ workflow calls the DAG coordinator and the Methods batch-scoring and fixed-refit roles.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_campaign.py

## Catalog note

Native regressor over an explicit chain bank. Zero refit_top_k inherits top_k and zero refit_per_head_top_k disables per-head retention. Python builds named banks and provides the extended staged strict-chain AOM preprocessing campaign over the same native chain-screen/refit helpers as `aom_pop.aom_chain_screen_refit`. It runs compact, wide, lab, focused strict-family plans such as `savgol_focus` / `strict_family_focus`, or caller-provided strict-linear score-only stages over Ridge, PLS or mixed heads, merges cross-stage global and per-head retained candidates, exact-CV refits the retained union once, and attaches preprocessing-impact plus screen-vs-refit rank diagnostics. Optional `X_audit`/`y_audit` scoring is audit-only; production selection remains train exact-CV (`selection_uses_test_set=False`) and the sklearn wrapper omits audit inputs before fitting the selected row through final-only `aom_pop.aom_chain_fixed_fit`. `NativeAOMSavgolFocusRegressor` is the fast SavGol-focused preset wrapper over this method, using the locally validated `savgol_focus` / `scale_x_values=[False, True]` recipe while preserving selected-candidate reuse. `NativeAOMStrictFamilyLiteRegressor` is the cost-safe strict-family audit preset over the same method, sampling SavGol, Norris-Williams, finite-difference, Gaussian, FCK and Whittaker stages with small screen/refit defaults and no scale grid by default. The workflow supports checkpoint/resume and `max_chunks_per_run` for incremental campaigns, one-GPU CUDA PLS route knobs through the underlying screen/refit helpers, no dataset-name routing, and no hors-moment nonlinear lifts. This is the catalogued global staged preprocessing-selection method for benchmark campaigns, not the future fused CUDA/IKPLS grinder.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_staged_chain_campaign_timing.py`


_See also_: [methods index](index.md).