# `aom_chain_ridge_pls` — n4m.model_selection.aom_search.aom_chain_ridge_pls

_Namespace_: **`n4m.model_selection.aom_search`** · _Fully-qualified_: `n4m.model_selection.aom_search.aom_chain_ridge_pls` · _Catalog id_: `aom_pop.aom_chain_ridge_pls`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMChainRidgePLS(*, chain_offsets=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15), op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15, 7, 9, 7, 10, 8, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16, 17, 20, 21, 24, 26, 27), chain_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1, 1, 7, 2, 1, 1, 5, 5, 1, 5, 2, 1), pls_components=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), ridge_lambdas=(0, 0.1, 1, 10), cv=5, center_x=True, center_y=True, policy='grid', screen_rank=0, screen_top_k=0, component_shrinkage_gamma=0, early_stop_patience=0, max_mixture_size=0, rho=0, cd_iters=200)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L77).

```python
from n4m.roles import AOMChainRidgePLS

model = AOMChainRidgePLS()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_chain_ridge_pls(chain_offsets = c(0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 11L, 13L, 15L), op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L, 7L, 9L, 7L, 10L, 8L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L, 17L, 20L, 21L, 24L, 26L, 27L), chain_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0, 1.0, 7.0, 2.0, 1.0, 1.0, 5.0, 5.0, 1.0, 5.0, 2.0, 1.0), pls_components = c(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L), ridge_lambdas = c(0.0, 0.1, 1.0, 10.0), cv = 5L, center_x = TRUE, center_y = TRUE, policy = "grid", screen_rank = 0L, screen_top_k = 0L, component_shrinkage_gamma = 0.0, early_stop_patience = 0L, max_mixture_size = 0L, rho = 0.0, cd_iters = 200L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L559).

```r
library(n4m)
spec <- n4m_aom_chain_ridge_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_chain_ridge_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMChainRidgePLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L117).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMChainRidgePLS();
let predictions;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "aom_pop.aom_chain_ridge_pls";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_chain_ridge_pls(X, y, chains=None, *, profile: str = 'compact', families: dict | None = None, templates: Sequence[Sequence[str]] | None = None, max_chains: int | None = None, n_components: int = 2, pls_components: Sequence[int] | None = None, ridge_lambda: float | None = None, ridge_lambdas: Sequence[float] = (0.0, 0.1, 1.0, 10.0), cv: int = 5, fold_ids=None, center_x: bool = True, center_y: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8233). Import it with `from n4m.model_selection.aom_search import aom_chain_ridge_pls`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `chain_offsets` | `int_array` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15]` | Boundaries separating complete preprocessing chains in the candidate bank. Minimum `0`. |
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15, 7, 9, 7, 10, 8, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16, 17, 20, 21, 24, 26, 27]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `chain_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0, 1.0, 7.0, 2.0, 1.0, 1.0, 5.0, 5.0, 1.0, 5.0, 2.0, 1.0]` | Ordered settings for the preprocessing operations in the chain or bank. |
| `pls_components` | `int_array` | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]` | Candidate numbers of PLS components. The default is 1 to 15, the range of the AOM paper for AOM-PLS. In this default list, counts that the smallest training fold or the number of wavelengths cannot carry are left out. Any other list is used as given, and a count that is too large is refused. Up to release 1.10 the default was 2 components. Minimum `1`. |
| `ridge_lambdas` | `double_array` | `[0.0, 0.1, 1.0, 10.0]` | Candidate strengths of ridge shrinkage in the latent calibration. Minimum `0.0`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `policy` | `enum` | `"grid"` | `grid`, the default, cross-validates every chain. `single` takes the chain with the highest covariance and fits ridge on its PLS scores: with `screen_rank=200` it had the error of the grid on eight data sets (ratio 0.998, interval 0.963 to 1.033) and is faster. `hard` chooses one chain per score and `soft` a positive sparse mixture. All but `grid` require one target and centred inputs. Values are `grid`, `single`, `hard`, `soft`. |
| `screen_rank` | `int` | `0` | Truncated training SVD rank for chain energy in the covariance screen. Zero, the default, uses full energy. The numerator always uses the exact cross-product. The policy `grid` does not use it. Minimum `0`. |
| `screen_top_k` | `int` | `0` | Maximum screened chains per training partition. Zero retains all. Minimum `0`. |
| `component_shrinkage_gamma` | `double` | `0.0` | Multiply the score ridge penalty for component h by h raised to this power. Minimum `0`. |
| `early_stop_patience` | `int` | `0` | Stop after this many consecutive training residual losses without improvement. Zero disables patience. Minimum `0`. |
| `max_mixture_size` | `int` | `0` | Maximum nonzero coefficients by contribution to each score. Zero imposes no cap. Minimum `0`. |
| `rho` | `double` | `0.0` | Nonnegative lasso penalty in half squared error units for each soft mixture. Minimum `0`. |
| `cd_iters` | `int` | `200` | Maximum coordinate sweeps per positive lasso mixture. Minimum `1`. |

## Explanations

### Bibliographic source

No canonical publication defines this strict-chain Ridge-PLS product surface. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

For every declared strict-linear chain, PLS component count, and Ridge penalty, fit within each CV fold and select the lowest validation RMSE. Composition of linear chain maps permits the final Ridge-PLS coefficients to be expressed in raw input space.

### Appropriate uses

Selecting among a small, auditable set of linear preprocessing chains while retaining a single coefficient vector for deployment.

### Limits and validation

Only chains that are genuinely linear and sample-independent can be folded back exactly. Cross-validation chooses among many candidates and therefore needs an outer assessment; it does not cover MSC/SNV/EMSC or nonlinear candidate families.

### Implementation

`n4m.model_selection.aom_search.aom_chain_ridge_pls` and `AOMChainRidgePLSRegressor`; there is no standalone C ABI entry point.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_chain_ridge_pls.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_search.py

## Catalog note

Native L2-augmented-design Ridge-PLS on strict/raw-base chains (core fit_aom_chain_ridge_pls), distinct from donor Ridge-on-PLS-scores SingleChainPLSRidge; not a parity port. It applies each strict-linear AOM chain sequentially (default: the compact native chain bank), selects one chain plus PLS component count and Ridge-PLS lambda by train-fold CV, fits the native ridge-augmented SIMPLS, and folds the final coefficients back to original-input input_coefficients plus intercept (affine N4MM state). It excludes SNV, MSC, EMSC, OSC, row-reference-dependent preprocessing, nonlinear lifts, kernels and dataset/source routing.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_chain_ridge_pls_timing.py`


_See also_: [methods index](index.md).