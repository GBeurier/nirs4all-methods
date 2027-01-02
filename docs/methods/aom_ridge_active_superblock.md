# `ridge_active_superblock` — n4m.compose.aom_superblock.ridge_active_superblock

_Namespace_: **`n4m.compose.aom_superblock`** · _Fully-qualified_: `n4m.compose.aom_superblock.ridge_active_superblock` · _Catalog id_: `aom_pop.ridge_active_superblock`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMRidgeActiveSuperblock(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), alphas=(0.0001, 0.01, 1, 100), cv=5, active_top_m=20, active_diversity_threshold=0.98, active_score_method='norm', active_max_per_family=0, keep_identity=True, block_scaling='rms', center_x=True, center_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1011).

```python
from n4m.roles import AOMRidgeActiveSuperblock

model = AOMRidgeActiveSuperblock()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge_active_superblock(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), alphas = c(0.0001, 0.01, 1.0, 100.0), cv = 5L, active_top_m = 20L, active_diversity_threshold = 0.98, active_score_method = "norm", active_max_per_family = 0L, keep_identity = TRUE, block_scaling = "rms", center_x = TRUE, center_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L689).

```r
library(n4m)
spec <- n4m_ridge_active_superblock()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.ridge_active_superblock');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMRidgeActiveSuperblock.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1032).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRidgeActiveSuperblock();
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
let id = "aom_pop.ridge_active_superblock";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_ridge_active_superblock(X, y, *, operators=None, alpha: float | None = None, alphas: Sequence[float] = (0.0001, 0.01, 1.0, 100.0), cv: int = 5, fold_ids=None, active_top_m: int = 20, active_diversity_threshold: float = 0.98, active_score_method: str = 'norm', active_max_per_family: int | None = None, keep_identity: bool = True, block_scaling: str = 'rms', center_x: bool = True, center_y: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L7632). Import it with `from n4m.compose.aom_superblock import aom_ridge_active_superblock`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `alphas` | `double_array` | `[0.0001, 0.01, 1.0, 100.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `active_top_m` | `int` | `20` | Maximum number of active views to retain for the joint calibration. Minimum `1`. |
| `active_diversity_threshold` | `double` | `0.98` | Similarity above which a candidate view is redundant with a retained view. Minimum `0.0`. Maximum `1.0`. |
| `active_score_method` | `enum` | `"norm"` | Criterion used to rank views before testing for redundancy. Values are `norm`, `kta`, `blend`. |
| `active_max_per_family` | `int` | `0` | Maximum retained views per preprocessing family, with zero disabling this limit. Minimum `0`. |
| `keep_identity` | `bool` | `true` | Keep the raw spectral view in the final feature block. |
| `block_scaling` | `enum` | `"rms"` | Relative scaling of each spectral view before concatenation. Values are `rms`, `none`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Form centered (optionally RMS-scaled) blocks $Z_b$. With centered response $Y_c$, each candidate has signature $s_b=c_bZ_b^\top Y_c$ and default activity score $\lVert s_b\rVert_F^2$ (KTA and blend scores are optional). The selector keeps top-$M$ candidates while pruning highly correlated signatures, enforcing family caps/identity, then fits Ridge on the selected concatenated superblock.

If $Z_b$ is a centred candidate block and $Y_c$ the centred response, its signature is $s_b=c_bZ_b^\top Y_c$, with $c_b$ the optional inverse RMS block scale. The default activity is $\|s_b\|_F^2$. Rank by the configured activity criterion, prune strongly correlated signatures and apply family limits before fitting ridge.

### Appropriate uses

Select useful and nonredundant spectral views before fitting a combined ridge calibration.

Sparse or constrained superblock workflows that need a linear Ridge prediction surface and branch diagnostics.

Activity, signature-correlation pruning, family caps, and Ridge penalty are refit inside each fold. This is not a substitute for external validation and cannot fold non-linear or stateful branches into raw-space coefficients.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.compose.aom_superblock.aom_ridge_active_superblock` and `AOMRidgeActiveSuperblock`; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

## Catalog note

The active set is chosen again within each training fold. The final fit reports the retained operators.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_ridge_active_superblock_timing.py`


_See also_: [methods index](index.md).