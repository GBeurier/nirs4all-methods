# `ridge_superblock` — n4m.compose.aom_superblock.ridge_superblock

_Namespace_: **`n4m.compose.aom_superblock`** · _Fully-qualified_: `n4m.compose.aom_superblock.ridge_superblock` · _Catalog id_: `aom_pop.ridge_superblock`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMRidgeSuperblock(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), alphas=(0.0001, 0.01, 1, 100), cv=5, block_scaling='rms', center_x=True, center_y=True, selection_rule='min')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1258).

```python
from n4m.roles import AOMRidgeSuperblock

model = AOMRidgeSuperblock()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge_superblock(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), alphas = c(0.0001, 0.01, 1.0, 100.0), cv = 5L, block_scaling = "rms", center_x = TRUE, center_y = TRUE, selection_rule = "min")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L685).

```r
library(n4m)
spec <- n4m_ridge_superblock()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.ridge_superblock');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMRidgeSuperblock.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1257).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRidgeSuperblock();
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
let id = "aom_pop.ridge_superblock";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_ridge_superblock(X, y, *, operators=None, alpha: float | None = None, alphas: Sequence[float] = (0.0001, 0.01, 1.0, 100.0), cv: int = 5, fold_ids=None, block_scaling: str = 'rms', center_x: bool = True, center_y: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L7283). Import it with `from n4m.compose.aom_superblock import aom_ridge_superblock`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `alphas` | `double_array` | `[0.0001, 0.01, 1.0, 100.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `block_scaling` | `enum` | `"rms"` | Relative scaling of each spectral view before concatenation. Values are `rms`, `none`. |
| `center_x` | `bool` | `true` | Subtract calibration predictor means before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `selection_rule` | `enum` | `"min"` | Minimum pooled OOF RMSE or largest penalty within one standard error of the minimum mean fold RMSE. Values are `min`, `one_se`. |

## Explanations

### Bibliographic source

No canonical paper defines this ABI-2 superblock wrapper. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

Create $B$ branch outputs $Z_b\in\mathbb{R}^{n\times p}$, concatenate $Z=[Z_1|\cdots|Z_B]\in\mathbb{R}^{n\times Bp}$, center columns, optionally RMS-scale each block, then fit Ridge on the resulting superblock. Its penalty is selected and refit within the declared CV protocol.

### Appropriate uses

Linear calibration from multiple explicitly declared preprocessing branches.

### Limits and validation

Column scale and block width affect Ridge regularization; centering, RMS scaling and penalty selection must be fold-local. The method is restricted to the declared strict-linear branch family for raw-space replay.

### Implementation

`n4m.compose.aom_superblock.aom_ridge_superblock` and `AOMRidgeSuperblock`; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

## Qualification

The primary reference uses sklearn GridSearchCV + Ridge on stacked identity and finite difference (composed stock primitives).
Three folds, unscaled stacked identity and central difference, two ridge penalties.

## Catalog note

Native AOM Ridge superblock over strict-linear single-operator AOM views (core fit_aom_superblock). It concatenates the operator outputs, centers the columns and optionally scales each block to unit RMS with train-fold statistics, selects the Ridge alpha by train-fold CV, and folds the final superblock coefficients back to original-input input_coefficients plus intercept, so the role state is an affine N4MM predictor. It excludes donor branch_global, MKL/kernel, row-reference-dependent preprocessing and nonlinear AOM Ridge modes.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_ridge_superblock_timing.py`


_See also_: [methods index](index.md).