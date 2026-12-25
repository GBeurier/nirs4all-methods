# `ridge_mkl_superblock` — n4m.compose.aom_superblock.ridge_mkl_superblock

_Namespace_: **`n4m.compose.aom_superblock`** · _Fully-qualified_: `n4m.compose.aom_superblock.ridge_mkl_superblock` · _Catalog id_: `aom_pop.ridge_mkl_superblock`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMRidgeMKLSuperblock(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), alphas=(0.0001, 0.01, 1, 100), cv=5, mkl_top_k=6, block_scaling='none', center_x=True, center_y=True, selection_rule='min', weight_strategy='kta', weights=(), identity_shrinkage=0, zero_trace_policy='raise', zero_trace_threshold=1e-12, return_kernels=False, nnls_iters=200, max_chains=4)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1170).

```python
from n4m.roles import AOMRidgeMKLSuperblock

model = AOMRidgeMKLSuperblock()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge_mkl_superblock(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), alphas = c(0.0001, 0.01, 1.0, 100.0), cv = 5L, mkl_top_k = 6L, block_scaling = "none", center_x = TRUE, center_y = TRUE, selection_rule = "min", weight_strategy = "kta", weights = c(), identity_shrinkage = 0.0, zero_trace_policy = "raise", zero_trace_threshold = 1e-12, return_kernels = FALSE, nnls_iters = 200L, max_chains = 4L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L681).

```r
library(n4m)
spec <- n4m_ridge_mkl_superblock()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.ridge_mkl_superblock');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMRidgeMKLSuperblock.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1201).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRidgeMKLSuperblock();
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
let id = "aom_pop.ridge_mkl_superblock";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_ridge_mkl_superblock(X, y, *, operators=None, alpha: float | None = None, alphas: Sequence[float] = (0.0001, 0.01, 1.0, 100.0), cv: int = 5, fold_ids=None, mkl_top_k: int = 6, block_scaling: str = 'none', center_x: bool = True, center_y: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L7428). Import it with `from n4m.compose.aom_superblock import aom_ridge_mkl_superblock`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `alphas` | `double_array` | `[0.0001, 0.01, 1.0, 100.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `mkl_top_k` | `int` | `6` | Maximum number of aligned views retained, with six used by default. Minimum `1`. |
| `block_scaling` | `enum` | `"none"` | Relative scaling of each spectral view before concatenation. Values are `rms`, `none`, `trace`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `selection_rule` | `enum` | `"min"` | Minimum pooled OOF RMSE or largest penalty within one standard error of the minimum mean fold RMSE. Values are `min`, `one_se`. |
| `weight_strategy` | `enum` | `"kta"` | Positive alignment, uniform mass, manual weights or greedy sparse_nnls on kernel responses followed by unit-sum normalization. Only alignment screens by mkl_top_k. Values are `kta`, `uniform`, `manual`, `sparse_nnls`. |
| `weights` | `double_array` | `[]` | One finite nonnegative mass per operator for manual weighting. |
| `identity_shrinkage` | `double` | `0.0` | Convex weight assigned to the identity kernel after computing the mixture. Requires one identity operator. Minimum `0`. Maximum `1`. |
| `zero_trace_policy` | `enum` | `"raise"` | Refuse or remove zero-trace kernels before simplex normalization when block_scaling is trace. Values are `raise`, `drop`. |
| `zero_trace_threshold` | `double` | `1e-12` | Minimum mean diagonal of a trace-normalized training kernel. Minimum `0`. |
| `return_kernels` | `bool` | `false` | Publish each unweighted, scaled calibration Gram matrix as kernel_0, kernel_1 and so on. Requires quadratic storage per operator. |
| `nnls_iters` | `int` | `200` | Projected gradient steps for nonnegative least squares on training kernel responses. Minimum `1`. |
| `max_chains` | `int` | `4` | Maximum active operators in greedy sparse kernel selection. Minimum `1`. |

## Explanations

### Bibliographic source

No canonical publication defines this product-specific MKL-light surface. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

For each centered block $Z_b$, compute $K_b=Z_bZ_b^\top$ and its alignment $A_b=\langle K_b,Y_cY_c^\top\rangle_F/(\lVert K_b\rVert_F\lVert Y_cY_c^\top\rVert_F)$. The top-$k$ blocks receive simplex weights $w_b=\max(A_b,0)/\sum_b\max(A_b,0)$; multiplying each retained block by $\sqrt{w_b}$ before Ridge yields the final weighted superblock. If every retained alignment is nonpositive, the implementation uses uniform weights $1/k$ instead.

### Appropriate uses

Comparing a small collection of complementary strict spectral representations with a controlled linear head.

### Limits and validation

The weighting is not equivalent to full multiple-kernel learning. The uniform fallback makes nonpositive alignments non-discriminative. Top-$k$, weights, and Ridge penalty are selected fold-locally and refit on all rows; stateful/nonlinear branches break simple coefficient replay.

### Implementation

`n4m.compose.aom_superblock.aom_ridge_mkl_superblock` and `AOMRidgeMKLSuperblock`; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

## Catalog note

Native AOM Ridge MKL-light superblock over strict-linear single-operator AOM views (core fit_aom_superblock). It learns non-negative train-only kernel-target-alignment weights over the top operator blocks inside every alpha-CV fold, refits the weights on all rows, fits Ridge on the equivalent weighted superblock, and folds the final coefficients back to original-input input_coefficients plus intercept (affine N4MM state). It excludes donor branch_global, row-reference-dependent preprocessing, nonlinear kernels and nonlinear AOM Ridge modes.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_ridge_mkl_superblock_timing.py`


_See also_: [methods index](index.md).