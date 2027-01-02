# `ridge_mkl_superblock` — n4m.compose.aom_superblock.ridge_mkl_superblock

_Namespace_: **`n4m.compose.aom_superblock`** · _Fully-qualified_: `n4m.compose.aom_superblock.ridge_mkl_superblock` · _Catalog id_: `aom_pop.ridge_mkl_superblock`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMRidgeMKLSuperblock(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), alphas=(0.0001, 0.01, 1, 100), cv=5, mkl_top_k=6, block_scaling='none', center_x=True, center_y=True, selection_rule='min', weight_strategy='kta', weights=(), identity_shrinkage=0, zero_trace_policy='raise', zero_trace_threshold=1e-12, return_kernels=False, max_chains=4)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L1167).

```python
from n4m.roles import AOMRidgeMKLSuperblock

model = AOMRidgeMKLSuperblock()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_ridge_mkl_superblock(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), alphas = c(0.0001, 0.01, 1.0, 100.0), cv = 5L, mkl_top_k = 6L, block_scaling = "none", center_x = TRUE, center_y = TRUE, selection_rule = "min", weight_strategy = "kta", weights = c(), identity_shrinkage = 0.0, zero_trace_policy = "raise", zero_trace_threshold = 1e-12, return_kernels = FALSE, max_chains = 4L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L707).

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

**JavaScript / WASM (source-verified):** [`AOMRidgeMKLSuperblock.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L1196).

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
| `max_chains` | `int` | `4` | Maximum active operators in greedy sparse kernel selection. Minimum `1`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

For each centered block $Z_b$, compute $K_b=Z_bZ_b^\top$ and its alignment $A_b=\langle K_b,Y_cY_c^\top\rangle_F/(\lVert K_b\rVert_F\lVert Y_cY_c^\top\rVert_F)$. The top-$k$ blocks receive simplex weights $w_b=\max(A_b,0)/\sum_b\max(A_b,0)$; multiplying each retained block by $\sqrt{w_b}$ before Ridge yields the final weighted superblock. If every retained alignment is nonpositive, the implementation uses uniform weights $1/k$ instead. The sparse option selects by alignment of each kernel response with the residual. An active-set solver minimizes $\lVert y-\sum_b w_b K_b y\rVert^2$ over nonnegative weights of the active set. Normalize the fitted weights to unit sum before comparing ridge penalties across folds.

For each centred block $Z_b$ and centred response $Y_c$, compare $K_b=Z_bZ_b^\top$ with $Y_cY_c^\top$ using their Frobenius inner product divided by their Frobenius norms. Retain up to six views by default. Normalize the nonnegative alignments of selected views to weights $w_b$ summing to one, or use equal weights when none is positive. Multiply each retained feature block by $\sqrt{w_b}$ before the ridge fit.

### Appropriate uses

Weight spectral views by response alignment before fitting a joint ridge calibration.

With `block_scaling="none"`, small derivative blocks can contribute little even with high alignment weights. The effective ridge penalty depends on the units of X. Large values can make the system numerically singular. Choose `rms` or `trace` to compare blocks on a common scale.

### Limits and validation

By default, exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.compose.aom_superblock.aom_ridge_mkl_superblock` and `AOMRidgeMKLSuperblock`; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

## Catalog note

The default ranks operators by kernel alignment. With `weight_strategy="sparse_nnls"`, an active-set solver fits nonnegative weights on the selected kernel responses.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_ridge_mkl_superblock_timing.py`


_See also_: [methods index](index.md).