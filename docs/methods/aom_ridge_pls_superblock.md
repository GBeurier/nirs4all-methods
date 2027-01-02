# `aom_ridge_pls_superblock` — n4m.compose.aom_superblock.aom_ridge_pls_superblock

_Namespace_: **`n4m.compose.aom_superblock`** · _Fully-qualified_: `n4m.compose.aom_superblock.aom_ridge_pls_superblock` · _Catalog id_: `aom_pop.aom_ridge_pls_superblock`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMRidgePLSSuperblock(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), pls_components=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), ridge_lambdas=(0, 0.1, 1, 10), cv=5, block_scaling='rms', center_x=True, ridge_space='augmented', ridge_alpha_mode='absolute', per_component_penalty=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L620).

```python
from n4m.roles import AOMRidgePLSSuperblock

model = AOMRidgePLSSuperblock()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_ridge_pls_superblock(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), pls_components = c(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L), ridge_lambdas = c(0.0, 0.1, 1.0, 10.0), cv = 5L, block_scaling = "rms", center_x = TRUE, ridge_space = "augmented", ridge_alpha_mode = "absolute", per_component_penalty = 0.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L641).

```r
library(n4m)
spec <- n4m_aom_ridge_pls_superblock()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_ridge_pls_superblock');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMRidgePLSSuperblock.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L647).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMRidgePLSSuperblock();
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
let id = "aom_pop.aom_ridge_pls_superblock";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_ridge_pls_superblock(X, y, *, operators=None, n_components: int = 2, pls_components: Sequence[int] | None = None, ridge_lambda: float | None = None, ridge_lambdas: Sequence[float] = (0.0, 0.1, 1.0, 10.0), cv: int = 5, fold_ids=None, block_scaling: str = 'rms', center_x: bool = True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8037). Import it with `from n4m.compose.aom_superblock import aom_ridge_pls_superblock`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `pls_components` | `int_array` | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]` | Candidate numbers of PLS components. The default is 1 to 15, the range of the AOM paper for AOM-PLS. In this default list, counts that the smallest training fold or the number of wavelengths cannot carry are left out. Any other list is used as given, and a count that is too large is refused. Minimum `1`. |
| `ridge_lambdas` | `double_array` | `[0.0, 0.1, 1.0, 10.0]` | Candidate strengths of squared-coefficient shrinkage. Minimum `0.0`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `block_scaling` | `enum` | `"rms"` | Use calibration RMS to balance the preprocessing views before fitting the joint latent model. Values are `rms`, `none`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `ridge_space` | `enum` | `"augmented"` | `augmented` fits PLS2 with NIPALS deflation after appending $\sqrt{\lambda}I$ to the design and zero rows to the responses. `scores` fits ridge on PLS scores. Values are `augmented`, `scores`. |
| `ridge_alpha_mode` | `enum` | `"absolute"` | For score ridge multiply the penalty by one or by the median training score sum of squares. Values are `absolute`, `relative_to_score_variance`. |
| `per_component_penalty` | `double` | `0.0` | Score penalty exponent rho. Multiply the penalty on one-based component h by h raised to rho. Minimum `0`. |

## Explanations

### Bibliographic source

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

### Mathematical principle

Build $Z=[Z_1|\cdots|Z_B]\in\mathbb{R}^{n\times Bp}$ from strict operator outputs, center columns, and optionally RMS-scale each block. Ridge-PLS is then fitted on $Z$ while CV evaluates the declared component-count and $\lambda$ grids; the winning preprocessing and head are refit on all training rows.

Concatenate the views after any block RMS scaling and fit ridge PLS on the combined design. Compare component count and ridge strength by cross-validation.

### Appropriate uses

Stabilize a latent calibration built from several correlated preprocessing views.

Correlated multi-branch spectral representations where a linear, coefficient-exporting head is required.

The additional Ridge penalty and number of components must be selected fold-locally without using a test set. Only the declared strict-linear branches support raw-space replay; block scaling changes the penalty geometry.

### Limits and validation

Exact cross-validation pools all held-out residuals into one RMSE.

The default folds are contiguous groups of rows without shuffling. For sorted data, supply fold
numbers or shuffle independent samples first.

Savitzky–Golay filters use zeros beyond the spectrum. In the first and last half-window,
smoothing can change the level and derivatives can retain an offset. Remove offsets before
filtering or omit the affected channels afterwards.

### Implementation

`n4m.compose.aom_superblock.aom_ridge_pls_superblock` and `AOMRidgePLSSuperblock`; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

## Catalog note

The augmented fit uses PLS2 with NIPALS deflation for multiple responses. The scores option applies ridge to the PLS scores.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_ridge_pls_superblock_timing.py`


_See also_: [methods index](index.md).