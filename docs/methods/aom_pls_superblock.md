# `aom_pls_superblock` — n4m.compose.aom_superblock.aom_pls_superblock

_Namespace_: **`n4m.compose.aom_superblock`** · _Fully-qualified_: `n4m.compose.aom_superblock.aom_pls_superblock` · _Catalog id_: `aom_pop.aom_pls_superblock`

## API surface

**C ABI:** no standalone exported symbol is declared for this method.

**Python (source-verified):** [`AOMPLSSuperblock(*, op_kinds=(0, 7, 7, 8, 8, 9, 9, 10, 15), param_offsets=(0, 0, 1, 2, 4, 6, 9, 12, 15, 16), op_params=(1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1), pls_components=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), cv=5, block_scaling='rms', center_x=True, center_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L499).

```python
from n4m.roles import AOMPLSSuperblock

model = AOMPLSSuperblock()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_aom_pls_superblock(op_kinds = c(0L, 7L, 7L, 8L, 8L, 9L, 9L, 10L, 15L), param_offsets = c(0L, 0L, 1L, 2L, 4L, 6L, 9L, 12L, 15L, 16L), op_params = c(1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0), pls_components = c(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L), cv = 5L, block_scaling = "rms", center_x = TRUE, center_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L609).

```r
library(n4m)
spec <- n4m_aom_pls_superblock()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'aom_pop.aom_pls_superblock');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`AOMPLSSuperblock.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L499).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.AOMPLSSuperblock();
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
let id = "aom_pop.aom_pls_superblock";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`aom_pls_superblock(X, y, *, operators=None, n_components: int = 2, pls_components: Sequence[int] | None = None, cv: int = 5, fold_ids=None, block_scaling: str = 'rms', center_x: bool = True, center_y: bool = True, cuda_pls_parallel_folds: bool | None = None, cuda_pls_min_device_features: int | None = None, cuda_pls_many_batched: bool | None = None)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L7852). Import it with `from n4m.compose.aom_superblock import aom_pls_superblock`. It has the parameters of this signature and not those of the table.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `op_kinds` | `int_array` | `[0, 7, 7, 8, 8, 9, 9, 10, 15]` | Linear preprocessing operations available to the calibration search or applied by the selected chain. Minimum `0`. Maximum `18`. |
| `param_offsets` | `int_array` | `[0, 0, 1, 2, 4, 6, 9, 12, 15, 16]` | Boundaries separating the controls for successive preprocessing operations. Minimum `0`. |
| `op_params` | `double_array` | `[1.0, 2.0, 5.0, 2.0, 7.0, 2.0, 7.0, 2.0, 1.0, 11.0, 2.0, 2.0, 5.0, 5.0, 1.0, 1.0]` | Ordered settings for the preprocessing operations in the bank. |
| `pls_components` | `int_array` | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]` | Candidate numbers of PLS components. The default is 1 to 15, the range of the AOM paper for AOM-PLS. In this default list, counts that the smallest training fold or the number of wavelengths cannot carry are left out. Any other list is used as given, and a count that is too large is refused. Up to release 1.10 the default was 2 components. Minimum `1`. |
| `cv` | `int` | `5` | Number of validation folds used to compare calibration candidates. Minimum `2`. |
| `block_scaling` | `enum` | `"rms"` | Scale each preprocessing view by its calibration RMS before concatenation, or keep its original magnitude. Values are `rms`, `none`. |
| `center_x` | `bool` | `true` | Subtract calibration predictor means before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |

## Explanations

### Bibliographic source

No publication specifies this ABI-2 superblock wrapper; it composes the AOM-PLS family. Beurier, G. et al. (2026). *AOM-PLS / POP-PLS* paper companion, arXiv:2605.13587, https://arxiv.org/abs/2605.13587. The product variants below are implementation-specific extensions; the paper does not by itself specify their ABI-2 orchestration.

### Mathematical principle

For $B$ declared operators, form outputs $Z_b\in\mathbb{R}^{n\times p}$ and concatenate $Z=[Z_1|\cdots|Z_B]\in\mathbb{R}^{n\times Bp}$. Columns are centered and each block can be RMS-scaled before PLS is fitted on $Z$; the component-count grid is evaluated fold-locally and the selected head is refit on the full training rows.

### Appropriate uses

Multi-block spectroscopy where distinct preprocessing branches are intentionally retained as model inputs.

### Limits and validation

Block construction changes the feature geometry and can overweight blocks with more columns. Centering, RMS scaling, and component selection must be fold-local; raw-space fold-back is only valid for the declared strict-linear branches.

### Implementation

`n4m.compose.aom_superblock.aom_pls_superblock` and `AOMPLSSuperblock`; no standalone C ABI symbol.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

## Qualification

The primary reference uses sklearn PLSRegression on stacked identity and finite difference (composed stock primitives).
One component, unscaled identity and central difference blocks.

## Catalog note

Native AOM-PLS superblock over strict-linear single-operator AOM views (core fit_aom_superblock). It concatenates the operator outputs with train-fold centering and optional block RMS scaling, selects the PLS component count by train-fold CV, fits the native moment/materialized PLS final fit, and folds the final superblock coefficients back to original-input input_coefficients plus intercept (affine N4MM state). It excludes row-reference-dependent preprocessing, nonlinear lifts and dataset/source routing.

_Timing benchmark_: `benchmarks/cross_binding/bench_aom_pls_superblock_timing.py`


_See also_: [methods index](index.md).