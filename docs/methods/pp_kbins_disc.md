# `pp_kbins_disc` — Per-feature integer k-bin discretization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_kbins_discretizer_*`

## Description

Summarize continuous values using bins learned separately for each wavelength or covariate.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_bins` | `int` | `5` | Requested number of intervals per fitted feature. Minimum `2`. |
| `strategy` | `enum` | `"uniform"` | Choose equal widths, empirical quantiles or one-dimensional k-means. Values are `uniform`, `quantile`, `kmeans`. |
| `encode` | `enum` | `"ordinal"` | Return bin indices or a dense indicator matrix in feature order. Each block contains the bins remaining after edge deduplication. Values are `ordinal`, `onehot`. |
| `return_centers` | `bool` | `false` | Expose fitted bin_centers, bin_edges and bin_offsets. For feature j and a valid ordinal c, the representative is bin_centers[bin_offsets[j] + c] and the bin goes from bin_edges[bin_offsets[j] + j + c] to the next value. These are the edges that transform compares with, to the bit. The edges between the first and the last of a feature are the cut points of range_discretizer. A constant feature has one bin, and its value twice. |

## API and bindings

**C ABI:** [`n4m_transform_kbins_discretizer_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L59) · [`n4m_transform_kbins_discretizer_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L62) · [`n4m_transform_kbins_discretizer_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L63) · [`n4m_transform_kbins_discretizer_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L65) · [`n4m_transform_kbins_discretizer_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L67). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IntegerKBinsDiscretizer(*, n_bins=5, strategy='uniform', encode='ordinal', return_centers=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6599).

```python
from n4m.roles import IntegerKBinsDiscretizer

model = IntegerKBinsDiscretizer()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kbins_discretizer(n_bins = 5L, strategy = "uniform", encode = "ordinal", return_centers = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1703).

```r
library(n4m)
spec <- n4m_kbins_discretizer()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.resampling.kbins_discretizer');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`IntegerKBinsDiscretizer.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7114).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.IntegerKBinsDiscretizer();
let transformed;
try {
  model.fit(X_train);
  transformed = model.transform(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "preprocessing.resampling.kbins_discretizer";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

For uniform, quantile and one-dimensional k-means binning, see [KBinsDiscretizer in scikit-learn 1.9.1](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html).

### Mathematical principle

Fit bin edges independently in each column. Use equal widths, empirical quantiles or midpoints between adjacent centres of a one-dimensional k-means fit. Transform values using the stored edges.

### Appropriate uses

Robust coarse encoding for threshold models or exploratory analyses where continuous amplitude resolution is unnecessary.

### Limits and validation

Ties can collapse quantile bins. With `strategy="kmeans"`, skewed columns often leave an initial cluster empty and the fit fails. Reduce `n_bins` or use `quantile`.

### Implementation

An observation equal to an interior edge enters the upper bin. Store the fitted edges and reuse them on new rows.

### Sources and provenance

https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/kbins_discretizer.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)