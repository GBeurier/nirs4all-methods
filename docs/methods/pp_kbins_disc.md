# `pp_kbins_disc` — Per-feature integer k-bin discretization

_Group_: **Preprocessing** · _C ABI_: `n4m_transform_kbins_discretizer_*`

## Description

Per-column integer binning using uniform or quantile edges.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_bins` | `int` | `5` | Requested number of intervals per fitted feature. Minimum `2`. |
| `strategy` | `enum` | `"uniform"` | Uniform widths, quantiles or Lloyd clustering from uniform midpoints. Kmeans rejects empty clusters and splits at adjacent centre midpoints. Values are `uniform`, `quantile`, `kmeans`. |
| `encode` | `enum` | `"ordinal"` | Return bin indices or a dense indicator matrix in feature order. Each block contains the bins remaining after edge deduplication. Values are `ordinal`, `onehot`. |
| `return_centers` | `bool` | `false` | Expose fitted bin_centers, bin_edges and bin_offsets. For feature j and a valid ordinal c, the representative is bin_centers[bin_offsets[j] + c] and the bin goes from bin_edges[bin_offsets[j] + j + c] to the next value. These are the edges that transform compares with, to the bit. The edges between the first and the last of a feature are the cut points of range_discretizer. A constant feature has one bin, and its value twice. |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_kbins_discretizer_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L59) · [`n4m_transform_kbins_discretizer_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L62) · [`n4m_transform_kbins_discretizer_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L63) · [`n4m_transform_kbins_discretizer_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L65) · [`n4m_transform_kbins_discretizer_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/resampling.h#L67). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`IntegerKBinsDiscretizer(*, n_bins=5, strategy='uniform', encode='ordinal', return_centers=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6414).

```python
from n4m.roles import IntegerKBinsDiscretizer

model = IntegerKBinsDiscretizer()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_kbins_discretizer(n_bins = 5L, strategy = "uniform", encode = "ordinal", return_centers = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1667).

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

**JavaScript / WASM (source-verified):** [`IntegerKBinsDiscretizer.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6939).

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

No single canonical paper: this is uniform or empirical-quantile scalar quantization. Scikit-learn documents the corresponding estimator at https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html.

### Mathematical principle

Fit computes `n_bins + 1` edges independently for every column, either equally spaced between its extrema or at empirical quantiles. Transform replaces each value by the integer bin index selected by those stored edges.

### Appropriate uses

Robust coarse encoding for threshold models or exploratory analyses where continuous amplitude resolution is unnecessary.

### Limits and validation

Quantization discards within-bin information; quantile edges can collapse with ties and all edges are training-data dependent. It is rarely appropriate before models that exploit smooth spectral geometry. Fit refuses NaN and infinite values; transform refuses NaN.

### Implementation

`n4m.transform.resampling.IntegerKBinsDiscretizer` calls `n4m_transform_kbins_discretizer_*`; fitting and integer encoding are in `resampling/kbins_discretizer.c`.

The ABI-2 implementation is the `n4m_transform_kbins_discretizer_*` lifecycle in libn4m.

### Sources and provenance

https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/kbins_discretizer.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)