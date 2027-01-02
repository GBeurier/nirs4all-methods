# `pp_flex_pca` — Flexible principal component analysis

_Group_: **Feature extraction** · _C ABI_: `n4m_decomposition_flexible_pca_*`

## Description

Compress correlated wavelengths into scores that explain a chosen amount of calibration variation.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `double` | `5.0` | Values of 1 or more give a count, rounded down and capped at the smaller matrix dimension. Values strictly between 0 and 1 give the fraction of variance to retain. Zero is invalid. |
| `whiten` | `bool` | `false` | Rescale scores to unit training sample variance. Requires nonzero retained singular values. |
| `svd_solver` | `enum` | `"auto"` | Use automatic decomposition or a full compact SVD. Whitening always uses the full decomposition. Values are `auto`, `full`. |

## API and bindings

**C ABI:** [`n4m_decomposition_flexible_pca_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L37) · [`n4m_decomposition_flexible_pca_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L39) · [`n4m_decomposition_flexible_pca_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L40) · [`n4m_decomposition_flexible_pca_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L45) · [`n4m_decomposition_flexible_pca_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L47) · [`n4m_decomposition_flexible_pca_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L42). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FlexiblePCA(*, n_components=5, whiten=False, svd_solver='auto')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6561).

```python
from n4m.roles import FlexiblePCA

model = FlexiblePCA()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_flexible_pca(n_components = 5.0, whiten = FALSE, svd_solver = "auto")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1689).

```r
library(n4m)
spec <- n4m_flexible_pca()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.feature_selection.flexible_pca');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`FlexiblePCA.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L7016).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FlexiblePCA();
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
let id = "preprocessing.feature_selection.flexible_pca";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Pearson (1901), *On Lines and Planes of Closest Fit to Systems of Points in Space*, Philosophical Magazine 2, 559–572, https://doi.org/10.1080/14786440109462720.

### Mathematical principle

After column centering, compact SVD gives $X_c=U\Sigma V^T$ and scores $T=U_k\Sigma_k$. `n_components` is interpreted either as an integer count or as a target cumulative explained-variance fraction.

### Appropriate uses

Unsupervised compression, visualization, noise reduction, or a fixed latent feature stage before regression.

### Limits and validation

PCA maximizes variance rather than relevance to a response, is scale-sensitive, and requires fold-local fitting. A variance threshold may choose different dimensions across folds.

### Implementation

Whitening divides each retained score by its training sample standard deviation. A zero singular value cannot be whitened.

### Sources and provenance

https://doi.org/10.1080/14786440109462720; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/feature_selection/flexible_pca.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)