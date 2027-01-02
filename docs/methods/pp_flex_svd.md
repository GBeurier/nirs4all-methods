# `pp_flex_svd` — Flexible truncated singular-value decomposition

_Group_: **Feature extraction** · _C ABI_: `n4m_decomposition_flexible_svd_*`

## Description

Represent spectra with a reduced set of singular-vector scores estimated from the calibration data.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `double` | `5.0` | Values of 1 or more give a count, rounded down and capped at the smaller matrix dimension. Values strictly between 0 and 1 give the fraction of variance to retain. Zero is invalid. |
| `sign_orientation` | `enum` | `"left"` | Make the largest-magnitude entry of each left or right singular vector positive, using the first entry at a tie. Values are `left`, `right`. |
| `algorithm` | `enum` | `"auto"` | Auto uses shape-dependent dispatch. Full uses compact SVD. Randomized requires an integer rank and adds up to eight sketch columns. Values are `auto`, `full`, `randomized`. |
| `n_iter` | `int` | `2` | Number of subspace power iterations for the randomized range finder. Minimum `0`. |
| `random_state` | `int` | `0` | Seed for the deterministic uniform random test matrix. Different generators need not yield identical bases. Minimum `0`. |

## API and bindings

**C ABI:** [`n4m_decomposition_flexible_svd_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L52) · [`n4m_decomposition_flexible_svd_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L54) · [`n4m_decomposition_flexible_svd_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L55) · [`n4m_decomposition_flexible_svd_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L60) · [`n4m_decomposition_flexible_svd_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L62) · [`n4m_decomposition_flexible_svd_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L57). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FlexibleSVD(*, n_components=5, sign_orientation='left', algorithm='auto', n_iter=2, random_state=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6498).

```python
from n4m.roles import FlexibleSVD

model = FlexibleSVD()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_flexible_svd(n_components = 5.0, sign_orientation = "left", algorithm = "auto", n_iter = 2L, random_state = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1675).

```r
library(n4m)
spec <- n4m_flexible_svd()
fit <- n4m_estimator_fit(spec, X_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'preprocessing.feature_selection.flexible_svd');
model = n4m.RolePipeline({step});
model.fit(X_train, []);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order.

**JavaScript / WASM (source-verified):** [`FlexibleSVD.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6984).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.FlexibleSVD();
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
let id = "preprocessing.feature_selection.flexible_svd";
let inputs = FitInputs::new(x);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Keep the same column order for new samples in x_new.

## Explanations

### Bibliographic source

Eckart & Young (1936), *The approximation of one matrix by another of lower rank*, Psychometrika 1, 211–218, https://doi.org/10.1007/BF02288367.

### Mathematical principle

Compact SVD factorizes the uncentered input as $X=U\Sigma V^T$ and emits the first $k$ coordinates $XV_k$. A parameter at least one is truncated to an integer rank; a parameter in $(0,1)$ selects the smallest rank reaching that fraction of total column variance using the projected-component variance ratios. The default `sign_orientation=left` makes the largest-magnitude element of the left singular vector positive. `sign_orientation=right` uses the first largest-magnitude element of the right vector, the scikit-learn TruncatedSVD convention.

### Appropriate uses

Low-rank compression when retaining the mean direction is intentional and rank should be chosen directly or from a variance target.

### Limits and validation

Uncentered SVD can devote its first direction to mean offset and is scale-sensitive. The fractional criterion is based on projected variance rather than simply squared singular-value energy, and fitting must remain inside validation folds.

### Implementation

Use `n4m.roles.FlexibleSVD` in Python or `n4m_flexible_svd` in R to set `sign_orientation`. The factorization and transform are in `flexible_svd.c`.

### Sources and provenance

https://doi.org/10.1007/BF02288367; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/feature_selection/flexible_svd.c

## Qualification

Comparison with [sklearn.decomposition.TruncatedSVD (direct scores) 1.9.1](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html).

For the comparison, set `sign_orientation="right"` and use an integer rank with well-separated singular values.


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)