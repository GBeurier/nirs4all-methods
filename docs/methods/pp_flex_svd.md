# `pp_flex_svd` — Flexible truncated singular-value decomposition

_Group_: **Feature extraction** · _C ABI_: `n4m_decomposition_flexible_svd_*`

## Description

SVD with integer component selection.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `double` | `5.0` | Integer projection rank or a fraction of projected calibration variance to retain. Minimum `0.0`. |
| `sign_orientation` | `enum` | `"left"` | Make the largest-magnitude entry of each left or right singular vector positive, using the first entry at a tie. Values are `left`, `right`. |
| `algorithm` | `enum` | `"auto"` | Auto uses shape-dependent dispatch. Full uses compact SVD. Randomized requires an integer rank and adds up to eight sketch columns. Values are `auto`, `full`, `randomized`. |
| `n_iter` | `int` | `2` | Number of subspace power iterations for the randomized range finder. Minimum `0`. |
| `random_state` | `int` | `0` | Seed for the deterministic uniform random test matrix. Different generators need not yield identical bases. Minimum `0`. |

## API and bindings

**C ABI (ABI 2):** [`n4m_decomposition_flexible_svd_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L52) · [`n4m_decomposition_flexible_svd_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L54) · [`n4m_decomposition_flexible_svd_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L55) · [`n4m_decomposition_flexible_svd_is_fitted`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L60) · [`n4m_decomposition_flexible_svd_output_cols`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L62) · [`n4m_decomposition_flexible_svd_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/decomposition.h#L57). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`FlexibleSVD(*, n_components=5, sign_orientation='left', algorithm='auto', n_iter=2, random_state=0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L6186).

```python
from n4m.roles import FlexibleSVD

model = FlexibleSVD()
model.fit(X_train)
transformed = model.transform(X_new)
```

Use one sample per row. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_flexible_svd(n_components = 5.0, sign_orientation = "left", algorithm = "auto", n_iter = 2L, random_state = 0L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1621).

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

**JavaScript / WASM (source-verified):** [`FlexibleSVD.fit(X_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L6710).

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

The ABI-2 implementation is the `n4m_decomposition_flexible_svd_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1007/BF02288367; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/feature_selection/flexible_svd.c

## Qualification

Primary reference: sklearn.decomposition.TruncatedSVD (direct scores) 1.9.1.
Integer component count below the smaller matrix dimension, separated singular values and a separated largest-magnitude loading in each retained right singular vector. Native sign_orientation=right. Fractional retention uses a native analytic witness.

[Package source or manual](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)

scikit-learn 1.9.1 TruncatedSVD with algorithm=arpack, tol=0 and random_state=20. All three direct signed held-out comparisons pass at atol 1e-12 and rtol 1e-10, with max absolute 1.20e-14 and max relative 8.82e-14.

- Secondary: ml-matrix SingularValueDecomposition 6.15.1 (`equivalent-on-domain`). Uncentered leading two right singular directions, sign-aligned scores.

- Secondary: Octave svd 10.3.0 (`equivalent-on-domain`). Two uncentered sign-aligned scores.

- Secondary: base::svd 4.3.3 (`equivalent-on-domain`). Two uncentered sign-aligned scores.

- Secondary: numpy linalg.svd 2.4.6 (`equivalent-on-domain`). Two uncentered sign-aligned scores.

Right-vector orientation with ARPACK at tol=0 and random_state=20. Gaussian (18, 8), (8, 18) and (24, 12) calibration matrices retain 3, 2 and 4 separated components respectively.
Complete held-out array.

All three signed held-out comparisons pass at elementwise atol 1e-12 + rtol 1e-10 (1.20e-14 max absolute, 8.82e-14 max relative).
`benchmarks/cross_binding/tests/test_s20b_published.py:test_integer_svd`

A diagonal variance spectrum with a retention target of 0.8.
One component with the known scores up to sign.

Exact comparison or explicit floating-point tolerance in the witness.
`bindings/python/tests/test_s20b_analytic_witnesses.py:test_fractional_svd_retains_only_the_dominant_variance_axis`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)