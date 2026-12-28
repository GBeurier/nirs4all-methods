# `pls_svd` — n4m.transform.specialized.pls_svd

_Namespace_: **`n4m.transform.specialized`** · _Fully-qualified_: `n4m.transform.specialized.pls_svd` · _Catalog id_: `models.pls.pls_svd`

## API surface

**C ABI (ABI 2):** [`n4m_model_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/n4m.h#L437). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSSVD(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=True)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5008).

```python
from n4m.roles import PLSSVD

model = PLSSVD()
model.fit(X_train, y_train)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_svd(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1401).

```r
library(n4m)
spec <- n4m_pls_svd()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
transformed <- n4m_estimator_transform(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.pls_svd');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
transformed = model.transform(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`PLSSVD.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5397).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSSVD();
let transformed;
try {
  model.fit(X_train, y_train);
  transformed = model.transform(X_new);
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
let id = "models.pls.pls_svd";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of left singular vectors to keep. Use one for a single response. Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract training means from X. |
| `scale_x` | `bool` | `true` | Scale each centered X column to unit sample variance. Without centering use the norm rule below. |
| `center_y` | `bool` | `true` | Subtract training means from Y. |
| `scale_y` | `bool` | `true` | Apply the same column scaling rule to Y. |

## Explanations

### Bibliographic source

Lafaye de Micheaux, Liquet and Sutton (2019). PLS for Big Data. [DOI](https://doi.org/10.1214/19-SS125). Section 2 describes PLS-SVD.

### Mathematical principle

Compute the singular directions of one cross-product. The two data blocks stay fixed throughout
extraction. Orthogonal weight vectors can still give correlated scores.

The matrices $X$ and $Y$ have $n$ matched rows and $p$ and $q$ columns. For either block $A$
subtract its row of training means $\mu_A$ from every row and divide by its diagonal matrix
$D_A$ of sample standard deviations. Disabled centering uses zero means and disabled scaling
uses the identity. When scaling without centering, each scale is the column norm divided by
$\sqrt{n-1}$. With $A_s=(A-\mu_A)D_A^{-1}$, write

$$
X_s^\top Y_s=U\Sigma V^\top,\qquad Z=(X_{\rm new}-\mu_X)D_X^{-1}U_k.
$$

The columns of $U$ and $V$ are left and right singular vectors. The diagonal of $\Sigma$
lists singular values in decreasing order. The first $k$ columns $U_k$ give one row of
$k$ scores in $Z$ per new spectrum in $X_{\rm new}$.

### Appropriate uses

Project spectra onto axes that covary with a second set of measurements.

Use this supervised transform to extract features for a downstream model. Supply paired X and Y
rows during training. New spectra require only X. Fit the transform inside each validation fold
to keep validation responses out of the projection.

### Limits and validation

Require $1\le k\le\min(n,p,q)$. A vanishing singular value can rule out a component within
this bound. Tied singular values leave the basis ambiguous. Compare subspaces in that case.
Scaled and unscaled scores on 12 unseen rows agreed with scikit-learn within $1.23\times10^{-12}$
in maximum absolute error under the elementwise absolute and relative tolerances.

### Implementation

The PLS adapter saves the rotation in N4MM inside N4ME. The estimator returns X scores only. The affine prediction in the low-level C model and pls4all.sklearn is a Methods extension.

The reference is scikit-learn 1.9.1 PLSSVD.transform(X) (BSD-3-Clause). Its optional Y scores
require Y at transformation time. The Methods role returns X scores only. The R package
[plsdepot](https://rdrr.io/cran/plsdepot/man/interbat.html) documents the related inter-battery analysis.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp and the [scikit-learn reference](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L903).

## Qualification

Primary reference: sklearn.cross_decomposition.PLSSVD 1.9.1.
X scores from a single cross-product SVD, centered blocks with or without scaling.

[Package source or manual](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L903)

PCG64 seed 37, 48 calibration and 12 held-out rows, three responses, scaled and unscaled blocks.
Held-out X scores.

Maximum absolute error 1.23e-12. Elementwise atol 1e-12 + rtol 1e-10.
`bindings/python/tests/test_estimator_roles.py:test_pls_svd_reference`

## Catalog note

Supervised projection onto the left singular vectors of the cross-product. The role returns X scores only.


_See also_: [methods index](index.md).