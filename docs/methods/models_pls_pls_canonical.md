# `pls_canonical` — n4m.estimators.regression.latent.pls_canonical

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.pls_canonical` · _Catalog id_: `models.pls.pls_canonical`

## API surface

**C ABI (ABI 2):** [`n4m_model_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/n4m.h#L437). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PLSCanonical(*, n_components=2, solver='nipals', center_x=True, scale_x=True, center_y=True, scale_y=True, max_iter=500, tol=1e-06)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4889).

```python
from n4m.roles import PLSCanonical

model = PLSCanonical()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pls_canonical(n_components = 2L, solver = "nipals", center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = TRUE, max_iter = 500L, tol = 1e-06)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1383).

```r
library(n4m)
spec <- n4m_pls_canonical()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.pls_canonical');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`PLSCanonical.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5271).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PLSCanonical();
let predictions, transformed;
try {
  model.fit(X_train, y_train);
  predictions = model.predict(X_new);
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
let id = "models.pls.pls_canonical";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of paired directions. Use one for a single response. Minimum `1`. |
| `solver` | `enum` | `"nipals"` | NIPALS iterates the weights. SVD takes a singular pair at every deflation step. Values are `nipals`, `svd`. |
| `center_x` | `bool` | `true` | Subtract training means from X. |
| `scale_x` | `bool` | `true` | Scale each centered X column to unit sample variance. Without centering use the norm rule below. |
| `center_y` | `bool` | `true` | Subtract training means from Y. |
| `scale_y` | `bool` | `true` | Apply the same column scaling rule to Y. |
| `max_iter` | `int` | `500` | Maximum NIPALS iterations per component. Minimum `1`. |
| `tol` | `double` | `1e-06` | Positive stopping threshold for the squared change in X weights in NIPALS. Minimum `0`. |

## Explanations

### Bibliographic source

Lafaye de Micheaux, Liquet and Sutton (2019). PLS for Big Data. [DOI](https://doi.org/10.1214/19-SS125). See the two-block methods in section 2.

### Mathematical principle

Mode A uses the leading singular pair of the current cross-product. Each block loses the variation
explained by its own score. The next component therefore depends on both deflations.

Let $X$ and $Y$ have $n$ matched rows and $p$ and $q$ columns. For block $A$ let $\mu_A$ be
its row of training column means and $D_A$ the diagonal matrix of sample standard deviations.
With centering off use zero means and scale each column by its norm divided by $\sqrt{n-1}$.
With scaling off use the identity. Define
$A_s=(A-\mu_A)D_A^{-1}$, subtracting the row from every observation.

Start with residuals $E=X_s$ and $F=Y_s$. At each of $k$ steps let $w,v$ be the leading
left and right singular vectors of $E^\top F$. Form scores $t=Ew$ and $u=Fv$ and loadings

$$
a=E^\top t/(t^\top t),\qquad b=F^\top u/(u^\top u),\qquad
E\leftarrow E-ta^\top,\qquad F\leftarrow F-ub^\top.
$$

Collect $w,a,b$ as columns of $W,P,Q$ in extraction order. The rotation is
$R=W(P^\top W)^{-1}$. A new row $x$ gives scores $z=(x-\mu_X)D_X^{-1}R$
and prediction $\hat y=\mu_Y+zQ^\top D_Y$.

### Appropriate uses

Extract paired directions of high covariance and predict a second block from the first.

Use canonical PLS when two instruments or assays measure the same samples and both blocks should
influence the latent structure symmetrically. Check prediction error against ordinary PLS regression
on held-out samples. A direction shared by the instruments can carry little predictive information.

### Limits and validation

Require $1\le k\le\min(n,p,q)$ and enough residual variation for every component. Refit both
blocks inside each fold. NIPALS can fall back to the dominant singular pair if iteration fails
or stops far from that direction. On 12 unseen rows with three responses, both solvers with and
without scaling agreed with scikit-learn within $5.93\times10^{-13}$ for predictions and
$3.47\times10^{-13}$ for scores in maximum absolute error.

### Implementation

The PLS model adapter calls n4m_model_fit with canonical deflation. NIPALS is the default. The SVD solver recomputes a singular pair at each step. The saved N4ME contains an N4MM model.

The reference is scikit-learn 1.9.1 PLSCanonical (BSD-3-Clause). Map solver to algorithm and
set both scale flags to its scale option. The R functions [plsdepot plsca](https://rdrr.io/cran/plsdepot/man/plsca.html)
and [mixOmics pls](https://rdrr.io/bioc/mixOmics/man/pls.html) in canonical mode also treat the
blocks symmetrically. Prediction here uses the scikit-learn loading convention.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp and the [scikit-learn reference](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L660).

## Qualification

Primary reference: sklearn.cross_decomposition.PLSCanonical 1.9.1.
Held-out predictions with symmetric deflation, NIPALS or SVD, centered blocks with or without scaling.

[Package source or manual](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L660)

PCG64 seed 37, 48 calibration and 12 held-out rows, three responses, scaled and unscaled blocks, NIPALS and SVD.
Held-out predictions.

Maximum absolute error 5.924e-13. Elementwise atol 1e-12 + rtol 1e-10.
`bindings/python/tests/test_estimator_roles.py:test_pls_canonical_reference`

## Catalog note

Mode A with symmetric deflation and a choice of NIPALS or SVD.


_See also_: [methods index](index.md).