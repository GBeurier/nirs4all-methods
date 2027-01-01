# `lw_pls` — Locally weighted PLS (LW-PLS)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Fit a calibration local to each query spectrum using similarity to the training spectra.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `n_neighbors` | `int` (required) | `—` | In `knn` mode, the number of training rows used for each sample, all with the same weight. In `weighted` mode, all rows are used and it acts only when `lambda_in_similarity` is 0. Minimum `2`. |
| `mode` | `enum` | `"weighted"` | Fit all rows with distance-dependent weights or fit only the nearest rows. Values are `weighted`, `knn`. |
| `lambda_in_similarity` | `double` | `1.0` | Localization in the weight exp(−distance / sample SD / lambda). A smaller value gives a more local model. The default 1 is the one of R `lwpls`; 0 takes max(1, n_neighbors / 2). Minimum `0`. |

## Explanations

### Bibliographic source

Kim, S., Kano, M., Nakagawa, H. & Hasebe, S. (2011). *Estimation of active pharmaceutical ingredients content using locally weighted partial least squares and statistical wavelength selection*. International Journal of Pharmaceutics 421(2), 269--274. DOI [10.1016/j.ijpharm.2011.10.007](https://doi.org/10.1016/j.ijpharm.2011.10.007). The similarity weight $\exp(-d_i/(\sigma_d\phi))$ used below is quoted from the documentation of the R package `lwpls` 0.3.0, which attributes the method to this paper and credits H. Kaneko's reference LW-PLS implementation; the paper itself was not read for this page.

Comparison of the two strategies of locally weighted PLS (weights on every calibration row, and weights on preselected nearest neighbours only): Lesnoff, M., Metz, M. & Roger, J.-M. (2020). *Comparison of locally weighted PLS strategies for regression and discrimination on agronomic NIR data*. Journal of Chemometrics 34(5), e3209. DOI [10.1002/cem.3209](https://doi.org/10.1002/cem.3209).

Reference package: Goueguel, C. L. (2026). *lwpls: locally-weighted partial least squares for 'tidymodels'*. R package version 0.3.0, <https://CRAN.R-project.org/package=lwpls>. The article records were checked against Crossref; the package citation is the output of R `citation("lwpls")`.

### Mathematical principle

For a query $\mathbf x_q$ and each of the $m$ training rows, the Euclidean distance $d_i=\lVert\mathbf x_i-\mathbf x_q\rVert$ is computed on the rows as given. The weights are $\omega_i=\exp\!\big(-d_i/(s_d\,\phi)\big)$, where $s_d$ is the sample standard deviation (divisor $m-1$) of the $m$ distances (taken as 1 if it is zero or not finite) and $\phi$ is `lambda_in_similarity`, 1 by default; for the value 0, $\phi=\max(1,n_{\mathrm{nn}}/2)$ with $n_{\mathrm{nn}}$ = `n_neighbors`. If $\sum_i\omega_i\le10^{-10}$ the weights use $d_i-\min_j d_j$, which gives the same model. A weighted PLS1 regression is then fitted per response on all rows: weighted means $\bar{\mathbf x}_\omega$ and $\bar y_\omega$ centre the data (and the query), and for $a=1,\dots,k$ $\mathbf w_a\propto\mathbf X_c^\top\mathrm{diag}(\omega)\mathbf y_c$, $\mathbf t_a=\mathbf X_c\mathbf w_a$, $\mathbf p_a=\mathbf X_c^\top\mathrm{diag}(\omega)\mathbf t_a/(\mathbf t_a^\top\mathrm{diag}(\omega)\mathbf t_a)$, $q_a=\mathbf y_c^\top\mathrm{diag}(\omega)\mathbf t_a/(\mathbf t_a^\top\mathrm{diag}(\omega)\mathbf t_a)$, followed by deflation of $\mathbf X_c$, $\mathbf y_c$ and the centred query. The prediction is $\bar y_\omega+\sum_a t_{q,a}\,q_a$ with $t_{q,a}=\mathbf x_{q,c}^\top\mathbf w_a$ at each deflation step. A model is fitted for every query, which is what makes the method local.

In `knn` mode the columns of X are standardized with the training means and sample standard deviations, the `n_neighbors` training rows nearest to the standardized query in squared Euclidean distance are selected, and an ordinary unweighted PLS regression with centred and scaled X and Y and `n_components` components is fitted to them and applied to the query. This mode follows no cited publication.

For Euclidean distances $d_i$ from a query to calibration row $i$, let $s_d$ be the sample standard deviation of distances, $\phi$ the localization and $k$ the neighbour count. Weighted mode uses all training rows with weights proportional to $\exp[-d_i/(s_d\phi)]$ when distance variability is nonzero. Nearest-neighbour mode fits only the $k$ closest rows.

### Appropriate uses

Fit a calibration local to each query spectrum using similarity to the training spectra.

Use when the training set covers the neighbourhood of each query. The weighted fit uses all rows and distances in the supplied units. The nearest-neighbour fit standardizes X before selecting rows. Each query requires a new fit.

### Limits and validation

Compare weighted fits with R lwpls 0.3.0 on matching distances and bandwidths. Direct agreement with the algorithm of Kim et al. (2011) has not been verified.

### Implementation

The weighted calculation fits one model per response using the same distances. The nearest-neighbour calculation gives the selected rows equal weight.

### Sources and provenance

Current implementation: [cpp/src/core/lw_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/lw_pls.cpp).

## Qualification

Comparison with [lwpls::lwpls_fit](https://doi.org/10.1016/j.ijpharm.2011.10.007).


### API and bindings

**C ABI:** [`n4m_estimators_lw_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L394). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`LWPLS(*, n_components=2, n_neighbors=None, mode='weighted', lambda_in_similarity=1)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4342).

```python
from n4m.roles import LWPLS

model = LWPLS(n_neighbors=10)
model.fit(X_train, y_train)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_lw_pls(n_components = 2L, n_neighbors = NULL, mode = "weighted", lambda_in_similarity = 1.0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1287).

```r
library(n4m)
spec <- n4m_lw_pls(n_neighbors = 10)
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.local.lw_pls');
step.params = struct('n_neighbors', 10);
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`LWPLS.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L4678).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.LWPLS({ n_neighbors: 10 });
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
use n4m::roles::{Estimator, FitInputs, Params};

let ctx = Context::new()?;
let id = "models.local.lw_pls";
let inputs = FitInputs::new(x).y(y);
let mut params = Params::new(&ctx, id)?;
params.set_int("n_neighbors", 10)?;
let mut model = Estimator::new(&ctx, id, Some(&params))?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)