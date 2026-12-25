# `group_sparse_pls` — Group PLS (gPLS, Liquet et al. 2016)

_Group_: **Sparse** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

Group PLS (gPLS)

> **Registry note** — The role and direct bindings fit the gPLS of Liquet et al. (2016), as R sgPLS::gPLS: whole groups are selected inside every latent weight. The historical C symbol with group_lambda returns N4M_ERR_UNSUPPORTED. Use n4m_estimators_group_sparse_pls_fit_v2 with keep_groups.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `keep_groups` | `int_array` | `[0]` | Counts of groups retained per component. Zero retains all groups, so the default array containing zero imposes no group restriction. Minimum `0`. |
| `mode` | `enum` | `"regression"` | Deflate the response using the predictor score for regression or using its own score for canonical extraction. Values are `regression`, `canonical`. |
| `scale` | `bool` | `true` | Standardize calibration predictor columns before evaluating group scores. |
| `max_iter` | `int` | `500` | Maximum iterations for iterative solvers. Minimum `1`. |
| `tol` | `double` | `1e-06` | Convergence tolerance for iterative solvers (NIPALS / power-iteration). Minimum `0.0`. |

## Explanations

### Bibliographic source

Liquet, B., Lafaye de Micheaux, P., Hejblum, B. P. & Thiébaut, R. (2016). *Group and sparse group partial least square approaches applied in genomics context*. Bioinformatics 32(1), 35--42. DOI [10.1093/bioinformatics/btv535](https://doi.org/10.1093/bioinformatics/btv535). It defines gPLS (group selection) and sgPLS (group and within-group selection) by a group-lasso penalty on the PLS weight vectors; this method is gPLS. The record was checked against Crossref.

Group-lasso penalty: Yuan, M. & Lin, Y. (2006). *Model selection and estimation in regression with grouped variables*. Journal of the Royal Statistical Society: Series B 68(1), 49--67. DOI [10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x).

### Mathematical principle

Centre $\mathbf X$ and $\mathbf Y$ and, by default, divide each column by its standard deviation. For component $h$ let $\mathbf Z=\mathbf X_h^\top\mathbf Y_h$ and start from its leading singular vectors $(\mathbf u,\mathbf v)$. Each step forms $\mathbf z=\mathbf Z\mathbf v$, scores every group by $r_g=2\lVert\mathbf z_g\rVert/\sqrt{p_g}$ ($p_g$ its size), takes $\lambda$ as the $(G-k_h)$-th smallest $r_g$ to keep $k_h$ of the $G$ groups ($\lambda=0$ when all are kept), soft-thresholds each group, $\mathbf u_g=\big(1-\tfrac{\lambda}{2}\sqrt{p_g}/\lVert\mathbf z_g\rVert\big)_+\mathbf z_g$ (a factor below $\sqrt{\varepsilon}$ removes the group), and normalises $\mathbf u$; then $\mathbf v=\mathbf Z^\top\mathbf u$ normalised. Steps repeat until $\mathbf u$ moves by at most `tol` (at most `max_iter` steps). This is the group-lasso penalised rank-one approximation of $\mathbf Z$ of Liquet et al. (2016). The score $\mathbf t=\mathbf X_h\mathbf u$ deflates $\mathbf X_{h+1}=\mathbf X_h-\mathbf t\mathbf c^\top$ with $\mathbf c=\mathbf X_h^\top\mathbf t/\mathbf t^\top\mathbf t$; $\mathbf Y$ is deflated by $\mathbf t$ (regression mode) or by its own score $\mathbf Y_h\mathbf v$ (canonical mode). As in `predict.gPLS`, the coefficients are $\mathbf B=\mathbf A(\mathbf C^\top\mathbf A)^{-1}\boldsymbol\beta$ with $\mathbf A$ the weights, $\mathbf C$ the X loadings and $\boldsymbol\beta$ the least-squares fit of the scaled $\mathbf Y$ on the scores, mapped back to the original units.

### Appropriate uses

Group selection with predefined wavelength or variable groups, where whole groups enter or leave each latent component.

### Limits and validation

`keep_groups` fixes the number of X groups kept in each component, so it is a model-selection parameter: choose it, with `n_components`, inside the training folds. By default X and Y are centred and divided by their column standard deviation (divisor $n-1$), as in `sgPLS::gPLS`; with `scale = false` they are centred only and the selection depends on the units of the columns. A constant X column counts as zero and a constant Y column is refused. The fit keeps fewer components than requested when X or Y is used up, which happens in canonical mode after as many components as responses. Groups whose score ties with the threshold are all removed, so fewer than `keep_groups` groups can remain; if every group is removed the fit is refused. The groups of Y (`keepY`, `ind.block.y` of gPLS) are not exposed: every response is kept. `keep_groups` equal to the number of groups (or 0) gives NIPALS PLS2 on the scaled data, which equals SIMPLS for one response only.

Direct held-out prediction with sgPLS 1.8.1 requires the scaled fit. The native role also accepts centered unscaled inputs.

### Implementation

`n4m_estimators_group_sparse_pls_fit_v2` (ABI 2.29; role regressor `GroupSparsePLS`, state `n4mm`; inputs `y` and `feature_groups` required). Parameters: `n_components` (default 2), `keep_groups` (default `[0]`: one value for every component or one per component, 0 keeps every group), `mode` (`regression` or `canonical`), `scale` (default true), `max_iter` (default 500) and `tol` (default $10^{-6}$). `feature_groups` holds one non-negative group id per feature; a group need not be contiguous, since the fit depends on the membership only. The leading singular pair of $\mathbf Z$ is the one-sided Jacobi SVD; $\boldsymbol\beta$ of the scores is a Householder QR least-squares fit. The number of components is capped at $\min(n-1,p)$. The result also holds `iterations`, the number of inner steps of each component. The ABI 1.0 `n4m_estimators_group_sparse_pls_fit` keeps the earlier estimator (SIMPLS on centred data, then one group shrinkage $\mathbf B_g\leftarrow\max(0,1-\lambda/\lVert\mathbf B_g\rVert_F)\mathbf B_g$ of the coefficients), used by the direct `group_sparse_pls_fit` wrappers and by `fused_sparse_pls`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: sgPLS::gPLS + predict.gPLS 1.8.1.
scale=TRUE, contiguous feature groups mapped to ind.block.x, keep_groups mapped to keepX, matching regression or canonical mode.

[Package source or manual](https://rdrr.io/cran/sgPLS/man/predict.html)

scale=TRUE, contiguous feature groups mapped to ind.block.x, keep_groups mapped to keepX, matching regression or canonical mode.
Held-out predictions.

14 direct cells pass, maximum absolute 8.44e-15 and relative 1.54e-13. The four reconstructed unscaled predictions are removed. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_group_sparse_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L230) · [`n4m_estimators_group_sparse_pls_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L227). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`GroupSparsePLS(*, n_components=2, keep_groups=(0,), mode='regression', scale=True, max_iter=500, tol=1e-06)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5145).

```python
from n4m.roles import GroupSparsePLS

model = GroupSparsePLS()
model.fit(X_train, y_train, feature_groups=feature_groups)
predictions = model.predict(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Assign a group code to each column. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_group_sparse_pls(n_components = 2L, keep_groups = c(0L), mode = "regression", scale = TRUE, max_iter = 500L, tol = 1e-06)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1417).

```r
library(n4m)
spec <- n4m_group_sparse_pls()
fit <- n4m_estimator_fit(spec, X_train, y = y_train, feature_groups = feature_groups)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give a group ID for each column.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.sparse.group_sparse_pls');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train, struct('feature_groups', feature_groups));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows. Give a group ID for each column.

**JavaScript / WASM (source-verified):** [`GroupSparsePLS.fit(X_train, y_train, { featureGroups: feature_groups })`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5548).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.GroupSparsePLS();
let predictions;
try {
  model.fit(X_train, y_train, { featureGroups: feature_groups });
  predictions = model.predict(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Put the corresponding measured responses in y_train. Assign a group code to each column. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.sparse.group_sparse_pls";
let inputs = FitInputs::new(x).y(y).feature_groups(&feature_groups);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Use one integer group code per feature. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)