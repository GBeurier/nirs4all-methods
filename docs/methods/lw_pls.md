# `lw_pls` — Locally weighted PLS (LW-PLS)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-08`

## Description

LW-PLS — Locally-weighted PLS

> **Registry note** — The Gaussian-weighted mode is compared with R `lwpls::lwpls_fit` 0.3.0 (Kim et al. 2011); the nearest-neighbour mode (`mode = knn`) has no independent reference.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `3` | registry benchmark cell value |
| `n_neighbors` | `int` | `30` | registry benchmark cell value |

## Explanations

### Bibliographic source

Kim, S., Kano, M., Nakagawa, H. & Hasebe, S. (2011). *Estimation of active pharmaceutical ingredients content using locally weighted partial least squares and statistical wavelength selection*. International Journal of Pharmaceutics 421(2), 269--274. DOI [10.1016/j.ijpharm.2011.10.007](https://doi.org/10.1016/j.ijpharm.2011.10.007). The similarity weight $\exp(-d_i/(\sigma_d\phi))$ used below is quoted from the documentation of the R package `lwpls` 0.3.0, which attributes the method to this paper and credits H. Kaneko's reference LW-PLS implementation; the paper itself was not read for this page.

Comparison of the two strategies of locally weighted PLS (weights on every calibration row, and weights on preselected nearest neighbours only): Lesnoff, M., Metz, M. & Roger, J.-M. (2020). *Comparison of locally weighted PLS strategies for regression and discrimination on agronomic NIR data*. Journal of Chemometrics 34(5), e3209. DOI [10.1002/cem.3209](https://doi.org/10.1002/cem.3209).

Reference package: Goueguel, C. L. (2026). *lwpls: locally-weighted partial least squares for 'tidymodels'*. R package version 0.3.0, <https://CRAN.R-project.org/package=lwpls>. The article records were checked against Crossref; the package citation is the output of R `citation("lwpls")`.

### Mathematical principle

For a query $\mathbf x_q$ and each of the $m$ training rows, the Euclidean distance $d_i=\lVert\mathbf x_i-\mathbf x_q\rVert$ is computed on the rows as given. The weights are $\omega_i=\exp\!\big(-d_i/(s_d\,\phi)\big)$, where $s_d$ is the sample standard deviation (divisor $m-1$) of the $m$ distances (taken as 1 if it is zero or not finite) and $\phi=\max(1,n_{\mathrm{nn}}/2)$ with $n_{\mathrm{nn}}$ = `n_neighbors`. If $\sum_i\omega_i\le10^{-10}$ the weights are replaced by $1/m$. A weighted PLS1 regression is then fitted per response on all rows: weighted means $\bar{\mathbf x}_\omega$ and $\bar y_\omega$ centre the data (and the query), and for $a=1,\dots,k$ $\mathbf w_a\propto\mathbf X_c^\top\mathrm{diag}(\omega)\mathbf y_c$, $\mathbf t_a=\mathbf X_c\mathbf w_a$, $\mathbf p_a=\mathbf X_c^\top\mathrm{diag}(\omega)\mathbf t_a/(\mathbf t_a^\top\mathrm{diag}(\omega)\mathbf t_a)$, $q_a=\mathbf y_c^\top\mathrm{diag}(\omega)\mathbf t_a/(\mathbf t_a^\top\mathrm{diag}(\omega)\mathbf t_a)$, followed by deflation of $\mathbf X_c$, $\mathbf y_c$ and the centred query. The prediction is $\bar y_\omega+\sum_a t_{q,a}\,q_a$ with $t_{q,a}=\mathbf x_{q,c}^\top\mathbf w_a$ at each deflation step. A model is fitted for every query, which is what makes the method local.

In `knn` mode the columns of X are standardized with the training means and sample standard deviations, the `n_neighbors` training rows nearest to the standardized query in squared Euclidean distance are selected, and an ordinary unweighted PLS regression with centred and scaled X and Y and `n_components` components is fitted to them and applied to the query. This mode follows no cited publication and has no independent reference.

### Appropriate uses

Local nonlinear calibration where each query is well represented by nearby calibration samples.

### Limits and validation

Each query gets a separate weighted model, and the fitted state is the training set, so prediction cost grows with the number of training rows. Distance scaling, the bandwidth and poor neighbourhood coverage can dominate predictions. In `weighted` mode the distances use the rows as given, so the caller must scale the columns; `n_neighbors` only sets the bandwidth and has to lie between `n_components` + 1 and the number of training rows. If all weights are negligible the fit falls back to uniform weights. Several responses are fitted one at a time with the same weights.

Reference implementations and parity. Primary reference: `sklearn_reference.WeightedLocalPLS`, an in-repository adapter that applies query-local weighted centring and square-root row scaling and then scikit-learn `PLSRegression` for each response. It is composed from a published primitive and is not an independent LW-PLS implementation. The anchored campaign compared it with the SDK results in 8 scopes, all within the budget $|a-b|\le10^{-12}+10^{-10}|b|$, with a largest difference of 6.6e-16. Secondary reference: R `lwpls::lwpls_fit` 0.3.0 (Goueguel, CRAN; its documentation cites Kim et al. 2011), status equivalent, weighted mode. The mapping is `num_comp = n_components`, `localization = max(1, n_neighbors / 2)`, `neighbors = NULL` (every calibration row), `similarity = euclidean`, `scale = FALSE`, `robust = FALSE`, `sparsity = 0`. 6 cells (50 calibration rows, 12 columns, one response, `n_neighbors` 4, 10 and 24, 1 to 3 components, 15 held-out rows) agree to 8.9e-15 absolute and 4.8e-13 relative. The `knn` mode has no reference counterpart and is not qualified against an independent implementation. The authors' code was not found. Open decision: whether `lwpls` (a recent package, not by the authors of the method) is accepted as the primary reference; with it the native passes. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.local.lw_pls`. [Package reference](https://cran.r-project.org/web/packages/lwpls/refman/lwpls.html)

### Implementation

`n4m_estimators_lw_pls_fit` (role regressor; the fitted state is the training rows). Parameters: `n_components` (default 2), `n_neighbors` (at least 2, and between `n_components` + 1 and the number of training rows) and `mode` (`weighted`, the default, or `knn`). In `weighted` mode `n_neighbors` only sets the bandwidth $\phi=\max(1,n_{\mathrm{nn}}/2)$ and every training row keeps a non-zero weight; distances use the rows as given, so scaling is the caller's choice. In `knn` mode X is standardized internally for the distance and for the local fit. Several responses are fitted one at a time with the same weights. Each prediction recomputes $m$ distances and a weighted PLS fit.

### Sources and provenance

Current implementation: [cpp/src/core/lw_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/lw_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_lw_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L345). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`lw_pls_fit(X, Y, n_components, n_neighbors = 30L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`lw_pls(X, Y, n_components, n_neighbors)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/lw_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-08) — Query-local weighted centering and square-root row scaling, followed by scikit-learn PLSRegression for each response.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)