# `group_sparse_pls` — Group-sparse PLS (post-fit group shrinkage)

_Group_: **Sparse** · _Registry tolerance_: `1e-08`

## Description

Group sparse PLS (§7)

> **Registry note** — The native shrinkage is applied to the coefficients of a finished SIMPLS fit. R `sgPLS::gPLS` (Liquet et al. 2016) selects groups inside the latent loadings and agrees with the native only without penalty.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `Any` | `required` | current public binding signature |
| `y` | `Any` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `group_assignment` | `Any` | `required` | current public binding signature |
| `group_lambda` | `float` | `0.05` | current public binding signature |

## Explanations

### Bibliographic source

This estimator combines SIMPLS with the proximal map of the group-lasso penalty; no single publication defines the combination. Components:

de Jong, S. (1993). *SIMPLS: an alternative approach to partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 18(3), 251--263. DOI [10.1016/0169-7439(93)85002-X](https://doi.org/10.1016/0169-7439(93)85002-X).

Yuan, M. & Lin, Y. (2006). *Model selection and estimation in regression with grouped variables*. Journal of the Royal Statistical Society: Series B 68(1), 49--67. DOI [10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x).

Related method, not implemented here: Liquet, B., Lafaye de Micheaux, P., Hejblum, B. P. & Thiébaut, R. (2016). *Group and sparse group partial least square approaches applied in genomics context*. Bioinformatics 32(1), 35--42. DOI [10.1093/bioinformatics/btv535](https://doi.org/10.1093/bioinformatics/btv535). Their gPLS and sgPLS penalize groups inside the latent loading vectors, which this estimator does not do.

### Mathematical principle

Fit SIMPLS with $k$ components on the centred $\mathbf X$ and $\mathbf Y$, giving $\mathbf B\in\mathbb R^{p\times q}$. Let $\mathcal G_g$ be the predictors of group $g$ and $\mathbf B_g$ the corresponding rows of $\mathbf B$. Each group is then shrunk once by $\mathbf B_g\leftarrow\max\!\big(0,\,1-\lambda/\lVert\mathbf B_g\rVert_F\big)\,\mathbf B_g$ with $\lambda$ = `group_lambda`. This is the proximal operator of $\lambda\sum_g\lVert\mathbf B_g\rVert_F$ (the group-lasso penalty of Yuan and Lin, 2006, without group-size weights) applied to a finished SIMPLS fit. A group with $\lVert\mathbf B_g\rVert_F\le\lambda$ is set exactly to zero and the surviving groups are shrunk toward zero, not refitted; the latent directions are those of the unpenalized SIMPLS fit.

### Appropriate uses

Exploratory group selection with predefined wavelength groups when post-fit coefficient shrinkage is acceptable.

### Limits and validation

The penalty acts on predictive coefficient groups after the latent fit: surviving groups are shrunk, not refitted, and the latent directions ignore the groups. X and Y are centred only, so `group_lambda` is expressed in the units of the coefficients and has no scale-free meaning; tune it on validation data inside the training folds. It is a different estimator from the gPLS and sgPLS of Liquet et al. (2016), which select groups inside every latent loading.

Reference implementations and parity. Primary reference: R `pls::simpls.fit` 2.8.5 (Liland, Mevik and Wehrens) on the centred inputs, followed by the same group shrinkage. The SIMPLS step is a published primitive; the shrinkage step has no package counterpart, so this primary is composed from primitives. The anchored campaign compared it with the SDK results in 8 scopes, all within the budget $|a-b|\le10^{-12}+10^{-10}|b|$, with a largest difference of 2.2e-15. Secondary reference: R `sgPLS::gPLS` 1.8.1 (Liquet, Lafaye de Micheaux and Broc; Liquet et al. 2016), status equivalent on a domain. With no group penalty (`group_lambda = 0` against `keepX` equal to the number of groups), on inputs the caller standardizes with divisor $n-1$ (gPLS standardizes internally and `predict.gPLS` fails with `scale = FALSE`), 6 cells (40 calibration rows, 3 groups of 4 features, 1 to 3 components, 15 held-out rows) agree to 7.1e-15 absolute and 9.1e-14 relative. With penalties (6 cells, `keepX` 1 or 2, `group_lambda` 0.05 to 0.2) held-out predictions differ by 0.35 to 0.74 absolute: gPLS selects groups inside every latent loading while the native shrinks the coefficient groups of a finished SIMPLS fit, and no mapping between `keepX` and `group_lambda` exists. Open decision: `sgPLS::gPLS` was not made the primary because it is another estimator; whether the native should be replaced by a gPLS port is not settled. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.sparse.group_sparse_pls`.

### Implementation

`n4m_estimators_group_sparse_pls_fit` (role regressor, state `n4mm`; inputs `y` and `feature_groups` required). Parameters: `n_components` (default 2) and `group_lambda` (default 0.05, finite and non-negative). `group_assignment` holds one non-negative integer group id per feature. X and Y are centred and not scaled; SIMPLS runs with $\min(k,n-1,p)$ components and the proximal shrinkage is applied once to the coefficient matrix, with no iteration and no refit. `group_lambda = 0` returns the SIMPLS coefficients unchanged. Predictions are $(\mathbf x-\bar{\mathbf x})^\top\mathbf B+\bar{\mathbf y}$. The estimator does not select groups inside the latent loadings, so it is not a numerical implementation of `sgPLS::gPLS`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_group_sparse_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L210). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.sparse import group_sparse_pls
```

Source signature: `group_sparse_pls(X: Any, y: Any, *, n_components: int = 2, group_assignment: Any, group_lambda: float = 0.05)` ([`n4m/estimators/regression/sparse.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/estimators/regression/sparse.py#L43)).

**R (source-verified):** [`group_sparse_pls_fit(X, Y, n_components, group_assignment, group_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`group_sparse_pls(X, Y, n_components, group_assignment, group_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/group_sparse_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · sgpls_numpy) — `numpy` 1.26.4 · diagnostic comparison — In-tree NumPy port of Liquet et al. 2016 group sparse PLS (R `sgPLS::gPLS`, regression mode, scale=TRUE). This diagnostic control measures the effect of using a different formulation from the Methods post-SIMPLS coefficient shrinkage.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — R pls::simpls.fit followed by block soft-thresholding of its coefficients.

- 📐 **`ref.r_sgpls`** (R · sgpls) — `sgPLS` 1.8.1 · diagnostic comparison — R `sgPLS::gPLS` selects feature groups while fitting the latent loadings. The separate n4m group-sparse comparison applies shrinkage to coefficients after SIMPLS.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)