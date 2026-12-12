# `boosting_pls` — Boosting PLS

_Group_: **Ensemble** · _Registry tolerance_: `1e-10`

## Description

Boosting PLS (§20)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `n_estimators` | `int` | `10` | registry benchmark cell value |
| `learning_rate` | `float` | `0.1` | registry benchmark cell value |

## Explanations

### Bibliographic source

Zhang, M. H., Xu, Q. S. & Massart, D. L. (2005). *Boosting partial least squares*. Analytical Chemistry 77(5), 1423--1431. DOI [10.1021/ac048561m](https://doi.org/10.1021/ac048561m). Their boosting PLS combines shrunken PLS models, each with one component, fitted iteratively to the residuals; the shrinkage value and the number of iterations are its two tuning parameters.

Related stagewise fitting of residuals with shrinkage: Friedman, J. H. (2001). *Greedy function approximation: a gradient boosting machine*. Annals of Statistics 29(5), 1189--1232. DOI [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451). Bühlmann, P. & Yu, B. (2003). *Boosting with the L2 loss: regression and classification*. Journal of the American Statistical Association 98(462), 324--339. DOI [10.1198/016214503000125](https://doi.org/10.1198/016214503000125).

### Mathematical principle

Centre $\mathbf X$ and $\mathbf Y$ by their column means. Set $\mathbf R_0=\mathbf Y_c$ and $\mathbf B_0=\mathbf 0$. At stage $m=1,\dots,M$ ($M$ = `n_estimators`) fit a SIMPLS regression with $k$ components (`n_components`) of $\mathbf R_{m-1}$ on $\mathbf X_c$, with coefficient matrix $\mathbf C_m$, then set $\mathbf B_m=\mathbf B_{m-1}+\nu\mathbf C_m$ and $\mathbf R_m=\mathbf R_{m-1}-\nu\mathbf X_c\mathbf C_m$, where $\nu\in(0,1]$ is the learning rate. The prediction is $(\mathbf x-\bar{\mathbf x})^\top\mathbf B_M+\bar{\mathbf y}$.

This is the stagewise refit of residuals with shrinkage of Zhang et al. (2005), whose base model has one PLS component ($k=1$); here the number of components per stage is a parameter. The sum of the base predictors is still one linear map from X to Y, so boosting changes the regularization path and not the model class.

### Appropriate uses

Stagewise fitting of linear PLS base learners to residuals when shrinkage across stages gives a more stable calibration than choosing one number of PLS components.

### Limits and validation

The summed coefficient matrices define one linear predictor; the estimator cannot recover nonlinear X--Y relations. `n_estimators`, `learning_rate` and `n_components` must be tuned on validation data inside the training folds, since the number of stages and the learning rate regularize the fit. Every stage reuses all training rows (there is no resampling), and X and Y are centred but not scaled.

Reference implementations and parity. Primary reference: R `pls::simpls.fit` 2.8.5 (Liland, Mevik and Wehrens) applied by the adapter to the centred successive residuals with the same shrinkage update; this is composed from a published SIMPLS primitive and no published boosting-PLS package was used. The anchored campaign compared it with the SDK results in 8 scopes, all within the budget $|a-b|\le10^{-12}+10^{-10}|b|$, with a largest difference of 9.1e-16. Secondary reference: R `mboost::glmboost` 2.9.11 (Bühlmann and Hothorn, 2007; `family = Gaussian()`, `center = TRUE`, `mstop` = `n_estimators`, `nu` = `learning_rate`), status known divergence. `glmboost` boosts one predictor per step, whereas the native boosts a PLS regression of the residuals, and `n_components` has no counterpart: in 4 cells (50 rows, 14 columns, 15 held-out rows) held-out predictions differ by 0.41 to 0.73 absolute. It is therefore a related method, not a reference for this estimator. No open decision. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.ensembles.boosting_pls`.

### Implementation

`n4m_ensemble_boosting_pls_fit` (role regressor, state `n4mm`). Parameters: `n_components` (default 2), `n_estimators` (default 50) and `learning_rate` (default 0.1, in $(0,1]$). X and Y are centred by their column means and not scaled. Each stage runs SIMPLS with $\min(k,n-1,p)$ components on the current residual; the stored model is the accumulated coefficient matrix with the X and Y means. Cost is $M$ SIMPLS fits plus one $O(npq)$ residual update per stage.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_ensemble_boosting_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h#L129). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`boosting_pls(formula, data, ncomp = 2L, n_estimators = 50L, learning_rate = 0.1, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`boosting_pls(X, Y, n_components, n_estimators, learning_rate)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/boosting_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_mboost`** (R · mboost) — `mboost` 2.9-11 · diagnostic comparison — R `mboost::glmboost(family=Gaussian())` uses univariate linear weak learners. Methods fits PLS weak learners.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-10) — R pls::simpls.fit fits each centered residual before the shrinkage update.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)