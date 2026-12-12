# `n_pls` — N-way PLS (trilinear PLS, Bro 1996)

_Group_: **Multi-block / cross-modal** · _Registry tolerance_: `1e-06`

## Description

N-PLS — supervised 3-way tensor partial least squares

> **Registry note** — `npls` and `npred` from the authors’ [N-way Toolbox 3.5](https://ucphchemometrics.com/nway/) (GPL), executed in GNU Octave 10.3.0, are the independent reference for one response. The NumPy calculation listed under registry parity references is an analytical control.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `mode_j` | `int` | `8` | registry benchmark cell value |
| `mode_k` | `int` | `6` | registry benchmark cell value |

## Explanations

### Bibliographic source

Bro, R. (1996). *Multiway calibration. Multilinear PLS*. Journal of Chemometrics 10(1), 47--61. DOI [10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C). The paper presents N-way PLS with the emphasis on the three-way (tri-PLS) version and states that its algorithm consists of solving eigenvalue problems.

Reference code: Andersson, C. A. & Bro, R. (2000). *The N-way Toolbox for MATLAB*. Chemometrics and Intelligent Laboratory Systems 52(1), 1--4. DOI [10.1016/S0169-7439(00)00071-X](https://doi.org/10.1016/S0169-7439(00)00071-X). The toolbox function `npls` is the authors' implementation of the algorithm. Version 3.5 is distributed under the GNU General Public License, version 2 or later (copyright 1995--2006 Rasmus Bro and Claus Andersson, header of `npls.m`).

Comparison package: Kossaifi, J., Panagakis, Y., Anandkumar, A. & Pantic, M. (2019). *TensorLy: tensor learning in Python*. Journal of Machine Learning Research 20(26), 1--6, <https://jmlr.org/papers/v20/18-277.html>. The article records were checked against Crossref and the JMLR page.

### Mathematical principle

The predictor is a three-way array $\underline{\mathbf X}\in\mathbb R^{n\times J\times K}$ stored as an $n\times JK$ matrix (`mode_j` $=J$, `mode_k` $=K$, column index $jK+k$). After centring X across samples and Y by its mean, component $a$ is built from $\mathbf Z=\mathbf X_{a-1}^\top\mathbf Y_{a-1}$ ($JK\times q$): its dominant left singular vector is reshaped to a $J\times K$ matrix whose dominant singular pair gives the unit weights $\mathbf w^J$ and $\mathbf w^K$, and the scores are $t_i=\sum_{j,k}x_{ijk}\,w^J_j\,w^K_k$. The Y loading is $\mathbf q=\mathbf Y^\top\mathbf t/(\mathbf t^\top\mathbf t)$, the inner relation is $b=\mathbf u^\top\mathbf t/(\mathbf t^\top\mathbf t)$ with $\mathbf u=\mathbf Y\mathbf q/(\mathbf q^\top\mathbf q)$, and the X loading is $\mathbf p=\mathbf X^\top\mathbf t/(\mathbf t^\top\mathbf t)$. X is deflated by $\mathbf t\mathbf p^\top$ and Y by $b\,\mathbf t\mathbf q^\top$. The coefficients are $\mathbf W(\mathbf P^\top\mathbf W)^{-1}\mathrm{diag}(\mathbf b)\mathbf Q^\top$ with columns $\mathbf w^J\otimes\mathbf w^K$ in $\mathbf W$.

For one response, $\mathbf Z$ is the weight array $\sum_i y_i\mathbf X_i$ and the weights are its rank-one factors, as in the trilinear PLS of Bro (1996); held-out predictions equal those of the toolbox function `npls` followed by `npred` (`npls` deflates Y by the regression on the scores and leaves X undeflated, the native code deflates both; the two recursions gave the same predictions on every cell measured). For several responses the weights come from two successive SVDs, whereas the toolbox iterates the scores of X and Y jointly; that case was not compared with the toolbox.

### Appropriate uses

Regression of multiway arrays while preserving tensor modes instead of unfolding all variables into one matrix.

### Limits and validation

Three-way arrays only (`mode_j` and `mode_k` give the two tensor modes of the flattened matrix). The number of components must be chosen inside the training folds; rank-one separable weights per component can underfit nonseparable structure. The scale flags are ignored: X is centred across samples and Y by its mean, and any scaling is the caller's choice. The toolbox comparison covers one response; the multi-response extraction is a two-step SVD that has not been compared with the toolbox.

Reference implementations and parity. Primary reference: `npls` and `npred` of the N-way Toolbox 3.5 (Bro and Andersson, University of Copenhagen; the authors' code), run in GNU Octave 10.3.0 (`OCTAVE_HOME` set to the conda prefix). The toolbox is distributed under the GNU General Public License, version 2 or later, and is not stored in this repository: the archive `https://ucphchemometrics.com/wp-content/uploads/2023/09/Nway-Version-3.5.zip` (SHA-256 `ea55dfe017c94eabcaccb82256dac60b085a28209ae977be5953a8885bace2a7`) is fetched into `~/.cache/n4m-references` (override with `N4M_REFERENCE_CACHE`) and checked against that digest. Status within the budget $|a-b|\le10^{-12}+10^{-10}|b|$: 6 cells (40 x 6 x 5 arrays from two seeds, 1 to 3 components, one response, 12 held-out rows, calibration centring of X across samples and of y restored after `npred`) agree to 1.8e-15 absolute and 3.0e-14 relative. Secondary reference 1: the in-repository NumPy `numpy_reference.NPLS`, an analytical control with the same two-SVD construction (status equivalent; the anchored campaign compared it with the SDK results in 4 scopes, largest difference 1.4e-15). Secondary reference 2: TensorLy 0.10.0 (Kossaifi et al. 2019), PARAFAC of the centred calibration tensor followed by least squares on the sample factors, status known divergence: the PARAFAC factors ignore the response whereas the N-PLS components are supervised, and held-out predictions differ by 0.003 to 2.8 absolute in 6 cells. It is a related method, not a reference for this estimator. CRAN `NPLStoolbox` 1.1.1 and `sNPLS` 1.0.41 were installed for the comparison but not used. No open decision. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.specialized.tensor_pls`.

### Implementation

`n4m_estimators_n_pls_fit` (role regressor, state `n4mm`). Parameters: `n_components` (default 2) and the recorded tensor sizes `mode_j` and `mode_k`; X must have `mode_j * mode_k` columns, flattened with column index $jK+k$. Each component uses two compact SVDs (`n4m_svd_compact`): one of the $JK\times q$ cross-covariance of the deflated X and Y, one of the $J\times K$ reshape of its dominant left singular vector; the extraction stops early when the cross-covariance or the scores vanish. X and Y are centred by their training means (`center_x`, `center_y`, default on); the scale flags are not used. Predictions are $\bar{\mathbf y}+(\mathbf x-\bar{\mathbf x})^\top\mathbf B$ with the $JK\times q$ coefficients $\mathbf B$, and the per-mode weights, scores, Y loadings and inner-relation coefficients are kept with the fit.

### Sources and provenance

Current implementation: [cpp/src/core/tensor_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/tensor_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_n_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L176). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`n_pls_fit(X_flat, Y, n_components, mode_j, mode_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`n_pls(X_flat, Y, n_components, mode_j, mode_k)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/n_pls.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_numpy`** (python · python) — `numpy` 1.26.4 · strict (rmse_rel ≤ 1e-06) — An independent NumPy reconstruction using two singular decompositions per supervised component and direct sequential score deflation.

- 📐 **`ref.python_tensorly`** (python · tensorly) — `tensorly` 0.9.0 · diagnostic comparison — Related Python tensorly PARAFAC + OLS on sample loadings. The native N-PLS projection is supervised.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)