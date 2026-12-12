# `sparse_pls_da` — Sparse PLS-DA (spls::splsda sparse PLS on dummy-coded classes)

_Group_: **Sparse** · _Registry tolerance_: `1e-08`

## Description

Sparse PLS-DA (§7)

> **Registry note** — The native follows the sparse PLS of `spls::splsda` (`select = 'simpls'`) on the dummy-coded classes and takes the class with the largest decision score. R `spls::splsda` by default fits an LDA classifier on the sparse scores; `spls::spls` defaults to `select = 'pls2'`. [R spls manual](https://cran.r-project.org/web/packages/spls/refman/spls.html#splsda)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `4` | registry benchmark cell value |
| `sparsity_lambda` | `float` | `0.05` | registry benchmark cell value |
| `n_classes` | `int` | `3` | registry benchmark cell value |

## Explanations

### Bibliographic source

Chun, H. & Keleş, S. (2010). *Sparse partial least squares regression for simultaneous dimension reduction and variable selection*. Journal of the Royal Statistical Society: Series B 72(1), 3--25. DOI [10.1111/j.1467-9868.2009.00723.x](https://doi.org/10.1111/j.1467-9868.2009.00723.x).

PLS used for discrimination: Barker, M. & Rayens, W. (2003). *Partial least squares for discrimination*. Journal of Chemometrics 17(3), 166--173. DOI [10.1002/cem.785](https://doi.org/10.1002/cem.785). The paper relates PLS to canonical correlation analysis and linear discriminant analysis to explain why PLS locates group structure.

Related sparse PLS formulations, not implemented here: Lê Cao, K.-A., Rossouw, D., Robert-Granié, C. & Besse, P. (2008). *A sparse PLS for variable selection when integrating omics data*. Statistical Applications in Genetics and Molecular Biology 7(1). DOI [10.2202/1544-6115.1390](https://doi.org/10.2202/1544-6115.1390); its sparsity is a Lasso penalization of the PLS loading vectors in the singular value decomposition. Lê Cao, K.-A., Boitard, S. & Besse, P. (2011). *Sparse PLS discriminant analysis: biologically relevant feature selection and graphical displays for multiclass problems*. BMC Bioinformatics 12, 253. DOI [10.1186/1471-2105-12-253](https://doi.org/10.1186/1471-2105-12-253).

Reference package: Chung, D., Chun, H. & Keleş, S. (2025). *spls: sparse partial least squares (SPLS) regression and classification*. R package version 2.3-2, <https://CRAN.R-project.org/package=spls>. The article records were checked against Crossref (the abstracts of Barker and Rayens and of both Lê Cao papers were read); the package citation is the output of R `citation("spls")`.

### Mathematical principle

Class labels $0,\dots,C-1$ are one-hot coded in $\mathbf Y\in\mathbb R^{n\times C}$ and $\mathbf Y$ is centred (not scaled); X is centred and divided by its sample standard deviation (divisor $n-1$). The sparse PLS of Chun and Keleş (2010) is run with the settings of `spls::splsda`. For component $k=1,\dots,K$, let $\mathbf Z=\mathbf X_1^\top\mathbf Y_c$ divided by the median of $|\mathbf Z|$, where $\mathbf X_1$ is the current deflated predictor matrix ($\mathbf X_1=\mathbf X$ at the start). The sparse direction $\mathbf c$ comes from the $\kappa=0.5$ power iteration $\mathbf a\propto\mathbf M\mathbf c$, $\mathbf c\leftarrow\operatorname{soft}_{\eta}(\mathbf M\mathbf a)$ with $\mathbf M=\mathbf Z\mathbf Z^\top$, where $\operatorname{soft}_\eta$ soft-thresholds at $\eta\max|\cdot|$. The columns with a non-zero direction in any step so far form the active set; a SIMPLS regression of $\mathbf Y_c$ on the active columns with $\min(k,|\text{active}|)$ components gives $\hat{\mathbf B}$ and the SIMPLS projection $\mathbf R$; the next step uses $\mathbf X_1=\mathbf X$ with its active columns replaced by $\mathbf X_A-\mathbf X_A\mathbf R(\mathbf R^\top\mathbf R)^{-1}\mathbf R^\top$ (deflation of X, the `simpls` rule of `spls::splsda`; the response is not deflated). The coefficients are mapped back to the input scale. Prediction selects the class with the largest score; the scores are regression outputs, not probabilities.

`spls::splsda` also fits an LDA or logistic classifier on the sparse scores; the native returns the arg-max of the regression scores instead. `spls::spls` defaults to `select = pls2` (deflation of the response), which agrees with one component only.

### Appropriate uses

Sparse multiclass discrimination with one-hot responses and an interpretable wavelength subset.

### Limits and validation

The prediction surface emits an argmax class and one-hot output, not calibrated probabilities. The sparsity level $\eta$ and the number of components must be tuned on validation data; the active set grows with the component index and is not tied to one component. The estimator follows the sparse PLS of `spls::splsda` (`select = simpls`) on the dummy-coded classes; the class is the largest decision score, not the LDA or logistic head that `splsda` fits on the sparse scores.

Reference implementations and parity. Primary reference: R `spls::splsda` 2.3.2 (Chung, Chun and Keleş; the package of Chun and Keleş 2010). Its stored sparse PLS fit (component `spls.fit`, `select = simpls`, `fit = simpls`, $\kappa=0.5$, `eps` $10^{-4}$, `maxstep` 100) is compared on the decision scores: 9 cells (60 rows, 20 columns, 2 to 4 classes, 1 to 3 components, $\eta$ 0.3 to 0.7, X standardized by the caller) agree to 2.2e-13 absolute, inside atol 1e-12 + rtol 1e-10. `splsda` codes two classes by one column (the second level); the native keeps one column per class, whose last column carries the same scores. Secondary reference: R `spls::spls(select = 'pls2', fit = 'simpls')` 2.3.2 on the one-hot response, known divergence: it deflates the response instead of X, so it agrees with one component (3 cells, 1.4e-14) and differs by 0.13 to 0.49 for two or three components. The in-repository NumPy Chun and Keleş control used by the registry qualification also implements the `pls2` rule (known divergence for two or more components). Before Methods 1.7.0 the native used the `pls2` rule. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.sparse.sparse_pls_da`.

### Implementation

`n4m_estimators_sparse_pls_da_fit` (role classifier). Parameters: `n_components` (default 2) and `sparsity_lambda` (the sparsity level $\eta$, default 0.05, in $[0,1)$); labels are non-negative integers and at least two classes are required. The `spls::splsda` settings $\kappa=0.5$, `select = simpls`, `fit = simpls`, `eps` $=10^{-4}$ and `maxstep` $=100$ are fixed by the role. A zero-variance column of X is refused. The scores are the affine map $(\mathbf x-\bar{\mathbf x})^\top\mathbf B+\bar{\mathbf y}$ and the prediction is the arg-max class written as a one-hot vector; no probabilities and no LDA head. The C function also has a legacy flag (`sparse_simpls_legacy`), not exposed by the role, that restores an older absolute soft-thresholding recipe so that old bundles can be reproduced.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_sparse_pls_da_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L21). Use the linked public header for the exact signature, configuration, and result handles.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R (source-verified):** [`sparse_pls_da_fit(X, y_labels, n_components, sparsity_lambda = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`sparse_pls_da(X, y_labels, n_components, sparsity_lambda)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/sparse_pls_da.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_chun_keles_splsda`** (python · python) — `chun_keles_splsda` 1.0 · strict (rmse_rel ≤ 1e-08) — Sparse PLS (Chun & Keles 2010) with the R `spls` defaults (SIMPLS inner regression, eta threshold, kappa 0.5) on dummy-coded class labels, followed by argmax over decision scores (`n4m_estimators_sparse_pls_da_fit`, cfg.sparse_simpls_legacy = 0).

- 📐 **`ref.r_spls`** (R · r) — `spls` 2.3.2 · diagnostic comparison — R `spls::splsda` (Chun & Keles) fits an LDA classifier on sparse scores. The reported difference compares one-hot class labels.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)