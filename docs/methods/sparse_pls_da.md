# `sparse_pls_da` — Sparse PLS discriminant analysis

_Group_: **Sparse** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Sparse PLS-DA (§7)

> **Registry note** — With `classifier='lda'` and `select='simpls'`, R spls 2.3-2 agrees exactly on selected-variable support and held-out labels in all nine qualified cases. The indicator head uses the fitted class indicators directly. [R spls manual](https://cran.r-project.org/web/packages/spls/refman/spls.html#splsda)

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `sparsity_lambda` | `double` | `0.05` | Fraction of the maximum absolute current direction used for relative thresholding. Minimum `0.0`. |
| `select` | `enum` | `"simpls"` | Choose predictor deflation (simpls) or response deflation (pls2). Values are `simpls`, `pls2`. |
| `classifier` | `enum` | `"lda"` | Fit LDA on the sparse PLS scores (`lda`, the default, as in R `spls::splsda`) or take the largest fitted class indicator (`indicator`). Values are `indicator`, `lda`. |

## Explanations

### Bibliographic source

Chung, D. & Keleş, S. (2010). *Sparse Partial Least Squares Classification for High Dimensional Data*. Statistical Applications in Genetics and Molecular Biology 9(1), Article 17. DOI [10.2202/1544-6115.1492](https://doi.org/10.2202/1544-6115.1492).

Chun, H. & Keleş, S. (2010). *Sparse partial least squares regression for simultaneous dimension reduction and variable selection*. Journal of the Royal Statistical Society: Series B 72(1), 3--25. DOI [10.1111/j.1467-9868.2009.00723.x](https://doi.org/10.1111/j.1467-9868.2009.00723.x).

PLS used for discrimination: Barker, M. & Rayens, W. (2003). *Partial least squares for discrimination*. Journal of Chemometrics 17(3), 166--173. DOI [10.1002/cem.785](https://doi.org/10.1002/cem.785). The paper relates PLS to canonical correlation analysis and linear discriminant analysis to explain why PLS locates group structure.

Related sparse PLS formulations, not implemented here: Lê Cao, K.-A., Rossouw, D., Robert-Granié, C. & Besse, P. (2008). *A sparse PLS for variable selection when integrating omics data*. Statistical Applications in Genetics and Molecular Biology 7(1). DOI [10.2202/1544-6115.1390](https://doi.org/10.2202/1544-6115.1390); its sparsity is a Lasso penalization of the PLS loading vectors in the singular value decomposition. Lê Cao, K.-A., Boitard, S. & Besse, P. (2011). *Sparse PLS discriminant analysis: biologically relevant feature selection and graphical displays for multiclass problems*. BMC Bioinformatics 12, 253. DOI [10.1186/1471-2105-12-253](https://doi.org/10.1186/1471-2105-12-253).

Reference package: Chung, D., Chun, H. & Keleş, S. (2025). *spls: sparse partial least squares (SPLS) regression and classification*. R package version 2.3-2, <https://CRAN.R-project.org/package=spls>. The article records were checked against Crossref (the abstracts of Barker and Rayens and of both Lê Cao papers were read); the package citation is the output of R `citation("spls")`.

### Mathematical principle

Class labels $0,\dots,C-1$ are one-hot coded in $\mathbf Y\in\mathbb R^{n\times C}$ and $\mathbf Y$ is centred (not scaled); X is centred and divided by its sample standard deviation (divisor $n-1$). The sparse PLS of Chun and Keleş (2010) is run with the settings of `spls::splsda`. For component $k=1,\dots,K$, let $\mathbf Z=\mathbf X_1^\top\mathbf Y_c$ divided by the median of $|\mathbf Z|$, where $\mathbf X_1$ is the current deflated predictor matrix ($\mathbf X_1=\mathbf X$ at the start). The sparse direction $\mathbf c$ comes from the $\kappa=0.5$ power iteration $\mathbf a\propto\mathbf M\mathbf c$, $\mathbf c\leftarrow\operatorname{soft}_{\eta}(\mathbf M\mathbf a)$ with $\mathbf M=\mathbf Z\mathbf Z^\top$, where $\operatorname{soft}_\eta$ soft-thresholds at $\eta\max|\cdot|$. The columns with a non-zero direction in any step so far form the active set; a SIMPLS regression of $\mathbf Y_c$ on the active columns with $\min(k,|\text{active}|)$ components gives $\hat{\mathbf B}$ and the SIMPLS projection $\mathbf R$; the next step uses $\mathbf X_1=\mathbf X$ with its active columns replaced by $\mathbf X_A-\mathbf X_A\mathbf R(\mathbf R^\top\mathbf R)^{-1}\mathbf R^\top$ (deflation of X, the `simpls` rule of `spls::splsda`; the response is not deflated). The coefficients are mapped back to the input scale. Prediction selects the class with the largest score. With the indicator head, the scores are fitted class indicators.

With `classifier='lda'`, binary labels use a single $0/1$ response. The head fits pooled within-class covariance and empirical priors on the final latent scores, then folds the discriminant back into the input features. The published profile uses `select='simpls'` and full-rank within-class score covariance.

### Appropriate uses

Sparse multiclass discrimination with one-hot responses and an interpretable wavelength subset.

### Limits and validation

The prediction surface returns the class with the highest score. Tune $\eta$ and the component count on validation data. The active set grows with the component index. `classifier='lda'` fits the discriminant on sparse SIMPLS scores as in `spls::splsda` and is the default. `classifier='indicator'` assigns the class with the largest fitted indicator.

### Implementation

`n4m_estimators_sparse_pls_da_fit` (role classifier). Parameters: `n_components` (default 2) and `sparsity_lambda` (the sparsity level $\eta$, default 0.05, in $[0,1)$); labels are non-negative integers and at least two classes are required. The `spls::splsda` settings $\kappa=0.5$, `fit = simpls`, `eps` $=10^{-4}$ and `maxstep` $=100$ are fixed by the role. `select='simpls'` is the default, with `select='pls2'` reproducing the stock sparse PLS response deflation. A zero-variance column of X is refused. The native role exposes `classifier='lda'` (default) for the published two-stage algorithm and `classifier='indicator'` for the indicator regression. Both heads store an affine score per class and select its largest value. The dedicated C function uses the LDA head and has a legacy flag (`sparse_simpls_legacy`), not exposed by the role, that restores an older absolute soft-thresholding recipe so that old bundles can be reproduced.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: spls::splsda + predict.splsda 2.3.2.
Native classifier=lda and select=simpls, centered unit-variance calibration predictors, at least K selected variables, full-rank within-class score covariance and no prediction ties. The package uses K=n_components, eta=sparsity_lambda, kappa=0.5, eps=1e-4 and maxstep=100.

[Package source or manual](https://rdrr.io/cran/spls/man/splsda.html)

classifier=lda and select=simpls. Two to four classes, sample-standardized calibration predictors, full-rank within-class score covariance and matched K and eta.
Selected-variable support and held-out class labels, including prediction after N4ME reload.

9/9 strict passes, with exact support and labels (zero maximum absolute and relative differences). Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_sparse_pls_da_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L22). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SparsePLSDA(*, n_components=2, sparsity_lambda=0.05, select='simpls', classifier='lda')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5185).

```python
from n4m.roles import SparsePLSDA

model = SparsePLSDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_sparse_pls_da(n_components = 2L, sparsity_lambda = 0.05, select = "simpls", classifier = "lda")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1423).

```r
library(n4m)
spec <- n4m_sparse_pls_da()
fit <- n4m_estimator_fit(spec, X_train, y = labels)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.sparse.sparse_pls_da');
model = n4m.RolePipeline({step});
model.fit(X_train, [], struct('labels', labels));
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Provide integer labels for each sample.

**JavaScript / WASM (source-verified):** [`SparsePLSDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5583).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.SparsePLSDA();
let classes;
try {
  model.fit(X_train, class_ids);
  classes = model.predictLabels(X_new);
} finally {
  model.dispose();
}
```

Use matrices with rows, cols and a row-major Float64Array named data. Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**Rust (source-verified):** [`n4m::roles::Estimator::new`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/rust/n4m/src/roles.rs).

```rust
use n4m::Context;
use n4m::roles::{Estimator, FitInputs};

let ctx = Context::new()?;
let id = "models.sparse.sparse_pls_da";
let inputs = FitInputs::new(x).labels(&labels);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predicted_labels = model.predict_labels(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. Use one integer label per row. Keep the same column order for new samples in x_new.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)