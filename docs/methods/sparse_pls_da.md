# `sparse_pls_da` — Sparse PLS discriminant analysis

_Group_: **Sparse** · _Registry tolerance_: `1e-10`
 · [Qualification](#qualification)

## Description

Classify spectra using PLS components constructed from selected wavelengths and indicator-coded classes.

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

Standardize predictor columns and centre the class indicators. At each component, threshold the current direction relative to its largest absolute entry. The default then deflates the active predictor columns by the fitted SIMPLS rotations. The alternative deflates the response. The indicator head selects the largest fitted indicator. The LDA head, the default, fits a pooled-covariance discriminant with empirical priors on the final sparse scores. Its binary fit uses a single 0/1 response.

For direction $z$ and relative threshold $\eta$, use $z'_j=\operatorname{sgn}(z_j)\max(|z_j|-\eta\max_i|z_i|,0)$. For the default next predictor residual, replace the active column block $X_A$ with $X_A-X_AR(R^\top R)^{-1}R^\top$, where $R$ is the projection from the current refit on the active set.

### Appropriate uses

Classify spectra using PLS components constructed from selected wavelengths and indicator-coded classes.

Use to select wavelengths and classify spectra jointly. The argmax output is a class decision. Tune the threshold and number of components on validation data and assess probability calibration separately if required.

### Limits and validation

A singular SIMPLS projection stops the fit. Keep the component count within the rank of the selected predictors in every fold. The comparison with R spls 2.3-2 covers the LDA classifier.

### Implementation

Fit the selection and classification steps together in each training fold. Predict class labels from the selected score space.

R spls 2.3-2 `splsda(classifier="lda")` and `predict` qualify native
`classifier="lda", select="simpls"` on sample-standardized data with full-rank within-class
score covariance. Map `n_components` to `K` and `sparsity_lambda` to `eta`,
with `kappa=0.5`, `eps=1e-4` and `maxstep=100`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Comparison with [spls::splsda + predict.splsda 2.3.2](https://rdrr.io/cran/spls/man/splsda.html).


### API and bindings

**C ABI:** [`n4m_estimators_sparse_pls_da_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/classification.h#L22). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`SparsePLSDA(*, n_components=2, sparsity_lambda=0.05, select='simpls', classifier='lda')`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L5490).

```python
from n4m.roles import SparsePLSDA

import numpy as np

class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.
model = SparsePLSDA()
model.fit(X_train, class_ids)
classes = model.predict(X_new)
```

Use one sample per row. Give each calibration spectrum an integer class code. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_sparse_pls_da(n_components = 2L, sparsity_lambda = 0.05, select = "simpls", classifier = "lda")`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1477).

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

**JavaScript / WASM (source-verified):** [`SparsePLSDA.fit(X_train, class_ids)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5854).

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

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)