# `pcr` — Principal Components Regression

_Group_: **Core PLS** · _Registry tolerance_: `1e-06`

## Description

Principal Components Regression

> **Registry note** — PCR via SVD on X then linear regression; references are sklearn Pipeline(PCA(svd_solver='full') + LinearRegression) and R `pls::pcr`.

### Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `n_components` | `int` | `2` | Number of latent components extracted (k). Minimum `1`. |
| `center_x` | `bool` | `true` | Subtract the column mean of X before fitting. |
| `scale_x` | `bool` | `true` | Standardize X columns to unit variance before fitting. |
| `center_y` | `bool` | `true` | Subtract the column mean of y before fitting. |
| `scale_y` | `bool` | `false` | Standardize y columns to unit variance before fitting. |

## Explanations

### Bibliographic source

Massy, W. F. (1965). *Principal Components Regression in Exploratory Statistical Research*. Journal of the American Statistical Association 60(309), 234–256. DOI [10.1080/01621459.1965.10480787](https://doi.org/10.1080/01621459.1965.10480787). Reference package: Mevik, B.-H. & Wehrens, R. (2007). *The pls Package: Principal Component and Partial Least Squares Regression in R*. Journal of Statistical Software 18(2). DOI [10.18637/jss.v018.i02](https://doi.org/10.18637/jss.v018.i02). Both records were checked against the Crossref entry of their DOI.

### Mathematical principle

Preprocessing uses the calibration rows only: every column of X is centred and, by default, divided by its sample standard deviation (divisor $n-1$), and every response is centred and, by default, not scaled. The compact SVD of the preprocessed predictors, $\mathbf X_s=\mathbf U\boldsymbol\Sigma\mathbf V^\top$, supplies the $k$ leading right singular vectors $\mathbf V_k$ and the orthogonal scores $\mathbf T_k=\mathbf X_s\mathbf V_k=\mathbf U_k\boldsymbol\Sigma_k$. The response loadings are the least-squares coefficients of the centred responses on these scores, $\mathbf Q=\mathbf Y_c^\top\mathbf T_k\boldsymbol\Sigma_k^{-2}$, which gives the coefficient matrix $\mathbf B_s=\mathbf V_k\boldsymbol\Sigma_k^{-1}\mathbf U_k^\top\mathbf Y_c=\mathbf V_k\boldsymbol\Sigma_k^{-2}\mathbf T_k^\top\mathbf Y_c$. The coefficients are mapped back to the input units and predictions are $\hat{\mathbf y}=\bar{\mathbf y}+(\mathbf x-\bar{\mathbf x})\mathbf B$. Components are ordered by predictor variance without using Y, which is the defining contrast with PLS.

### Appropriate uses

Baseline regression after unsupervised variance compression, especially when comparison with response-guided PLS is informative.

### Limits and validation

High-variance principal components need not predict Y, so PCR can discard low-variance predictive directions. The default `scale_x = true` standardizes the columns, which changes the components relative to an unscaled PCR; the number of components cannot exceed min(n, p), and components beyond the resolved rank of X are returned as null components.

Reference implementations and parity. The primary reference is R `pls::pcr` 2.8-5 (R 4.3.3; established package), called with `ncomp = n_components`, `center = TRUE` and `scale = scale_x`; `pls::pcr` has no response scaling, which corresponds to the native `scale_y = false`. Six held-out cells (tall 60x10 PLS1 with 3 components, wide 25x40 PLS1 with 4 components, 50x15 PLS2 with three responses and 3 components; `scale_x` false and true) are within atol 1e-12 + rtol 1e-10: max abs 3.6e-14, max rel 1.8e-12 over predictions and latent scores (scores compared after sign alignment). The secondary is scikit-learn 1.9.1 `Pipeline(StandardScaler, PCA(svd_solver='full'), LinearRegression)` (equivalent; the previous primary reference): the same six cells are within tolerance, max abs 3.6e-14, max rel 4.4e-13. Reproduce with `python -m benchmarks.cross_binding.model_references.run --only models.pls.pcr`. Package reference: Mevik & Wehrens (2007), as cited above; scikit-learn: Pedregosa et al. (2011), J. Mach. Learn. Res. 12(85), 2825–2830, <https://jmlr.org/papers/v12/pedregosa11a.html>.

### Implementation

`n4m_estimators_pcr_fit` (`fit_pcr_svd` in `cpp/src/core/model.cpp`; Python role `n4m.roles.PCR`). Parameters: `n_components` (default 2), `center_x` (true), `scale_x` (true), `center_y` (true) and `scale_y` (false); the ABI fixes the SVD solver. Scaling divides by the sample standard deviation (divisor $n-1$); a column whose deviation is not finite or is below ten machine epsilons keeps scale one. The SVD is a one-sided Jacobi SVD of the preprocessed matrix itself, so the Gram matrix is never formed. Right singular vectors take a deterministic sign. The number of components cannot exceed $\min(n,p)$. A direction whose singular value is at most $(n+p)\,\varepsilon\,\sigma_1$ is unresolved: it and every later component are returned as null components (zero weights, loadings, scores and response loadings) that add nothing to the coefficients. The result holds the coefficients in input units, the means and scales of both blocks, weights, loadings, rotations, in-sample predictions and the RMSE; prediction replays the affine map with the training means.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pcr_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L37). Use the linked public header for the exact signature, configuration, and result handles.

**Python (source-verified):** [`PCR(*, n_components=2, center_x=True, scale_x=True, center_y=True, scale_y=False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py#L4861).

```python
from n4m.roles import PCR

model = PCR()
model.fit(X_train, y_train)
predictions = model.predict(X_new)
transformed = model.transform(X_new)
```

Use one sample per row. Put the corresponding measured responses in y_train. Keep the same columns for new samples in X_new.

**R (source-verified):** [`n4m_pcr(n_components = 2L, center_x = TRUE, scale_x = TRUE, center_y = TRUE, scale_y = FALSE)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1377).

```r
library(n4m)
spec <- n4m_pcr()
fit <- n4m_estimator_fit(spec, X_train, y = y_train)
predictions <- predict(fit, X_new)
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**MATLAB / Octave (source-verified):** [`n4m.RolePipeline(steps, featureNames, options)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m).

```matlab
addpath('bindings/matlab');
step = struct('method_id', 'models.pls.pcr');
model = n4m.RolePipeline({step});
model.fit(X_train, y_train);
predictions = model.predict(X_new);
model.close();
```

Use training and new spectra with the same columns in the same order. Match the response to the sample rows.

**JavaScript / WASM (source-verified):** [`PCR.fit(X_train, y_train)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/src/estimatorRolesGenerated.ts#L5225).

```javascript
import * as n4m from "@nirs4all/methods";

await n4m.loadModule();
const model = new n4m.PCR();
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
let id = "models.pls.pcr";
let inputs = FitInputs::new(x).y(y);
let mut model = Estimator::new(&ctx, id, None)?;
model.fit(&ctx, &inputs)?;
let predictions = model.predict(&ctx, x_new)?;
let transformed = model.transform(&ctx, x_new)?;
```

Represent matrices with n4m::MatrixRef. x contains one sample per row. y holds the corresponding measured responses. Keep the same column order for new samples in x_new.

**Python function:** [`pcr(X, y, *, n_components: int = 2, center_x: bool | None = True, scale_x: bool | None = True, center_y: bool | None = True, scale_y: bool | None = False)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8625). Import it with `from n4m.estimators.regression.latent import pcr`. It has the parameters of this signature and not those of the table.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-06) — sklearn Pipeline(PCA(svd_solver='full') + LinearRegression).

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-06) — R pls::pcr(scale=FALSE).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)