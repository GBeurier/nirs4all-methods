# `pcr` — Principal Components Regression

_Group_: **Core PLS** · _Registry tolerance_: `1e-06`

## Description

Principal Components Regression

> **Registry note** — PCR via SVD on X then linear regression; references are sklearn Pipeline(PCA(svd_solver='full') + LinearRegression) and R `pls::pcr`.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `center_x` | `bool \| None` | `True` | current public binding signature |
| `scale_x` | `bool \| None` | `True` | current public binding signature |
| `center_y` | `bool \| None` | `True` | current public binding signature |
| `scale_y` | `bool \| None` | `False` | current public binding signature |

## Explanations

### Bibliographic source

Massy, W. F. (1965). *Principal components regression in exploratory statistical research*. Journal of the American Statistical Association 60(309), 234--256. DOI [10.1080/01621459.1965.10480787](https://doi.org/10.1080/01621459.1965.10480787).

### Mathematical principle

PCR first computes a truncated singular-value decomposition of the centred predictor matrix, $\mathbf X=\mathbf U\boldsymbol\Sigma\mathbf V^\top$, and regresses Y on the first $k$ scores $\mathbf T_k=\mathbf U_k\boldsymbol\Sigma_k$. The coefficient matrix is therefore $\mathbf B=\mathbf V_k\boldsymbol\Sigma_k^{-1}\mathbf U_k^\top\mathbf Y=\mathbf V_k\boldsymbol\Sigma_k^{-2}\mathbf T_k^\top\mathbf Y$. Components are ordered by predictor variance without using Y, which is the defining contrast with PLS.

### Appropriate uses

Baseline regression after unsupervised variance compression, especially when comparison with response-guided PLS is informative.

### Limits and validation

High-variance PCs need not predict Y, so PCR can discard low-variance predictive directions.

### Implementation

The current PCR path uses the library's SVD/eigendecomposition machinery and returns a linear coefficient matrix with training means for prediction. The retained singular values must be nonzero.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pcr_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L37). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.latent import pcr
result = pcr(X, y)
```

Source signature: `pcr(X, y, *, n_components: int = 2, center_x: bool | None = True, scale_x: bool | None = True, center_y: bool | None = True, scale_y: bool | None = False)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8637)).

**R (source-verified):** [`pcr(formula, ncomp = 2L, data, subset, na.action = stats::na.omit, method = c("svdpc", "pcr"), scale = FALSE, validation = c("none", "CV"), segments = 10L, center = TRUE, fit_components = TRUE, ...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/pls_compat.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pcr(X, Y, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pcr.m).

The source signature has additional required inputs, so no example call is fabricated.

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