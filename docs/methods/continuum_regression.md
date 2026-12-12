# `continuum_regression` — Continuum regression (fractional covariance power family)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-06`

## Description

Continuum regression (interpolates PLS / OLS)

> **Registry note** — The native weight family (X'X)^(-tau) X'y is defined by the C++ implementation. The in-repository NumPy calculation is an analytical control with the same definition. R `JICO::continuum` is an external comparison that coincides with it only at tau = 0.5 (gamma = 1).

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `tau` | `float` | `0.5` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |

## Explanations

### Bibliographic source

Stone, M. & Brooks, R. J. (1990). *Continuum regression: cross-validated sequentially constructed prediction embracing ordinary least squares, partial least squares and principal components regression*. Journal of the Royal Statistical Society: Series B 52(2), 237--258. DOI [10.1111/j.2517-6161.1990.tb01786.x](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x). In that paper one objective criterion, indexed by a parameter $\alpha\in[0,1]$, places ordinary least squares and principal components regression at opposite ends of a continuous spectrum with partial least squares in between. The family implemented here is indexed by $\tau\in[0,1]$ through the weight $(\mathbf X^\top\mathbf X)^{-\tau}\mathbf X^\top\mathbf y$; its relation to that criterion is stated under Limits and validation.

Comparison package: Wang, P., Wang, H., Li, Q., Shen, D. & Liu, Y. (2024). *Joint and individual component regression*. Journal of Computational and Graphical Statistics 33(3), 763--773. DOI [10.1080/10618600.2023.2284227](https://doi.org/10.1080/10618600.2023.2284227). It uses continuum regression to estimate latent scores; its R package `JICO` 0.1 (Wang, 2025, [CRAN](https://CRAN.R-project.org/package=JICO)) exports the function `continuum`.

### Mathematical principle

Centre $\mathbf X$ and $\mathbf Y$ and write $\mathbf S=\mathbf X^\top\mathbf X=\mathbf V\boldsymbol\Lambda\mathbf V^\top$ and $\mathbf s=\mathbf X^\top\mathbf Y$ ($p\times q$). The modified cross-product is $\mathbf S^{-\tau}\mathbf s=\mathbf V\boldsymbol\Lambda^{-\tau}\mathbf V^\top\mathbf s$, computed on the eigenvalues above the rank cut (a pseudo-inverse power; the dual decomposition of $\mathbf X\mathbf X^\top$ is used when $p>n$). For one response the first weight is $\mathbf w_1\propto\mathbf S^{-\tau}\mathbf s$: $\tau=0$ gives the PLS weight $\mathbf s$ and $\tau=1$ the OLS direction $\mathbf S^{-1}\mathbf s$ on full-rank data. The power $-\tau$ is applied once, to the undeflated cross-product. Components are then extracted by the SIMPLS recursion on that matrix: dominant left singular direction $\mathbf w$ of the current matrix (power iteration), score $\mathbf t=\mathbf X\mathbf w$ normalized, loading $\mathbf p=\mathbf X^\top\mathbf t$, Gram-Schmidt basis $\mathbf v$ of the loadings, and deflation of the matrix by $\mathbf v\mathbf v^\top$. The coefficients are $\mathbf R\,\mathrm{diag}(\mathbf b)\,\mathbf Q^\top$ with $\mathbf R=\mathbf W(\mathbf P^\top\mathbf W)^{-1}$. The range $\tau\in[0,1]$ covers the PLS-to-OLS part of the continuum; the principal-components end is not reachable.

### Appropriate uses

Exploring the continuum between covariance-driven PLS and inverse-covariance/OLS-like directions.

### Limits and validation

`tau` is in $[0,1]$ and X and Y are centred but not scaled, so the result depends on the units of the columns. The number of components is capped at $\min(n-1,p)$. For $0<\tau<1$ the first direction $\mathbf S^{-\tau}\mathbf s$ is the definition of this estimator: the independent `JICO` implementation reproduces it only at $\tau=0.5$ (see below), and the correspondence between $\tau$ and the parameter $\alpha$ of Stone and Brooks (1990) is not established here. At the end points the first direction is the PLS weight ($\tau=0$) and the OLS direction ($\tau=1$), which belong to the Stone-Brooks spectrum.

Reference implementations and parity. Primary reference: the in-repository NumPy `numpy_reference.ContinuumRegression` (the same definition: first weight $(\mathbf X^\top\mathbf X)^{-\tau}\mathbf X^\top\mathbf y$ from the centred-X decomposition, then SIMPLS deflation of the modified cross-product). It is an analytical control composed from primitives, not an independent package. The anchored campaign compared it with the SDK results in 8 scopes, all within the budget $|a-b|\le10^{-12}+10^{-10}|b|$, with a largest difference of 3.5e-14. No Stone-Brooks implementation other than `JICO::continuum` was found on CRAN or PyPI. Secondary reference: R `JICO::continuum` 0.1 (Wang, CRAN; Wang et al. 2024), status equivalent on a domain. JICO returns latent weights only, so the response is regressed on its latent scores by least squares. At $\tau=0.5$ with `gam = 1` and `lambda = 0` (6 cells, 45 rows, 8 columns, 15 held-out rows, 1 to 3 components) the predictions agree to 2.7e-14 absolute and 4.2e-13 relative. JICO's weights are $\mathbf S^{-1/2}(\gamma\rho\mathbf I+(1-\gamma)\mathbf S)^{-1}\mathbf s$ against the native $\mathbf S^{-\tau}\mathbf s$, so the two coincide at $\tau=0.5$ only: at $\tau=0.25$ and $\tau=1$ (12 cells, compared at `gam` 1 and 0.5) the predictions differ by 0.007 to 0.25 absolute, and a scan over `gam` on the same fixture did not reproduce either $\tau$. JICO's own help page labels `gam = 0` as OLS, 0.5 as PLS and `gam` of $10^{10}$ or more as PCR. Open decision: whether the $\mathbf S^{-\tau}$ family is the Stone-Brooks continuum is not settled; the primary was not swapped. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.regularized.continuum_regression`.

### Implementation

`n4m_estimators_continuum_regression_fit` (role regressor, state `n4mm`). Parameters: `n_components` (default 2) and `tau` (default 0.5, in $[0,1]$). X and Y are centred and not scaled. The estimator role selects the SIMPLS solver, which is the eigensystem path described above: a cyclic Jacobi decomposition of $\mathbf X^\top\mathbf X$ (of $\mathbf X\mathbf X^\top$ when $p>n$; at most 64 sweeps, tolerance $10^{-14}$, `N4M_ERR_CONVERGENCE_FAILED` if it does not converge), eigenvalues below $10^{-14}\max(\lambda_{\max},1)$ dropped, then the SIMPLS recursion on the modified cross-product. The C function also has an opt-in NIPALS solver that divides each centred column by its standard deviation to the power $\tau$, runs plain SIMPLS and rescales the coefficients; its source comment states that it is a different, non-canonical interpolation. The estimator role does not expose it and no reference covers it.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_continuum_regression_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L125). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.latent import continuum_regression
result = continuum_regression(X, y)
```

Source signature: `continuum_regression(X, y, *, tau: float = 0.5, n_components: int = 2)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8869)).

**R (source-verified):** [`continuum_regression(formula, data, ncomp = 2L, tau = 0.5, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`continuum_regression(X, Y, n_components, tau)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/continuum_regression.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.python_stone_brooks_1990_py`** (python · python) — `stone-brooks-1990-py` 1.0 · strict (rmse_rel ≤ 1e-06) — NumPy reference for Stone & Brooks (1990) continuum regression. First-component weight is (X'X)^{-tau} X'y, computed via the centered-X SVD; subsequent components use SIMPLS basis-v deflation of the modified cross-product matrix.

- 📐 **`ref.r_jico`** (R · r) — `JICO` 0.1 · diagnostic comparison — R `JICO::continuum` (Stone & Brooks 1990). Different parameterization than pls4all — JICO uses (lambda, gamma, om) while pls4all maps a single τ. Predictions are reconstructed by regressing Y on JICO's latent scores.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)