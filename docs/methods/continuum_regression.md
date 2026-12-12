# `continuum_regression` — Continuum regression (Stone and Brooks 1990)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-06`

## Description

Continuum regression (interpolates PLS / OLS)

> **Registry note** — The role ContinuumRegression(alpha) fits the Stone-Brooks (1990) continuum (alpha = 0 OLS, 0.5 PLS, towards 1 PCR) as JICO::continuum does. The direct entry point continuum_regression(tau) keeps the earlier fractional-power family (X'X)^(-tau) X'y with SIMPLS.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `tau` | `float` | `0.5` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |

## Explanations

### Bibliographic source

Stone, M. & Brooks, R. J. (1990). *Continuum regression: cross-validated sequentially constructed prediction embracing ordinary least squares, partial least squares and principal components regression*. Journal of the Royal Statistical Society: Series B 52(2), 237--258. DOI [10.1111/j.2517-6161.1990.tb01786.x](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x). One objective criterion, indexed by $\alpha\in[0,1]$, places ordinary least squares ($\alpha=0$) and principal components regression ($\alpha=1$) at the ends of a continuous spectrum with partial least squares at $\alpha=1/2$.

Reference package: Wang, P., Wang, H., Li, Q., Shen, D. & Liu, Y. (2024). *Joint and individual component regression*. Journal of Computational and Graphical Statistics 33(3), 763--773. DOI [10.1080/10618600.2023.2284227](https://doi.org/10.1080/10618600.2023.2284227). Its R package `JICO` 0.1 (Wang, 2025, [CRAN](https://CRAN.R-project.org/package=JICO)) exports the continuum-regression solver `continuum` with the parameter $\gamma=\alpha/(1-\alpha)$ (its help page calls `gam = 0.5` PLS; in its code PLS is `gam = 1`). The article records were checked against Crossref.

### Mathematical principle

Centre $\mathbf X$ and $\mathbf y$. Component $k$ maximises the Stone-Brooks criterion $(\mathbf w^\top\mathbf X^\top\mathbf y)^2(\mathbf w^\top\mathbf X^\top\mathbf X\mathbf w)^{\gamma-1}$, $\gamma=\alpha/(1-\alpha)$, over unit $\mathbf w$ whose score $\mathbf X\mathbf w$ is orthogonal to the earlier scores. With $\mathbf X=\mathbf U\mathbf D\mathbf V^\top$, $\mathbf E=\mathbf D^2$ and $\mathbf d=\mathbf V^\top\mathbf X^\top\mathbf y$, the solution in the eigenbasis is $\mathbf z\propto\mathbf M\mathbf d$ with $\mathbf A=\gamma\rho\mathbf I+(1-\gamma)\mathbf E$, $\mathbf B=\mathbf E\mathbf Z_{\text{prev}}$ and $\mathbf M=\mathbf A^{-1}-\mathbf A^{-1}\mathbf B(\mathbf B^\top\mathbf A^{-1}\mathbf B)^{-1}\mathbf B^\top\mathbf A^{-1}$, where $\rho$ solves the fixed point $\rho=\mathbf z^\top\mathbf E\mathbf z$ (the ridge-path form of Sundberg; JICO `continuum` with `lambda = 0`). The weights are $\mathbf C=\mathbf V\mathbf Z$ and the coefficients the least-squares fit of $\mathbf y$ on the scores, $\boldsymbol\beta=\mathbf C(\mathbf C^\top\mathbf X^\top\mathbf X\mathbf C)^{-1}\mathbf C^\top\mathbf X^\top\mathbf y$ (JICO `C2beta`). $\alpha=0$ gives OLS, $\alpha=1/2$ PLS and $\alpha\to1$ PCR. Each response column is fitted on its own.

### Appropriate uses

Exploring the continuum between ordinary least squares, PLS and principal components regression with one criterion.

### Limits and validation

X and Y are centred but not scaled, so the result depends on the units of the columns. `alpha` is in $[0,1)$; $\alpha=1$ (PCR) is refused, and values close to 1 approach PCR with a slowly growing number of Newton steps. Each response column is fitted on its own, as in the univariate criterion of Stone and Brooks. Fewer than `n_components` components are returned when the criterion has no further direction (for example at $\alpha=0$, where the first component already gives the OLS fit). $\alpha$ and the number of components must be chosen inside the training folds.

Reference implementations and parity. Primary reference: R `JICO::continuum` 0.1 (Wang, CRAN; the continuum-regression solver of Wang et al. 2024) with `lambda = 0` and `gam` $=\alpha/(1-\alpha)$, whose weights `C` are regressed by the package's own `C2beta`. With 45 calibration rows, 8 columns, 15 held-out rows, $\alpha\in\{0,0.1,0.25,0.4,0.5,0.6,0.75,0.9\}$ and 1 to 4 components (96 cells, three seeds), 93 cells are within atol 1e-12 + rtol 1e-10 and three are outside, by 6.4e-12 to 3.4e-10 (worst budget ratio 25). JICO solves the fixed point $\rho=\mathbf z^\top\mathbf E\mathbf z$ with `nleqslv` (Newton, default tolerances $10^{-8}$), the native to rounding: a 50-digit `mpmath` replay of the same algorithm is 2e-15 to 5e-15 from the native and 6.4e-12 to 3.4e-10 from JICO on those cells, so they are a justified Warning (JICO's root tolerance), not a native difference. Checks of the continuum: $\alpha=0.5$ gives PLS (SIMPLS on centred data) and $\alpha=0$ with one component OLS within 1e-10, and $\alpha=0.999999$ is within 1e-3 of PCR (test `test_continuum_regression_spans_ols_pls_and_pcr`). Before Methods 1.7.0 the role fitted the family $(\mathbf X^\top\mathbf X)^{-\tau}\mathbf X^\top\mathbf y$ followed by SIMPLS, which is not the Stone-Brooks criterion for $0<\tau<1$ (it matched JICO only at $\tau=0$, PLS, and $\tau=1$, OLS; the earlier $\tau=0.5$ agreement compared JICO's auxiliary output `a`, which JICO itself does not use). That family remains the ABI 1.0 `n4m_estimators_continuum_regression_fit` and the direct Python `continuum_regression(X, y, tau=...)` entry points; the role `ContinuumRegression` is the Stone-Brooks method. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.regularized.continuum_regression`.

### Implementation

`n4m_estimators_continuum_regression_fit_v2` (ABI 2.29; role regressor `ContinuumRegression`, state `n4mm`). Parameters: `n_components` (default 2) and `alpha` (default 0.5, in $[0,1)$). X and Y are centred and not scaled. The SVD of the centred X is the one-sided Jacobi SVD; singular values above $\max(n,p)\,\varepsilon\,\sigma_{\max}$ are kept (the rank rule of `Matrix::rankMatrix` used by JICO). Each fixed point is solved by Newton steps with a forward-difference slope from the previous root (the largest eigenvalue for the first component), as JICO's `nleqslv(method = \"Newton\")`, until the step is below $10^{-14}\rho$ (at most 150 steps; `N4M_ERR_CONVERGENCE_FAILED` otherwise). The ABI 1.0 `n4m_estimators_continuum_regression_fit` (parameter `tau`, used by the direct Python and R entry points) keeps the earlier fractional-power family: first weight $(\mathbf X^\top\mathbf X)^{-\tau}\mathbf X^\top\mathbf y$, then SIMPLS on that cross-product; $\tau=0$ is PLS and $\tau=1$ OLS, and for $0<\tau<1$ it is not a Stone-Brooks solution.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_continuum_regression_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L127) · [`n4m_estimators_continuum_regression_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L123). Use the linked public header for the exact signature, configuration, and result handles.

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