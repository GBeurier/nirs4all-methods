# `continuum_regression` — Continuum Regression (Stone & Brooks 1990)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-06`

## Description

Continuum regression (interpolates PLS / OLS)

> **Registry note** — Canonical Stone & Brooks (1990) continuum regression. Python `ContinuumPyReference` is a paper-faithful NumPy implementation (no widely installable Python port exists); the pls4all C++ kernel uses the same algorithm and matches bit-for-bit. The optional R `JICO::continuum` adapter uses a different (lambda, gamma, om) parameterization and is kept as a qualitative cross-check.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `tau` | `float` | `0.5` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |

## Explanations

### Bibliographic source

Stone, M. & Brooks, R. J. (1990). *Continuum regression: Cross-validated sequentially constructed prediction embracing ordinary least squares, partial least squares and principal components regression*. Journal of the Royal Statistical Society: Series B 52(2), 237--269. DOI [10.1111/j.2517-6161.1990.tb01786.x](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x).

### Mathematical principle

For the current parameter tau, each direction is proportional to $(\mathbf X^T\mathbf X)^{-\tau}\mathbf X^T\mathbf y$, equivalently emphasizing squared covariance with a $\operatorname{Var}(\mathbf Xw)^{-2\tau}$ factor. Thus tau=0 is PLS-like and, at full rank, tau=1 is OLS-like. The implementation has no PCR endpoint.

### Appropriate uses

Exploring the continuum between covariance-driven PLS and inverse-covariance/OLS-like directions.

### Limits and validation

Current tau uses PLS at 0 and full-rank OLS-like weighting at 1; it has no PCR endpoint and differs from other continuum-regression parameterizations.

### Implementation

The default eigensystem path implements this tau convention. The optional legacy NIPALS solver uses a different score-rescaling heuristic, so solver and tau must be reported together.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_continuum_regression_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L124). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.latent import continuum_regression
result = continuum_regression(X, y)
```

Source signature: `continuum_regression(X, y, *, tau: float = 0.5, n_components: int = 2)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8867)).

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