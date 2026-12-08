# `continuum_regression` — Continuum Regression (Stone & Brooks 1990)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-06`

## Description

Continuum regression (interpolates PLS / OLS)

> **Registry note** — The portable n4m C++ implementation defines the comparison basis for the fractional covariance profile. The in-repository NumPy calculation is an analytical control. The stock R `JICO::continuum` call is an external comparison with its own parameterization.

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

The first direction uses the fractional covariance power $(\mathbf X^T\mathbf X)^{-\tau}\mathbf X^T\mathbf y$. Subsequent components use SIMPLS deflation. At $\tau=0$ the direction is PLS-like. At $\tau=1$ it is OLS-like on full-rank data.

### Appropriate uses

Exploring the continuum between covariance-driven PLS and inverse-covariance/OLS-like directions.

### Limits and validation

The package archives record tau and the solver with each comparison. JICO defines gamma values of 0 for OLS and 0.5 for PLS, with large gamma values approaching PCR. A measured difference at equal numeric tau and gamma describes the two documented profiles.

### Implementation

The default eigensystem path applies the fractional covariance power. The explicit NIPALS solver rescales scores and has its own comparison profile.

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