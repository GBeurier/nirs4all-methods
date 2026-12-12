# `continuum_regression` — Continuum regression (Stone and Brooks 1990)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-06`

## Description

Stone-Brooks continuum regression (OLS, PLS and PCR)

> **Registry note** — The role and direct bindings fit the Stone-Brooks (1990) continuum (alpha = 0 OLS, 0.5 PLS, towards 1 PCR) as JICO::continuum does. The historical C symbol with tau returns N4M_ERR_UNSUPPORTED. Use n4m_estimators_continuum_regression_fit_v2 with alpha.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `alpha` | `float` | `0.5` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |

## Explanations

### Bibliographic source

Stone, M. & Brooks, R. J. (1990). Continuum regression: cross-validated sequentially
constructed prediction embracing ordinary least squares, partial least squares and principal
components regression. Journal of the Royal Statistical Society: Series B 52(2), 237-258.
[DOI](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x).

Wang, P., Wang, H., Li, Q., Shen, D. & Liu, Y. (2024). Joint and individual component
regression. Journal of Computational and Graphical Statistics 33(3), 763-773.
[DOI](https://doi.org/10.1080/10618600.2023.2284227).

### Mathematical principle

Fit sequential directions that balance response covariance and predictor score variance.
Solve the stationary equation in the eigensystem of centred $X^\top X$, with each score
orthogonal to earlier scores. Then fit least squares on the retained scores. The default
refines the stationary root to roundoff.

With unit direction $w$, centred calibration predictors $X$ and response $y$, maximize
$(w^\top X^\top y)^2(w^\top X^\top Xw)^{\gamma-1}$, where $\gamma=\alpha/(1-\alpha)$. In the
eigenbasis of $X^\top X$ with eigenvalues $E$ and unit direction $z$, solve the constrained
fixed point $\rho=z^\top E z$. The balance gives ordinary least squares at $\alpha=0$, PLS at
$\alpha=1/2$ and approaches PCR as $\alpha\to1$. The admissible range is $0\le\alpha<1$.

### Appropriate uses

Select latent directions along a continuum between variance-oriented and response-oriented calibration.

Use this continuum to study how covariance with the response and predictor variance affect
calibration. The fit centres X and Y and keeps their original units. Fit each response
separately. Tune $\alpha$ and the number of components on training folds. A fit may exhaust
useful directions early, for example after one OLS direction at $\alpha=0$.

### Limits and validation

The JICO profile passed 95 of 96 cells at the strict budget, including the three earlier
warning cells. `45x8-seed122-alpha0.6-k4` still fails. Its fourth root starts near a pole,
the reference and n4m take different Newton steps, and the maximum prediction differences are
3.87459e-11 absolute and 1.47746e-9 relative. <a href="../divergence-register.html#continuum-jico-root-stopping">JICO root-stopping divergence and reproduction</a>.

### Implementation

The generic continuum regressor exposes root_stop and exports the fitted predictor. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

To match the primary R JICO 0.1 `continuum(lambda=0, gam=alpha/(1-alpha), om=n_components)`
and `C2beta`, use `root_stop=jico_0_1`. It replays the undamped Newton stopping convention of
nleqslv 3.3.7, with forward differences of nominal step $\sqrt{\epsilon}(1+|\rho|)$, residual
and relative step tolerances of 1e-8, and a
150-iteration cap. The generic estimator exposes this switch. The older direct `_fit_v2`
entry point uses roundoff. The historical tau entry point returns `N4M_ERR_UNSUPPORTED`.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_continuum_regression_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L124) · [`n4m_estimators_continuum_regression_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L121). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.latent import continuum_regression
result = continuum_regression(X, y)
```

Source signature: `continuum_regression(X, y, *, alpha: float = 0.5, n_components: int = 2)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8869)).

**R (source-verified):** [`continuum_regression(formula, data, ncomp = 2L, alpha = 0.5, na.action = stats::na.omit)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`continuum_regression(X, Y, n_components, alpha)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/continuum_regression.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_jico`** (R · r) — `JICO` 0.1 · strict (rmse_rel ≤ 1e-06) — JICO::continuum with lambda = 0 and gam = alpha / (1 - alpha).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)