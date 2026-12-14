# `continuum_regression` — Continuum regression (Stone and Brooks 1990)

_Group_: **Nonlinear / local** · _Registry tolerance_: `1e-06`
 · _Parity reference_: **published reference, recorded draws** (JICO::continuum (directions C))

## Description

Stone-Brooks continuum regression (OLS, PLS and PCR)

> **Registry note** — The role and direct bindings fit the Stone-Brooks (1990) continuum (alpha = 0 OLS, 0.5 PLS, towards 1 PCR) as JICO::continuum does. The historical C symbol with tau returns N4M_ERR_UNSUPPORTED. Use n4m_estimators_continuum_regression_fit_v2 with alpha.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | Number of latent components extracted (k). |
| `alpha` | `double` | `0.5` |  |
| `root_stop` | `enum` | `roundoff` | Choices: roundoff, tolerance |
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |

### Presets

`preset="<id>"` applies the values below. Fixed values are the package's conventions; an explicit other value is refused. Defaults are package argument defaults that an explicit value overrides. An explicit value equal to the catalog default counts as unset under a preset; use `preset="none"` to run with explicit options only.

| Preset | Reference | Fixed | Defaults |
|---|---|---|---|
| `jico_0_1` | JICO 0.1 continuum (nleqslv Newton, ftol=xtol=1e-8, 150 iterations) | `root_stop=tolerance` | — |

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

The native witness checks the stated analytic or limiting prediction through the public binding.

### Implementation

The fit result reports directions in consecutive target blocks of equal width.
The width is the largest fitted component count. Use direction_counts to read the
valid columns in each block. Unused columns contain NaN. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

JICO 0.1 continuum is the partial-output primary. Compare the columns of C up to sign for one to three components with preset=jico_0_1. This preset selects the package's root stopping rule. At alpha zero the first direction already solves ordinary least squares. Further directions then have no remaining response to explain. At alpha 0.9 the third reflectance direction differs by 3.30e-6 even though both roots meet the solver tolerance. Held-out predictions are outside this comparison.

### Sources and provenance

Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

## Qualification

Primary reference: JICO::continuum (directions C) 0.1.
Partial output for one response with preset=jico_0_1. Compare directions against the columns of JICO continuum(X, Y, lambda=0, gam=alpha/(1-alpha), om=n_components) up to sign, with caller-centred X and y and one to three components.

Test OLS at alpha=0, PLS at alpha=0.5 and the PCR limit on held-out rows.
Analytic OLS and limiting-profile predictions.

The native witness checks the stated analytic or limiting prediction through the public binding.
`bindings/python/tests/test_estimator_roles.py:test_continuum_regression_spans_ols_pls_and_pcr`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_continuum_regression_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L125) · [`n4m_estimators_continuum_regression_fit_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L122). Use the linked public header for the exact signature, configuration, and result handles.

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

- 📐 **Primary** — JICO::continuum (directions C) (R, established-package): Use preset=jico_0_1. Of 30 direction comparisons, 25 meet the elementwise budget. Four request directions after OLS (continuum-jico-exhausted-ols). The third direction at alpha 0.9 on reflectance differs by 3.30e-6 within the Newton stopping tolerance on the root (continuum-jico-root-stopping). For the original one-component comparison against normalized coefficients, 10 cells on common.spectra 45 x 8 and latent-reflectance 40 x 60, alpha in {0, 0.25, 0.5, 0.75, 0.9}: maximum absolute 3.86e-13, maximum budget ratio 0.176. JICO 0.1 with nleqslv 3.3.7, R 4.3.3. The default root_stop=roundoff differs by up to 4.54e-11 at alpha 0.9 (register continuum-jico-root-stopping). benchmarks/cross_binding/tests/test_partial_output_references.py::test_partial_output_reference. The native and published calls use the same calibration matrix.

- **Parity evidence** — Elementwise atol 1e-12 + rtol 1e-10 for the fitted directions. Additional columns after OLS are outside the identifiable subspace. The third reflectance direction at alpha=0.9 exceeds the elementwise budget by root stopping sensitivity. `benchmarks/cross_binding/tests/test_partial_output_references.py:test_partial_output_reference`; protocol in [selector published references](../parity/selector_published_references.md). Timings and the per-case comparison are in the anchored campaign.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)