# `pls` — PLS regression (SIMPLS)

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`
 · [Qualification](#qualification)

## Description

SIMPLS PLS regression baseline

> **Registry note** — Centered, unscaled scalar PLS. SIMPLS, sklearn NIPALS and IKPLS algorithm 1 are compared with the same component count and units.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `X` | `—` | `required` | current public binding signature |
| `y` | `—` | `required` | current public binding signature |
| `n_components` | `int` | `2` | current public binding signature |
| `pls_components` | `—` | `None` | current public binding signature |
| `cv` | `int` | `5` | current public binding signature |
| `fold_ids` | `—` | `None` | current public binding signature |
| `center_x` | `bool \| None` | `None` | current public binding signature |
| `scale_x` | `bool \| None` | `None` | current public binding signature |
| `center_y` | `bool \| None` | `None` | current public binding signature |
| `scale_y` | `bool \| None` | `None` | current public binding signature |
| `cuda_pls_parallel_folds` | `bool \| None` | `None` | current public binding signature |
| `cuda_pls_min_device_features` | `int \| None` | `None` | current public binding signature |
| `cuda_pls_many_batched` | `bool \| None` | `None` | current public binding signature |

## Explanations

### Bibliographic source

de Jong, S. (1993). *SIMPLS: an alternative approach to partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 18(3), 251--263. DOI [10.1016/0169-7439(93)85002-X](https://doi.org/10.1016/0169-7439(93)85002-X).

### Mathematical principle

Partial Least Squares regression seeks a set of latent directions in the predictor space that maximise the *covariance* with the response, in contrast to PCA which maximises only the variance of $\mathbf{X}$.

Given centred $\mathbf{X} \in \mathbb{R}^{n\times p}$ and $\mathbf{Y} \in \mathbb{R}^{n\times q}$, the first PLS component is the unit-norm direction $\mathbf{w}_1$ maximising $\operatorname{Cov}(\mathbf{X}\mathbf{w}_1, \mathbf{Y})$. Closed form: $\mathbf{w}_1 \propto \mathbf{X}^{\top}\mathbf{Y}$ (or its dominant left singular vector when $q>1$). Subsequent components are extracted from the deflated residual matrix so the resulting scores $\mathbf{T} = \mathbf{X}\mathbf{W}$ are orthogonal.

**SIMPLS** (de Jong 1993) is algebraically equivalent to NIPALS but computes the loading weights directly from the cross-product $\mathbf{S} = \mathbf{X}^{\top}\mathbf{Y}$ without re-deflating $\mathbf{X}$ at each step. This avoids accumulating floating-point error from iterative deflation and runs in roughly half the time of NIPALS for the same number of components. SIMPLS is the variant exposed by MATLAB's `plsregress`.

Once $k$ latent scores have been extracted the regression coefficients are reconstructed as $\mathbf{B} = \mathbf{W}(\mathbf{P}^{\top}\mathbf{W})^{-1}\mathbf{Q}^{\top}$, where $\mathbf{P}, \mathbf{Q}$ are the X- and Y-loadings. Predictions on new $\mathbf{X}^{\star}$ follow $\hat{\mathbf{Y}} = \mathbf{X}^{\star}\mathbf{B} + \bar{\mathbf{y}}$. The choice of $k$ trades bias and variance: use cross-validated PRESS or the one-SE rule of Hastie et al. (2009) to select it.

### Appropriate uses

Linear multivariate calibration when predictors are numerous, collinear, and response-linked latent directions are useful.

### Limits and validation

Predictions remain linear in X; component count and preprocessing must be validated without leaking validation samples.

The default standardized SIMPLS fit uses sample standard deviations from calibration.

### Implementation

Dispatched through `Algorithm.PLS_REGRESSION` + `Solver.SIMPLS` in libn4m (the `n4m_model_fit` C entry point). The same `Model.fit` / `Model.predict` surface is used by every binding. NIPALS, SVD, power-iteration, randomised-SVD, orthogonal-scores, kernel and wide-kernel solver variants are all available — see the `Solver` enum.

The catalog method `models.pls.pls_fit_simple` (C ABI `n4m_estimators_pls_fit`, Python role `n4m.roles.SimplePLS`, `n4m.estimators.regression.latent.pls`) is the fixed SIMPLS profile of this page. Its only parameter is `n_components` (default 2). X and Y are both centred and scaled to unit sample standard deviation (divisor $n-1$) on the calibration rows, SIMPLS is fitted on all response columns together, and the coefficients are returned in the original units with `x_mean` and `y_mean`, so predictions are $\bar{\mathbf y}+(\mathbf x-\bar{\mathbf x})\mathbf B$. The registry note above (centred, unscaled) describes the registry comparison and not this profile. The equivalence of SIMPLS and NIPALS stated in the principle section holds to rounding error for one response in the parity cells of the limits section; with several responses the two deflations give different models (3.2e-2 in the three-response cell), and this profile is SIMPLS.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

## Qualification

Primary reference: mdatools::pls(method='simpls', scale=TRUE) 0.15.0.
SIMPLS with calibration centering and sample-standardization of predictors and responses.

[Package source or manual](https://rdrr.io/cran/mdatools/man/pls.html)

- Secondary: sklearn.cross_decomposition.PLSRegression 1.9.1 (`equivalent-on-domain`). One response. With several responses sklearn PLSRegression (NIPALS deflation) differs from the native SIMPLS by 3.2e-2.
  Former primary. sklearn.cross_decomposition.PLSRegression(scale=True). Measured by benchmarks/cross_binding/model_references (atol 1e-12, rtol 1e-10).

- Secondary: ikpls 6.3.0 (`equivalent-on-domain`). One response. With several responses ikpls (NIPALS) differs from the native SIMPLS by 3e-2.
  ikpls.numpy.PLS(algorithm=1) with centred and standardised X and Y. Measured by benchmarks/cross_binding/model_references (atol 1e-12, rtol 1e-10).

- Secondary: mixOmics::pls 6.26.0 (`equivalent-on-domain`). One response. With several responses mixOmics regression mode (NIPALS) differs from the native SIMPLS by 3e-2.
  mixOmics::pls(mode='regression', scale=TRUE) 6.26.0. Measured by benchmarks/cross_binding/model_references (atol 1e-12, rtol 1e-10).

SIMPLS with calibration centering and sample-standardization of predictors and responses.
Held-out predictions.

Three cells pass, including tall and wide PLS1 and three-response PLS2. Maximum absolute 5.64e-14 and relative 1.92e-12. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L337). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.estimators.regression.latent import pls
result = pls(X, y)
```

Source signature: `pls(X, y, *, n_components: int = 2, pls_components = None, cv: int = 5, fold_ids = None, center_x: bool | None = None, scale_x: bool | None = None, center_y: bool | None = None, scale_y: bool | None = None, cuda_pls_parallel_folds: bool | None = None, cuda_pls_min_device_features: int | None = None, cuda_pls_many_batched: bool | None = None)` ([`n4m/_impl/native.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py#L8584)).

**R (source-verified):** [`pls(formula, data, ncomp = 2L, algo = "pls_nipals", na.action = stats::na.omit, ...)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/sklearn.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`pls_fit(X, Y, n_components)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/pls_fit.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- Qualification is declared in the method's qualification section.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)