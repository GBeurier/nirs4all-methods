# `pls` — PLS regression (SIMPLS)

_Group_: **Core PLS** · _Registry tolerance_: `1e-08`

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

Reference implementations and parity of `models.pls.pls_fit_simple` (scaled SIMPLS, see the implementation section). The primary reference is scikit-learn 1.9.1 `PLSRegression(scale=True)` (established package; Pedregosa et al. 2011, J. Mach. Learn. Res. 12(85), 2825–2830, <https://jmlr.org/papers/v12/pedregosa11a.html>). With one response, a tall 60x10 design with 3 components and a wide 25x40 design with 4 components agree on held-out rows within atol 1e-12 + rtol 1e-10 (max abs 5.3e-15, max rel 2.1e-14). With three responses (50x15, 3 components) the two differ by 3.2e-2, recorded as outside the domain: `PLSRegression` deflates by NIPALS PLS2 and the native fit is SIMPLS. Secondaries: `ikpls` 6.3.0 (`ikpls.numpy.PLS(algorithm=1)` on centred and standardised X and Y; Engstrøm et al. 2024, J. Open Source Softw. 9(99), 6533, DOI [10.21105/joss.06533](https://doi.org/10.21105/joss.06533)) and R `mixOmics::pls(mode = "regression", scale = TRUE)` 6.26.0 (Rohart et al. 2017, PLoS Comput. Biol. 13(11), e1005752, DOI [10.1371/journal.pcbi.1005752](https://doi.org/10.1371/journal.pcbi.1005752)) are equivalent on the one-response domain (max abs 2.2e-15 and 3.6e-15) and differ by 3.2e-2 with three responses (NIPALS against SIMPLS). R `pls::plsr(method = "simpls")` 2.8-5 (Mevik & Wehrens 2007, J. Stat. Softw. 18(2), DOI [10.18637/jss.v018.i02](https://doi.org/10.18637/jss.v018.i02)), fitted on centred X and standardised X and Y, is equivalent for one and for three responses (3 cells, max abs 5.9e-14, max rel 2.0e-12). The catalog profile `scaled_pls1_held_out_v1` additionally compares scikit-learn 1.4.2 on independent Student-t rows at 2e-10. Reproduce the cells with `python -m benchmarks.cross_binding.model_references.run --only models.pls.pls_fit_simple`. All article records cited here were checked against Crossref (the scikit-learn page against the JMLR site).

### Implementation

Dispatched through `Algorithm.PLS_REGRESSION` + `Solver.SIMPLS` in libn4m (the `n4m_model_fit` C entry point). The same `Model.fit` / `Model.predict` surface is used by every binding. NIPALS, SVD, power-iteration, randomised-SVD, orthogonal-scores, kernel and wide-kernel solver variants are all available — see the `Solver` enum.

The catalog method `models.pls.pls_fit_simple` (C ABI `n4m_estimators_pls_fit`, Python role `n4m.roles.SimplePLS`, `n4m.estimators.regression.latent.pls`) is the fixed SIMPLS profile of this page. Its only parameter is `n_components` (default 2). X and Y are both centred and scaled to unit sample standard deviation (divisor $n-1$) on the calibration rows, SIMPLS is fitted on all response columns together, and the coefficients are returned in the original units with `x_mean` and `y_mean`, so predictions are $\bar{\mathbf y}+(\mathbf x-\bar{\mathbf x})\mathbf B$. The registry note above (centred, unscaled) describes the registry comparison and not this profile. The equivalence of SIMPLS and NIPALS stated in the principle section holds to rounding error for one response in the parity cells of the limits section; with several responses the two deflations give different models (3.2e-2 in the three-response cell), and this profile is SIMPLS.

### Sources and provenance

Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_estimators_pls_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimators/regression.h#L291). Use the linked public header for the exact signature, configuration, and result handles.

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

- 📐 **`ref.python_ikpls`** (python · ikpls) — `ikpls` 1.2.2.post1 · strict (rmse_rel ≤ 1e-08) — ikpls.numpy_ikpls.PLS algorithm 1 with centering and without feature or response scaling.

- 📐 **`ref.python_scikit_learn`** (python · python) — `scikit-learn` 1.4.2 · strict (rmse_rel ≤ 1e-08) — sklearn.cross_decomposition.PLSRegression(scale=False).

- 📐 **`ref.r_mixomics`** (R · mixOmics) — `mixOmics` 6.26.0 · strict (rmse_rel ≤ 1e-08) — Bioconductor mixOmics::pls(mode='regression', scale=FALSE).

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 1e-08) — R pls::plsr(method='simpls', scale=FALSE).

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)