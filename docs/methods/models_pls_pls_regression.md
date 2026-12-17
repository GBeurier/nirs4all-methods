# `pls_regression` — n4m.estimators.regression.latent.pls_regression

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.pls_regression` · _Catalog id_: `models.pls.pls_regression`

## API surface

**C ABI (ABI 2):** [`n4m_model_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/n4m.h#L437). Use the linked public header for the exact signature, configuration, and result handles.

**R** · [Usage example](https://methods.nirs4all.org/methods/models_pls_pls_regression.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1333)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/models_pls_pls_regression.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Wold, Sjöström & Eriksson (2001), *PLS-regression: a basic tool of chemometrics*, Chemometrics and Intelligent Laboratory Systems 58(2), 109–130, https://doi.org/10.1016/S0169-7439(01)00155-1 (the PLS regression model); Geladi & Kowalski (1986), *Partial least-squares regression: a tutorial*, Analytica Chimica Acta 185, 1–17, https://doi.org/10.1016/0003-2670(86)80028-9 (the NIPALS algorithm); de Jong (1993), *SIMPLS: an alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263, https://doi.org/10.1016/0169-7439(93)85002-X; Lindgren, Geladi & Wold (1993), *The kernel algorithm for PLS*, Journal of Chemometrics 7(1), 45–59, https://doi.org/10.1002/cem.1180070104 and Rännar, Lindgren, Geladi & Wold (1994), *A PLS kernel algorithm for data sets with many variables and fewer objects. Part 1: Theory and algorithm*, Journal of Chemometrics 8(2), 111–125, https://doi.org/10.1002/cem.1180080204 (the kernel solvers). The `svd`, `power` and `randomized_svd` solvers are n4m variants of NIPALS and cite no separate paper.

Reference implementations: R `pls::plsr`, Mevik & Wehrens (2007), *The pls Package: Principal Component and Partial Least Squares Regression in R*, Journal of Statistical Software 18(2), https://doi.org/10.18637/jss.v018.i02, and Liland, Mevik & Wehrens (2024), *pls: Partial Least Squares and Principal Component Regression*, R package version 2.8-5, https://CRAN.R-project.org/package=pls; R `mixOmics::pls` 6.26.0, Rohart, Gautier, Singh & Lê Cao (2017), *mixOmics: An R package for 'omics feature selection and multiple data integration*, PLOS Computational Biology 13(11), e1005752, https://doi.org/10.1371/journal.pcbi.1005752; Python `ikpls` 6.3.0, Engstrøm, Dreier, Jespersen & Pedersen (2024), *IKPLS: Improved Kernel Partial Least Squares and Fast Cross-Validation Algorithms for Python with CPU and GPU Implementations Using NumPy and JAX*, Journal of Open Source Software 9(99), 6533, https://doi.org/10.21105/joss.06533; scikit-learn 1.9.1 `PLSRegression`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

### Mathematical principle

PLS regression centers and (optionally) scales $X$ and $Y$ to unit sample standard deviation on the training rows, then extracts $k$ latent components $t_a = X_a w_a$ whose weights maximize the covariance between predictors and responses, deflates, and regresses $Y$ on the scores. The fitted model is the affine predictor $\hat Y = \bar y + (X-\bar x) B$ with $B = W(P^T W)^{-1} Q^T$. The `solver` selects how each component is found. `nipals` and `orthogonal_scores` alternate between an X score and a Y score and deflate $X$ by the score. `simpls` takes the dominant left singular vector of the deflated cross-product $X^T Y$ and deflates only that cross-product. `kernel_algorithm` and `wide_kernel` run the same alternation on the score kernel $X X^T u$, formed matrix-free as $X(X^T u)$. `svd`, `power` and `randomized_svd` take the dominant singular pair of $X_a^T Y$ by exact SVD, power iteration or a seeded random-start iteration, then deflate $X$. With several responses the iterated direction is accepted only when it is certified against the dominant singular pair of the deflated cross-covariance, which replaces it otherwise, so the result does not depend on an early stop of the inner iteration.

### Appropriate uses

General multivariate calibration of spectra to one or several responses, as the reference linear model and as a latent-score feature extractor ahead of another estimator.

### Limits and validation

The component count must be chosen by validation on held-out data; solvers can differ at the last digits and SIMPLS deflates only the cross-covariance, so multi-response scores are not identical across solvers. Scaling choices change the fitted subspace. The fit needs at least two rows and `n_components` at most min(rows, columns); a component whose cross-covariance does not exceed the numerical resolution is published as a flagged null component (zero columns, no contribution to the coefficients) and every later component is null as well.

Stock pls::plsr qualification uses scale_y=False. The native also exposes independent response scaling.

### Implementation

Generic role estimator `models.pls.pls_regression` (regressor and transformer, Python `n4m.roles.PLSRegression`) over `n4m_model_fit` with algorithm PLS regression; state is an N4MM model inside the N4ME format. Parameters: `n_components` (default 2), `solver` (`nipals` default, `simpls`, `orthogonal_scores`, `kernel_algorithm`, `wide_kernel`, `svd`, `power`, `randomized_svd`), and `center_x`, `scale_x`, `center_y`, `scale_y` (all true by default; scaling divides by the sample standard deviation, ddof 1). The iterative solvers run at the configuration defaults `tol` 1e-6 and 500 iterations, which the role does not expose.

### Sources and provenance

https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/0003-2670(86)80028-9; https://doi.org/10.1016/0169-7439(93)85002-X; https://doi.org/10.1002/cem.1180070104; https://doi.org/10.1002/cem.1180080204; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp

## Qualification

Primary reference: pls::plsr 2.8.5.
Centered X and Y, scale_y=FALSE. Map scale_x to scale and the native solver to simpls, oscorespls, kernelpls or widekernelpls (wide designs only). Tighten oscorespls to tol=eps^2 and maxit=100000.

[Package source or manual](https://rdrr.io/cran/pls/man/mvr.html)

- Secondary: mixOmics::pls 6.26.0 (`equivalent`).

- Secondary: sklearn.cross_decomposition.PLSRegression 1.9.1 (`equivalent-on-domain`). NIPALS solver; one response at the scikit-learn defaults. With several responses it agrees only with tol and max_iter tightened (the defaults tol=1e-6 and max_iter=500 stop the PLS2 power iteration early: 4e-5 to 6e-4 off).
  Former primary. Measured by benchmarks/cross_binding/model_references (atol 1e-12, rtol 1e-10).

- Secondary: ikpls.numpy.PLS(algorithm=1) 6.3.0 (`equivalent`).
  ikpls 6.3.0, NIPALS solver, one or several responses, scale_X and scale_Y free. Measured by benchmarks/cross_binding/model_references (atol 1e-12, rtol 1e-10).

- Secondary: ml-pls PLS.train and PLS.predict 4.4.1 (`equivalent-on-domain`). Single-response standardized NIPALS with two components.

- Secondary: fastpls.PLS(method='kernelpls', kernel='linear') 0.1.0 (`equivalent-on-domain`). Direct SIMPLS on unscaled predictors and centered response, one to three components.

Centered X and Y, scale_y=FALSE. Map scale_x to scale and the native solver to simpls, oscorespls, kernelpls or widekernelpls (wide designs only). Tighten oscorespls to tol=eps^2 and maxit=100000.
Held-out predictions.

26 cells pass with direct predictions and sign-aligned scores where applicable, maximum absolute 1.01e-12 and relative 5.51e-12. Elementwise atol 1e-12 + rtol 1e-10.
`benchmarks/cross_binding/tests/test_model_references.py:test_adapter_matches_its_declared_status`

## Catalog note

PLS regression with selectable latent solvers and independently configurable predictors and response centering and scaling. The fitted affine predictor uses calibration statistics.


_See also_: [methods index](index.md).