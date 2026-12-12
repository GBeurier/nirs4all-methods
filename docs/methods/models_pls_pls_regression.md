# `pls_regression` — n4m.estimators.regression.latent.pls_regression

_Namespace_: **`n4m.estimators.regression.latent`** · _Fully-qualified_: `n4m.estimators.regression.latent.pls_regression` · _Catalog id_: `models.pls.pls_regression`

## API surface

**C ABI (ABI 2):** [`n4m_model_fit`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/n4m.h#L437). Use the linked public header for the exact signature, configuration, and result handles.

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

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

Reference implementations and parity. Primary: R `pls::plsr` 2.8-5 (R 4.3.3, established package, deterministic), with the native solver mapped to the package method: `simpls` to `simpls`; `nipals` and `orthogonal_scores` to `oscorespls` (tolerance set to machine epsilon squared and 1e5 iterations, because its default tolerance limits several-response agreement to about 1e-10); `kernel_algorithm` to `kernelpls`; `wide_kernel` to `widekernelpls`. `pls::plsr` scales $X$ only, so the adapter divides the responses by their standard deviation before the fit and multiplies back. The `svd`, `power` and `randomized_svd` solvers have no counterpart in the package and no reference cell. 39 cells (tall and wide designs, one and several responses, `scale_x` and `scale_y` on and off, predictions and, where available, scores; `wide_kernel` only on the wide one-response design) agree with a maximum absolute difference of 1.0e-12 and a maximum relative difference of 1.0e-11, inside the budget |native − reference| ≤ 1e-12 + 1e-10 |reference|. Secondaries: mixOmics 6.26.0 `pls` (NIPALS, X and Y scaled together), equivalent, 5.3e-15 on 6 cells; ikpls 6.3.0 `ikpls.numpy.PLS(algorithm=1)` (NIPALS, one or several responses), equivalent, 6.7e-15 on 9 cells; scikit-learn 1.9.1 `PLSRegression`, equivalent-on-domain (NIPALS solver): with one response it agrees at the package defaults, and with several responses only when `tol` and `max_iter` are tightened (1e-30 and 1e5, 4.8e-14 on 6 cells), because at its defaults (`tol` 1e-6, `max_iter` 500) the power iteration stops early and the two results differ by 3.9e-5 to 6.0e-4 absolute (the two default-convergence cells, outside the budget). No decision is pending for this method. Reproduce with `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.pls.pls_regression`.

### Implementation

Generic role estimator `models.pls.pls_regression` (regressor and transformer, Python `n4m.roles.PLSRegression`) over `n4m_model_fit` with algorithm PLS regression; state is an N4MM model inside the N4ME format. Parameters: `n_components` (default 2), `solver` (`nipals` default, `simpls`, `orthogonal_scores`, `kernel_algorithm`, `wide_kernel`, `svd`, `power`, `randomized_svd`), and `center_x`, `scale_x`, `center_y`, `scale_y` (all true by default; scaling divides by the sample standard deviation, ddof 1). The iterative solvers run at the configuration defaults `tol` 1e-6 and 500 iterations, which the role does not expose.

### Sources and provenance

https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/0003-2670(86)80028-9; https://doi.org/10.1016/0169-7439(93)85002-X; https://doi.org/10.1002/cem.1180070104; https://doi.org/10.1002/cem.1180080204; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp

## Catalog note

PLS regression through the N4MM model life cycle (n4m_model_fit) with a selectable solver (nipals default, simpls, orthogonal_scores, kernel_algorithm, wide_kernel, svd, power, randomized_svd); centering and optional standard-deviation scaling of X and Y on the training rows, then an affine predictor with B = W (P^T W)^-1 Q^T. The primary reference is R pls::plsr 2.8-5, which agrees with the five solvers it covers to 1.0e-12 absolute over 39 cells; mixOmics 6.26.0, ikpls 6.3.0 and scikit-learn 1.9.1 are secondaries (scikit-learn agrees for several responses only with a tightened tolerance).


_See also_: [methods index](index.md).