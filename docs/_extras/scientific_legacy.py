"""Verified scientific overlay for the 73 legacy method catalogue entries.

``methods_bibliography.py`` is kept as an historical source.  This module is
the rendered, auditable layer: every entry identifies an intended use, an
implementation-specific limitation, and the source file used to verify it.
"""

from __future__ import annotations

from methods_bibliography import BIBLIOGRAPHY as _LEGACY


_REPOSITORY = "https://github.com/GBeurier/nirs4all-methods/blob/main/"


def _src(path: str) -> str:
    return f"Current implementation: [{path}]({_REPOSITORY}{path})."


# These annotations deliberately describe the shipped implementation rather
# than silently substituting the canonical algorithm suggested by its name.
_ANNOTATIONS: dict[str, tuple[str, str, str]] = {
    "pls": (
        "Linear multivariate calibration when predictors are numerous, collinear, and response-linked latent directions are useful.",
        "Predictions remain linear in X; component count and preprocessing must be validated without leaking validation samples.\n\n"
        "Reference implementations and parity of `models.pls.pls_fit_simple` (scaled SIMPLS, see the implementation section). "
        "The primary reference is R `pls::plsr(method = \"simpls\")` 2.8-5 (Mevik & Wehrens 2007, J. Stat. Softw. 18(2), DOI [10.18637/jss.v018.i02](https://doi.org/10.18637/jss.v018.i02)), "
        "fitted on centred X and standardised X and Y, the rule the native fixes: a tall 60x10 design with 3 components, a wide 25x40 design with 4 components "
        "and three responses (50x15, 3 components) agree on held-out rows within atol 1e-12 + rtol 1e-10 (3 cells, max abs 5.9e-14, max rel 2.0e-12). "
        "Secondaries: scikit-learn 1.9.1 `PLSRegression(scale=True)` (the former primary; Pedregosa et al. 2011, "
        "J. Mach. Learn. Res. 12(85), 2825–2830, <https://jmlr.org/papers/v12/pedregosa11a.html>) is equivalent on the one-response domain "
        "(max abs 5.3e-15, max rel 2.1e-14) and differs by 3.2e-2 with three responses: `PLSRegression` deflates by NIPALS PLS2 and the native fit is SIMPLS. "
        "`ikpls` 6.3.0 (`ikpls.numpy.PLS(algorithm=1)` on centred and standardised X and Y; Engstrøm et al. 2024, "
        "J. Open Source Softw. 9(99), 6533, DOI [10.21105/joss.06533](https://doi.org/10.21105/joss.06533)) and R `mixOmics::pls(mode = \"regression\", scale = TRUE)` "
        "6.26.0 (Rohart et al. 2017, PLoS Comput. Biol. 13(11), e1005752, DOI [10.1371/journal.pcbi.1005752](https://doi.org/10.1371/journal.pcbi.1005752)) "
        "are equivalent on the one-response domain (max abs 2.2e-15 and 3.6e-15) and differ by 3.2e-2 with three responses (NIPALS against SIMPLS). "
        "The catalog profile `scaled_pls1_held_out_v1` additionally compares scikit-learn 1.4.2 on independent Student-t rows at 2e-10. "
        "Reproduce the cells with `python -m benchmarks.cross_binding.model_references.run --only models.pls.pls_fit_simple`. "
        "All article records cited here were checked against Crossref (the scikit-learn page against the JMLR site).",
        _src("cpp/src/core/model.cpp"),
    ),
    "pcr": (
        "Baseline regression after unsupervised variance compression, especially when comparison with response-guided PLS is informative.",
        "High-variance principal components need not predict Y, so PCR can discard low-variance predictive directions. "
        "The default `scale_x = true` standardizes the columns, which changes the components relative to an unscaled PCR; "
        "the number of components cannot exceed min(n, p), and components beyond the resolved rank of X are returned as null components.\n\n"
        "Reference implementations and parity. The primary reference is R `pls::pcr` 2.8-5 (R 4.3.3; established package), "
        "called with `ncomp = n_components`, `center = TRUE` and `scale = scale_x`; "
        "`pls::pcr` has no response scaling, which corresponds to the native `scale_y = false`. "
        "Six held-out cells (tall 60x10 PLS1 with 3 components, wide 25x40 PLS1 with 4 components, 50x15 PLS2 with three responses and 3 components; "
        "`scale_x` false and true) are within atol 1e-12 + rtol 1e-10: max abs 3.6e-14, max rel 1.8e-12 over predictions and latent scores "
        "(scores compared after sign alignment). "
        "The secondary is scikit-learn 1.9.1 `Pipeline(StandardScaler, PCA(svd_solver='full'), LinearRegression)` "
        "(equivalent; the previous primary reference): the same six cells are within tolerance, max abs 3.6e-14, max rel 4.4e-13. "
        "Reproduce with `python -m benchmarks.cross_binding.model_references.run --only models.pls.pcr`. "
        "Package reference: Mevik & Wehrens (2007), as cited above; scikit-learn: Pedregosa et al. (2011), J. Mach. Learn. Res. 12(85), 2825–2830, "
        "<https://jmlr.org/papers/v12/pedregosa11a.html>.",
        _src("cpp/src/core/model.cpp"),
    ),
    "opls": (
        "Separating X variation correlated with Y from orthogonal spectral variation for interpretation and linear prediction.",
        "Orthogonal filtering is supervised and must be fitted inside each validation fold; it does not make the final predictor nonlinear.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "cppls": (
        "Classification or multivariate calibration where Canonical Powered PLS response weighting is useful.",
        "In the default path gamma is recorded but does not alter the fit; only the legacy SIMPLS path applies a gamma-dependent column rescaling.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "recursive_pls": (
        "Updating a linear calibration as new batches arrive without retaining and refitting the complete historical data set.",
        "Forgetting-factor updates can drift or forget rare regimes; sample order and batch composition affect the result.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "sparse_simpls": (
        "Joint linear prediction and variable screening when a compact wavelength set is required.",
        "The selected set depends on eta and component count; the default Chun--Keles-style path differs from the optional legacy thresholding path.",
        _src("cpp/src/core/model.cpp"),
    ),
    "group_sparse_pls": (
        "Group selection with predefined wavelength or variable groups, where whole groups enter or leave each latent component.",
        r"`keep_groups` fixes the number of X groups kept in each component, so it is a model-selection parameter: choose it, with `n_components`, inside the training folds. "
        r"By default X and Y are centred and divided by their column standard deviation (divisor $n-1$), as in `sgPLS::gPLS`; with `scale = false` they are centred only and the selection depends on the units of the columns. "
        r"A constant column cannot be scaled and is refused. Groups whose score ties with the threshold are all removed, so fewer than `keep_groups` groups can remain; if every group is removed the fit is refused. "
        r"The groups of Y (`keepY`, `ind.block.y` of gPLS) are not exposed: every response is kept. "
        r"`keep_groups` equal to the number of groups (or 0) gives NIPALS PLS2 on the scaled data, which equals SIMPLS for one response only." "\n\n"
        r"Reference implementations and parity. Primary reference: R `sgPLS::gPLS` 1.8.1 with `predict.gPLS` (Liquet, Lafaye de Micheaux and Broc; Liquet et al. 2016), status within the budget. "
        r"18 cells (two seeds; 40 calibration rows of raw spectra, 15 held-out rows; 12 features in 3 groups of 4 or 4 unequal groups of 2, 5, 2 and 3; 1 to 3 responses; 1 to 3 components with `keepX` from one group to all groups, varying by component; regression and canonical modes; `scale` true and false) agree to 1.2e-14 absolute and 1.5e-13 relative ($|a-b|\le10^{-12}+10^{-10}|b|$). "
        r"`predict.gPLS` requires `scale = TRUE`; for the two `scale = FALSE` cells the harness applies its formula with unit scales to the package's own fit. "
        r"No secondary reference is declared. "
        r"Before Methods 1.7.0 the role fitted SIMPLS and then shrank the coefficient groups once (`group_lambda`); with penalties it differed from gPLS by 0.35 to 0.74. The historical `n4m_estimators_group_sparse_pls_fit` returns `N4M_ERR_UNSUPPORTED`. Direct bindings and the role share `n4m_estimators_group_sparse_pls_fit_v2`. "
        r"Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.sparse.group_sparse_pls`.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "fused_sparse_pls": (
        "Exploratory smoothing of adjacent regression coefficients for ordered spectral variables.",
        "This is four fixed neighbour-averaging passes, not a fused-lasso/total-variation optimizer; l1_lambda uses post-SIMPLS group shrinkage.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "sparse_pls_da": (
        "Sparse multiclass discrimination with one-hot responses and an interpretable wavelength subset.",
        r"The prediction surface emits an argmax class and one-hot output, not calibrated probabilities. The sparsity level $\eta$ and the number of components must be tuned on validation data; the active set grows with the component index and is not tied to one component. "
        r"The estimator follows the sparse PLS of `spls::splsda` (`select = simpls`) on the dummy-coded classes; the class is the largest decision score, not the LDA or logistic head that `splsda` fits on the sparse scores." "\n\n"
        r"Reference implementations and parity. Primary reference: R `spls::splsda` 2.3.2 (Chung, Chun and Keleş; the package of Chun and Keleş 2010). "
        r"Its stored sparse PLS fit (component `spls.fit`, `select = simpls`, `fit = simpls`, $\kappa=0.5$, `eps` $10^{-4}$, `maxstep` 100) is compared on the decision scores: "
        r"9 cells (60 rows, 20 columns, 2 to 4 classes, 1 to 3 components, $\eta$ 0.3 to 0.7, X standardized by the caller) agree to 2.2e-13 absolute, inside atol 1e-12 + rtol 1e-10. "
        r"`splsda` codes two classes by one column (the second level); the native keeps one column per class, whose last column carries the same scores. "
        r"Secondary reference: R `spls::spls(select = 'pls2', fit = 'simpls')` 2.3.2 on the one-hot response, known divergence: it deflates the response instead of X, so it agrees with one component (3 cells, 1.4e-14) and differs by 0.13 to 0.49 for two or three components. "
        r"The in-repository NumPy Chun and Keleş control used by the registry qualification also implements the `pls2` rule (known divergence for two or more components). "
        r"Before Methods 1.7.0 the native used the `pls2` rule. "
        r"Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.sparse.sparse_pls_da`.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "bagging_pls": (
        "Reducing variance by averaging PLS models fitted to bootstrap samples.",
        r"Bootstrap averaging does not correct systematic bias, and training cost grows with the number of estimators. "
        r"X and Y are centred once on the training means and the members are fitted on the bootstrap rows of the centred data without recentring, whereas Breiman's bagging refits the whole learner, centring included, on each bootstrap sample." "\n\n"
        r"Reference implementations and parity. Primary reference: R `pls::simpls.fit` 2.8.5 applied to the globally centred bootstrap rows (composed from a published SIMPLS primitive). "
        r"The bootstrap rows are recorded from scikit-learn `BaggingRegressor` (`RandomState.randint(0, n, n)` per member) and replayed through the `draws` input: 2 cells (30x12 with 10 members, 45x20 with 25 members, 9 held-out rows) agree to 6.9e-15 absolute, inside $|a-b|\le10^{-12}+10^{-10}|b|$. "
        r"Secondary reference: scikit-learn 1.9.1 `BaggingRegressor(PLSRegression(scale=False))` on the same rows, status known divergence: it recentres every member on its bootstrap sample, and held-out predictions differ by up to 1.8e-2 (a per-member-centred PLS on the recorded rows reproduces it to 2.2e-16). "
        r"Re-run: `python -m benchmarks.cross_binding.qualify_draws_published --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.ensembles.bagging_pls`.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "boosting_pls": (
        "Stagewise fitting of linear PLS base learners to residuals when shrinkage across stages gives a more stable calibration than choosing one number of PLS components.",
        r"The summed coefficient matrices define one linear predictor; the estimator cannot recover nonlinear X--Y relations. "
        r"`n_estimators`, `learning_rate` and `n_components` must be tuned on validation data inside the training folds, since the number of stages and the learning rate regularize the fit. "
        r"Every stage reuses all training rows (there is no resampling), and X and Y are centred but not scaled." "\n\n"
        r"Reference implementations and parity. Primary reference: R `pls::simpls.fit` 2.8.5 (Liland, Mevik and Wehrens) applied by the adapter to the centred successive residuals with the same shrinkage update; this is composed from a published SIMPLS primitive and no published boosting-PLS package was used. "
        r"The anchored campaign compared it with the SDK results in 8 scopes, all within the budget $|a-b|\le10^{-12}+10^{-10}|b|$, with a largest difference of 9.1e-16. "
        r"Secondary reference: R `mboost::glmboost` 2.9.11 (Bühlmann and Hothorn, 2007; `family = Gaussian()`, `center = TRUE`, `mstop` = `n_estimators`, `nu` = `learning_rate`), status known divergence. "
        r"`glmboost` boosts one predictor per step, whereas the native boosts a PLS regression of the residuals, and `n_components` has no counterpart: in 4 cells (50 rows, 14 columns, 15 held-out rows) held-out predictions differ by 0.41 to 0.73 absolute. "
        r"It is therefore a related method, not a reference for this estimator. No open decision. "
        r"Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.ensembles.boosting_pls`.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "random_subspace_pls": (
        "Ensembling PLS fits across random wavelength subsets to reduce dependence on any one correlated region.",
        "Small subspaces can omit important bands and large ensembles increase fitting cost; the random seed affects the selected subsets.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "weighted_pls": (
        "Calibration with known nonnegative sample reliabilities, frequency weights, or deliberate regime reweighting.",
        "Weights change the estimand and require substantive justification; zero or extreme weights reduce effective sample size.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "robust_pls": (
        "Calibration containing moderate response or leverage contamination where robust residual weighting is justified.",
        "The default PRM-style path uses Fair weights and reinterprets huber_k as its tuning constant; Huber IRLS is available only in legacy mode.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "ridge_pls": (
        "Stabilizing latent calibration when the predictor cross-product is ill-conditioned.",
        "The ridge penalty is applied by augmenting X and Y before PLS, so it changes latent directions as well as coefficient shrinkage.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "continuum_regression": (
        "Exploring the continuum between ordinary least squares, PLS and principal components regression with one criterion.",
        r"X and Y are centred but not scaled, so the result depends on the units of the columns. `alpha` is in $[0,1)$; $\alpha=1$ (PCR) is refused, and values close to 1 approach PCR with a slowly growing number of Newton steps. "
        r"Each response column is fitted on its own, as in the univariate criterion of Stone and Brooks. Fewer than `n_components` components are returned when the criterion has no further direction (for example at $\alpha=0$, where the first component already gives the OLS fit). "
        r"$\alpha$ and the number of components must be chosen inside the training folds." "\n\n"
        r"Reference implementations and parity. Primary reference: R `JICO::continuum` 0.1 (Wang, CRAN; the continuum-regression solver of Wang et al. 2024) with `lambda = 0` and `gam` $=\alpha/(1-\alpha)$, whose weights `C` are regressed by the package's own `C2beta`. "
        r"With 45 calibration rows, 8 columns, 15 held-out rows, $\alpha\in\{0,0.1,0.25,0.4,0.5,0.6,0.75,0.9\}$ and 1 to 4 components (96 cells, three seeds), 93 cells are within atol 1e-12 + rtol 1e-10 and three are outside, by 6.4e-12 to 3.4e-10 (worst budget ratio 25). "
        r"JICO solves the fixed point $\rho=\mathbf z^\top\mathbf E\mathbf z$ with `nleqslv` (Newton, default tolerances $10^{-8}$), the native to rounding: a 50-digit `mpmath` replay of the same algorithm is 2e-15 to 5e-15 from the native and 6.4e-12 to 3.4e-10 from JICO on those cells, so they are a justified Warning (JICO's root tolerance), not a native difference. "
        r"Checks of the continuum: $\alpha=0.5$ gives PLS (SIMPLS on centred data) and $\alpha=0$ with one component OLS within 1e-10, and $\alpha=0.999999$ is within 1e-3 of PCR (test `test_continuum_regression_spans_ols_pls_and_pcr`). "
        r"Before Methods 1.7.0 the role fitted the family $(\mathbf X^\top\mathbf X)^{-\tau}\mathbf X^\top\mathbf y$ followed by SIMPLS, which is not the Stone-Brooks criterion for $0<\tau<1$ (it matched JICO only at $\tau=0$, PLS, and $\tau=1$, OLS; the earlier $\tau=0.5$ agreement compared JICO's auxiliary output `a`, which JICO itself does not use). "
        r"The historical `n4m_estimators_continuum_regression_fit` returns `N4M_ERR_UNSUPPORTED`. Direct bindings and the role share `n4m_estimators_continuum_regression_fit_v2` with `alpha`. "
        r"Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.regularized.continuum_regression`.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "kernel_pls_rbf": (
        "Nonlinear calibration when similarity in a chosen kernel space is scientifically plausible.",
        "Prediction needs all training rows, costs O(n_train*n_new), and training stores an O(n_train^2) Gram matrix; kernel parameters require nested validation.",
        _src("cpp/src/core/kernel_pls.cpp"),
    ),
    "lw_pls": (
        "Local nonlinear calibration where each query is well represented by nearby calibration samples.",
        r"Each query gets a separate weighted model, and the fitted state is the training set, so prediction cost grows with the number of training rows. "
        r"Distance scaling, the bandwidth and poor neighbourhood coverage can dominate predictions. In `weighted` mode the distances use the rows as given, so the caller must scale the columns; `n_neighbors` only sets the bandwidth and has to lie between `n_components` + 1 and the number of training rows. "
        r"If all weights are negligible the fit falls back to uniform weights. Several responses are fitted one at a time with the same weights." "\n\n"
        r"Reference implementations and parity. Primary reference: R `lwpls::lwpls_fit` 0.3.0 (Goueguel, CRAN; its documentation cites Kim et al. 2011), an independent published implementation, weighted mode, status within the budget $|a-b|\le10^{-12}+10^{-10}|b|$. "
        r"The mapping is `num_comp = n_components`, `localization = max(1, n_neighbors / 2)`, `neighbors = NULL` (every calibration row), `similarity = euclidean`, `scale = FALSE`, `robust = FALSE`, `sparsity = 0`. "
        r"6 cells (50 calibration rows, 12 columns, one response, `n_neighbors` 4, 10 and 24, 1 to 3 components, 15 held-out rows) agree to 8.9e-15 absolute and 4.8e-13 relative. "
        r"The `knn` mode has no reference counterpart and is not qualified against an independent implementation. The authors' code was not found. "
        r"Secondary reference: `sklearn_reference.WeightedLocalPLS`, the former primary, an in-repository adapter that applies query-local weighted centring and square-root row scaling and then scikit-learn `PLSRegression` for each response (composed from a published primitive, not an independent LW-PLS implementation), status equivalent: the anchored campaign compared it with the SDK results in 8 scopes, all within the budget, with a largest difference of 6.6e-16. "
        r"Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.local.lw_pls`. "
        r"[Package reference](https://cran.r-project.org/web/packages/lwpls/refman/lwpls.html)",
        _src("cpp/src/core/lw_pls.cpp"),
    ),
    "gpr_pls": (
        "Gaussian-process regression on a low-dimensional PLS representation when smooth nonlinear residual structure is expected.",
        "length_scale and noise_level are fixed inputs, amplitude is one, and no marginal-likelihood optimizer is run; seed is currently unused.",
        _src("cpp/src/core/gpr_pls.cpp"),
    ),
    "mb_pls": (
        "Joint calibration from explicitly defined predictor blocks such as instruments, spectral ranges, or sensor families.",
        "Block scaling determines influence: dividing a block by the square root of its width equalises the weight of blocks of different width only when their columns have comparable variance, "
        "and it does not use the block inertia. Because the model is PLS on the concatenated blocks, its outputs do not prove block-specific effects. "
        "At least two rows are required.\n\n"
        "Reference implementations and parity. All package comparisons use three equal 8-column blocks, 40 calibration rows and 15 held-out rows, "
        "one and two responses, 2 and 3 components, and the calibration preprocessing applied to the held-out rows (4 cells each, tolerance atol 1e-12 + rtol 1e-10). "
        "The primary reference is R `multiblock::mbpls` 0.8.10 (Liland, CRAN) with its defaults (`scale = FALSE`, `blockScale = \"sqrtnvar\"`, `pls::plsr` kernel PLS), "
        "with predictions from its fitted coefficients (`predict.mbpls` recentres a new batch): within, max abs 2.9e-15, max rel 2.1e-14. "
        "The former primary, the NumPy `numpy_reference.EqualBlockMBPLS` (composed from primitives, an analytical control), is an equivalent secondary: the anchored campaign compared it with the SDK results, all within the budget. "
        "Python `mbpls` 1.0.4 (NIPALS, `standardize=False` on blocks and responses centred beforehand; Baum & Vermue 2019, J. Open Source Softw. 4(34), 1190, "
        "DOI [10.21105/joss.01190](https://doi.org/10.21105/joss.01190)) is equivalent: 6.4e-15 and 3.0e-14. "
        "R `MBAnalysis::MBPLS` 2.1.1 (`scale = FALSE`, `scale.block = FALSE`, `scale.Y = FALSE`; Mahieu, Tchandao Mangamana, Vigneau & Cariou 2025, R package, "
        "<https://CRAN.R-project.org/package=MBAnalysis>) is equivalent: 3.6e-15 and 1.6e-14. "
        "Two comparisons are recorded as known divergences, not as failures of either side. R `ade4::mbpls` 1.7.24 (`option = \"uniform\"`; Bougeard & Dray 2018, "
        "J. Stat. Softw. 86(1), DOI [10.18637/jss.v086.i01](https://doi.org/10.18637/jss.v086.i01)) divides each block by the root of its own inertia whereas the native divides by the root of its width, "
        "so the two coincide only for standardized equal-width blocks and differ by 0.06 to 0.53 on three unscaled blocks (4 cells, none within tolerance). "
        "The earlier `multiblock::mbpls` covariance-weighting fit uses a different block weighting definition. "
        "Reproduce with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.mb_pls`. "
        "The article and package records were checked against Crossref or the output of R `citation()`.",
        _src("cpp/src/core/mb_pls.cpp"),
    ),
    "mir_pls": (
        "Experimental inverse-regression calibration in which a SIMPLS map from Y to X is algebraically inverted.",
        "This is an implementation-specific regularized pseudoinverse, not a standard mid-infrared preprocessing method or canonical MIR-PLS algorithm.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "so_pls": (
        "Sequential modelling of ordered data blocks after orthogonalizing each new block against previous block scores.",
        "Results depend on block order and component allocation; validation must repeat the complete sequential procedure (block order and every per-block component count) inside each training fold. "
        "The component allocation is an input; the native routine does not select it.\n\n"
        "Reference implementations and parity. The primary is the NumPy holdout calculation `numpy.sopls_holdout`, composed from primitives (an analytical control, not an independent package). "
        "The package comparison is R `multiblock::sopls` 0.8.10 (R 4.3.3; Liland 2025, package citation above), a secondary with status equivalent on a stated domain. "
        "Domain: the calibration fit (`$fitted` values) with one or two responses, three 8-column blocks, 40 calibration rows and the allocations (1,1,1), (2,1,1), (1,2,0) and (2,2,2): "
        "4 of 4 cells are within atol 1e-12 + rtol 1e-10 (max abs 1.3e-14, max rel 2.2e-13). "
        "With two responses the same four allocations are also within (max abs 3.1e-14, max rel 2.8e-13): multiblock::sopls takes each PLS2 weight as the first right singular vector of Y'T, "
        "which is the dominant left singular vector of X'Y that the native computes exactly (before Methods 1.7.0 the native inner NIPALS loop stopped at a squared score change of 1e-12, "
        "3.1e-10 to 6.4e-8 away). "
        "Outside the domain: held-out predictions. The stock `predict.sopls` does not reproduce the `$fitted` values of its own model on the calibration rows (up to 1.03 apart), "
        "so the 8 held-out cells (differences 0.05 to 0.87) are not a valid agreement check; whether the published predict departs from the paper is an open question that these cells do not settle. "
        "Reproduce with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.so_pls`. "
        "The article record was checked against Crossref.",
        _src("cpp/src/core/multiblock_extensions.cpp"),
    ),
    "on_pls": (
        "Multi-block exploratory modelling that separates globally joint, locally joint, and unique variation.",
        "Component interpretation is sensitive to block scaling and rank choices; predictive claims require external validation.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "rosa": (
        "Response-oriented sequential extraction across blocks when each component should be assigned to a contributing block.",
        "Greedy block selection and block scaling can change the extraction order and the resulting interpretation. "
        "The blocks are not scaled, so a block with larger variance or more columns can win the selection unless the caller scales the blocks beforehand. "
        "The selection is made on the calibration fit, so the number of components must be validated on rows not used for fitting.\n\n"
        "Reference implementations and parity. The primary is R `multiblock::rosa(canonical = TRUE)` 0.8.10 (R 4.3.3; the authors' package, "
        "Liland 2025, citation above), called with `validation = \"none\"` and predictions made on held-out rows, against the default `weight_rule = \"canonical\"`. "
        "With three 8-column blocks, 40 calibration rows, 15 held-out rows, one, two and three responses and 2, 3 and 4 components, 9 of 9 cells are within atol 1e-12 + rtol 1e-10 "
        "(max abs 2.0e-12, worst budget ratio 0.16). The responses are centred by the caller: for several responses the package subtracts `rep(colMeans(y), nrow(y))` "
        "from the column-major response matrix, which cycles through the means within each column (a reference defect, not reproduced: the native centres each response by its own mean, "
        "and on centred responses the package step is the identity). `multiblock::rosa(canonical = FALSE)` is an equivalent secondary for `weight_rule = \"pls2\"` "
        "(6 of 6 cells with two and three responses, max abs 3.6e-15). Before Methods 1.7.0 the native used the PLS2 rule for several responses, "
        "1.99, 2.11 and 0.24 (k = 2, 3, 4) from the default package fit on centred two-response data. The NumPy `numpy_reference.ROSA` (the previous primary reference) is equivalent on one response, where both rules coincide. "
        "The registry qualification (direct and R SDK) covers one and two components on tall normal and wide Student-t designs with a single response; "
        "the R recipe preserves the binary32 calibration targets of the paired SDK fit, and the results table reports the relative RMSE of the held-out predictions. "
        "Reproduce the cells with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.rosa`. "
        "The article record was checked against Crossref.",
        _src("cpp/src/core/multiblock_extensions.cpp"),
    ),
    "n_pls": (
        "Regression of multiway arrays while preserving tensor modes instead of unfolding all variables into one matrix.",
        r"Three-way arrays only (`mode_j` and `mode_k` give the two tensor modes of the flattened matrix). The number of components must be chosen inside the training folds; rank-one separable weights per component can underfit nonseparable structure. "
        r"The scale flags are ignored: X is centred across samples and Y by its mean, and any scaling is the caller's choice. The toolbox comparison covers one response; the multi-response extraction is a two-step SVD that has not been compared with the toolbox." "\n\n"
        r"Reference implementations and parity. Primary reference: `npls` and `npred` of the N-way Toolbox 3.5 (Bro and Andersson, University of Copenhagen; the authors' code), run in GNU Octave 10.3.0 (`OCTAVE_HOME` set to the conda prefix). "
        r"The toolbox is distributed under the GNU General Public License, version 2 or later, and is not stored in this repository: the archive "
        r"`https://ucphchemometrics.com/wp-content/uploads/2023/09/Nway-Version-3.5.zip` (SHA-256 `ea55dfe017c94eabcaccb82256dac60b085a28209ae977be5953a8885bace2a7`) is fetched into `~/.cache/n4m-references` (override with `N4M_REFERENCE_CACHE`) and checked against that digest. "
        r"Status within the budget $|a-b|\le10^{-12}+10^{-10}|b|$: 6 cells (40 x 6 x 5 arrays from two seeds, 1 to 3 components, one response, 12 held-out rows, calibration centring of X across samples and of y restored after `npred`) agree to 1.8e-15 absolute and 3.0e-14 relative. "
        r"Secondary reference 1: the in-repository NumPy `numpy_reference.NPLS`, an analytical control with the same two-SVD construction (status equivalent; the anchored campaign compared it with the SDK results in 4 scopes, largest difference 1.4e-15). "
        r"Secondary reference 2: TensorLy 0.10.0 (Kossaifi et al. 2019), PARAFAC of the centred calibration tensor followed by least squares on the sample factors, status known divergence: the PARAFAC factors ignore the response whereas the N-PLS components are supervised, and held-out predictions differ by 0.003 to 2.8 absolute in 6 cells. It is a related method, not a reference for this estimator. "
        r"CRAN `NPLStoolbox` 1.1.1 and `sNPLS` 1.0.41 were installed for the comparison but not used. No open decision. "
        r"Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.specialized.tensor_pls`.",
        _src("cpp/src/core/tensor_pls.cpp"),
    ),
    "o2pls": (
        "Two-block integration that separates joint predictive covariance from block-specific structured variation.",
        "Choose joint and orthogonal ranks within the resolved singular subspaces. The joint-SVD profile checks "
        "the requested dimensions and uses a relative singular-value cutoff of machine epsilon times the "
        "matrix dimension and largest singular value. The blocks are used as given: the fit neither centres nor scales them. "
        "The native refuses an orthogonal count above min(c - s, s), where s is the joint count plus the larger orthogonal count and c the column count of the block; "
        "the comparison runs record that `OmicsPLS::o2m` accepts such configurations, so agreement with OmicsPLS is established only inside the native domain.\n\n"
        "Reference implementations and parity. The primary is R `OmicsPLS::o2m` 2.1.0 (R 4.3.3; established package), "
        "called with `stripped = TRUE` on the uncentred blocks and `predict(XorY = \"X\")`. Five configurations with 24 X columns, 40 calibration rows and 15 held-out rows, "
        "Y with 2, 3, 4, 6 and 6 columns and (joint, X-orthogonal, Y-orthogonal) counts (1,0,0), (1,1,1), (2,1,1), (2,2,2) and (2,1,2), are all within atol 1e-12 + rtol 1e-10 "
        "(max abs 6.5e-13, max rel 3.0e-11). OmicsPLS forms its orthogonal residual by subtraction, which can lose precision near the predictive subspace, "
        "whereas the native works in the orthogonal complement. The secondary is the NumPy `numpy_reference.O2PLS` (equivalent; the previous primary reference). "
        "Registry qualification compares held-out predictions on identical tall Gaussian and wide Student-t fixtures with one or two joint components in the direct and R SDK modes; "
        "the R SDK controller passes the full calibration response matrix to `OmicsPLS::o2m`, and the [R qualification driver]"
        "(https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/qualification_drivers/omicspls_reference.R) "
        "runs either path on the recorded arrays. "
        "Reproduce the cells with `python -m benchmarks.cross_binding.model_references.run --only models.multiblock.o2pls`. "
        "Package citation: Bouhaddani et al. (2018), DOI [10.1186/s12859-018-2371-3](https://doi.org/10.1186/s12859-018-2371-3), "
        "checked against Crossref; [OmicsPLS on CRAN](https://cloud.r-project.org/web/packages/OmicsPLS/index.html).",
        _src("cpp/src/core/multiblock_extensions.cpp"),
    ),
    "di_pls": (
        "Adapting a linear calibration across labelled source and target domains with different predictor distributions.",
        "Domain-alignment penalties can remove predictive variation; target information and tuning must remain inside validation folds.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "ds": (
        "Transferring spectra from a secondary instrument to a reference instrument using paired standards.",
        "Requires representative paired transfer samples and a stable linear relation between instruments.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "pds": (
        "Local-window instrument standardization when wavelength-specific transfer maps are more plausible than one global map.",
        "Window width and paired-standard coverage control extrapolation; boundary wavelengths have less contextual support.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "ecr": (
        "Supervised dimension reduction that explicitly blends X variance and X--Y covariance before regression.",
        "alpha changes the eigensystem and must be validated; endpoint interpretations assume the implemented scaling and sequential deflation.",
        _src("cpp/src/core/ecr.cpp"),
    ),
    "pls_lda": (
        "Multiclass classification using supervised PLS scores followed by a shared-covariance Gaussian discriminant.",
        "LDA covariance assumptions apply in score space; score extraction and class imbalance must be handled inside validation.",
        _src("cpp/src/core/pls_lda.cpp"),
    ),
    "pls_qda": (
        "Classification on PLS scores when class-specific covariance matrices are supported by enough samples.",
        "Class priors are empirical in the current implementation; class-specific covariance estimates can be singular or unstable for small classes.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "pls_logistic": (
        "Multiclass probabilistic classification with a linear softmax model on a fixed PLS score representation.",
        "The softmax head uses fixed PLS scores, free intercepts and a slope penalty of 1e-4. The component count needs validation.",
        _src("cpp/src/core/pls_logistic.cpp"),
    ),
    "pls_glm": (
        "Generalized linear regression of continuous (Gaussian), count (Poisson) or proportion (binomial) responses on many collinear spectral predictors.",
        "Weights come from one GLM fit per column and component, so the Poisson and binomial fits cost p IRLS solves per component; X is not scaled (plsRglm scaleX = FALSE), and separable binomial data make the logit coefficients diverge.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "pls_cox": (
        "Risk scores for right-censored survival times from high-dimensional spectra, where a direct Cox model is not identifiable.",
        r"Predictions are linear risk scores, not survival times, and only right-censored data are handled (Y has the time and the event indicator; no weights, strata or time-dependent covariates). Ties use the Breslow risk sets. "
        r"When an event direction strictly orders every nontrivial risk set, the unpenalized likelihood has no finite optimum and the fit returns `N4M_ERR_CONVERGENCE_FAILED`. The Newton-Raphson iteration is undamped. "
        r"The number of components, chosen inside the training folds, is capped at $\min(n-1,p)$." "\n\n"
        r"Reference implementations and parity. Primary reference: R `plsRcox::coxplsDR` 1.8.2 (Bertrand and Maumy-Bertrand; established package) with `survival` 3.8.3 and `mixOmics` 6.26.0 on R 4.3.3. "
        r"It fits PLS to the deviance residuals of the null Cox model and then a Cox model on the components, the method documented here; the package function `plsRcox::plsRcox` is a different partial-Cox method and is not used. "
        r"The adapter sets Breslow ties, `scaleY = FALSE` and the `coxph` tolerances `eps = 1e-12`, `iter.max = 200`. "
        r"Status within the budget $|a-b|\le10^{-12}+10^{-10}|b|$: 6 cells (70 rows, 16 columns, continuous and tied event times, 1 to 3 components) agree on the calibration and held-out linear predictors to 2.3e-12 absolute and 2.5e-10 relative. "
        r"Secondary reference: `survival::coxph` (Breslow) on the scores of `pls::oscorespls.fit` applied to the null-model deviance residuals (`survival` 3.8.3, `pls` 2.8.5), the earlier registry reference, status equivalent; the anchored campaign compared it with the SDK results in 2 scopes, largest difference 5.4e-16. "
        r"Strictly separated risk sets are a refusal here and have no counterpart in these references. No open decision. "
        r"Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only models.heads.pls_cox`.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "missing_aware_nipals": (
        "Latent regression when predictor matrices contain scattered missing entries and complete-case deletion is undesirable.",
        "Calibration needs at least two rows with complete responses. A component that reaches the iteration bound without convergence returns a convergence error.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "pls_diagnostic_t2": (
        "Flagging observations with unusual leverage in the fitted PLS score space.",
        "T-squared detects score-space leverage rather than large residuals; thresholds require an appropriate reference population.",
        _src("cpp/src/core/pls_diagnostics.cpp"),
    ),
    "pls_diagnostic_q": (
        "Flagging spectra poorly reconstructed by the retained latent X subspace.",
        "Q residuals do not detect all high-leverage points and are sensitive to preprocessing and component count.",
        _src("cpp/src/core/pls_diagnostics.cpp"),
    ),
    "pls_diagnostic_dmodx": (
        "Standardizing X reconstruction distance for model-population screening.",
        "The implementation uses p-a degrees of freedom and a reference residual scale; without reference data sigma is fixed to one.",
        _src("cpp/src/core/pls_diagnostics.cpp"),
    ),
    "pls_monitoring": (
        "Process or instrument monitoring with paired score-leverage and X-residual alarms from a PLS model of reference (phase-one) data.",
        r"Control limits are empirical reference quantiles, so a small reference set limits their resolution, and the reference statistics are in-sample for the PLS model fitted on the same rows. "
        r"The PLS model needs the reference responses; at least two reference rows are required, a zero score variance is an error, and `alpha` must lie in $(0,1)$. "
        r"The default flags standardize X and Y; the centring and scaling flags change $T^2$ and $Q$ and must follow the intended convention." "\n\n"
        r"Reference implementations and parity. Primary reference: an independent Python computation of the rank-one PLS geometry ($T^2$, $Q$ and the phase-one empirical quantile limits), composed from primitives. "
        r"The anchored campaign compared it with the SDK results in 20 scopes, all within the budget $|a-b|\le10^{-12}+10^{-10}|b|$, with a largest difference of 1.4e-14. "
        r"Secondary reference: R `mdatools::pls` 0.15.0 (Kucheryavskiy 2020), status equivalent on a domain. "
        r"The adapter calls `pls(ncomp, center, scale, method = 'simpls', cv = NULL)` with the native flags set equal to the package's (`center_x` = `center_y` = `center`, `scale_x` = `scale_y` = `scale`), takes $T^2$ and $Q$ of the calibration rows from the model and those of the monitored rows from `predict`, and applies the type-7 empirical $(1-\alpha)$ quantile of `stats::quantile` to the package's reference statistics. "
        r"On centred data (40 reference rows, 12 columns, 15 monitored rows; 2 components unscaled and 3 components standardized, plus an uncentred cell compared on $Q$ only) the monitored and reference statistics, the empirical limits and the alarms agree to 2.5e-14 absolute. "
        r"Outside this domain: the stock mdatools limits are moment based (`lim.type = 'ddmoments'`) and differ from the empirical quantiles by up to 3.8 at $\alpha=0.05$; on uncentred data stock $T^2$ divides squared scores by its PLS score eigenvalue instead of the centred sample variance and differs by up to 35; with the native default (standardize X and Y) against a centring-only mdatools fit, $Q$ alone is off by up to 15.6, so the flags must be set equal. "
        r"No open decision. Re-run: `python -m benchmarks.cross_binding.model_references.run --library build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.pls_monitoring`. "
        r"[Scientific qualification protocol](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#portable-c-executed-in-an-nirs4all-pipeline)",
        _src("cpp/src/core/pls_monitoring.cpp"),
    ),
    "approximate_press": (
        "Selecting PLS component count from leave-one-out prediction error on small data sets.",
        "The default performs n refits for every component count and is expensive; legacy mode uses a constant k/n inflation, not individual hat diagonals.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "one_se_rule": (
        "Choosing a parsimonious component count whose cross-validation error is statistically indistinguishable from the minimum.",
        "The result depends on fold construction and on how the standard error is computed across genuinely independent validation units.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "aom_preprocess": (
        "Automated comparison of candidate spectral preprocessing chains under an explicit validation protocol.",
        "Searching many chains increases selection bias; every fitted transform and chain choice must be confined to training folds.",
        _src("cpp/src/core/aom_preprocessing.cpp"),
    ),
    "aom_pls": (
        "Joint automated choice of preprocessing and PLS complexity for a defined calibration task.",
        "The selected pipeline is conditional on the candidate grid and validation split and needs an untouched external assessment.",
        _src("cpp/src/core/aom_preprocessing.cpp"),
    ),
    "pop_pls": (
        "Population-based search over PLS model configurations when exhaustive enumeration is impractical.",
        "Stochastic search has no guarantee of the global optimum and must evaluate candidates on leakage-free validation data.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "variable_select_vip": (
        "Ranking wavelengths by their aggregate contribution to response-oriented PLS components.",
        "VIP is model-dependent and correlated variables can share or exchange importance; a threshold of one is heuristic.",
        _src("cpp/src/core/variable_selection.cpp"),
    ),
    "variable_select_coef": (
        "Screening variables by fitted PLS coefficient magnitude when a compact linear predictor is desired.",
        "Coefficient magnitude depends on variable scaling and is unstable among correlated wavelengths.",
        _src("cpp/src/core/variable_selection.cpp"),
    ),
    "variable_select_sr": (
        "Ranking variables by selectivity ratio to favour explained target-related variance over residual variance.",
        "Scores depend on the fitted latent model and preprocessing; collinearity can distribute signal over neighbouring bands.",
        _src("cpp/src/core/variable_selection.cpp"),
    ),
    "spa_select": (
        "Selecting minimally collinear wavelengths for compact spectrometer or interpretable calibration designs.",
        "SPA's projection criterion is only indirectly response-aware and the starting variable/target subset size can change the result.",
        _src("cpp/src/core/spa_selection.cpp"),
    ),
    "stability_select": (
        "Ranking wavelengths by the stability (mean / sd) of their PLS coefficient over Monte Carlo calibration subsets, as in MC-UVE.",
        "No package implements the paper's elimination cutoff, so a declared top_k is kept; stochastic, single response, and to be refitted inside each validation fold.",
        _src("cpp/src/core/stability_selection.cpp"),
    ),
    "uve_select": (
        "Eliminating variables whose PLS coefficient stability over the training folds does not exceed that of added low-amplitude random variables.",
        "The cutoff depends on the folds and on the number of artificial variables; UVE must be rerun inside each validation fold.",
        _src("cpp/src/core/uve_selection.cpp"),
    ),
    "cars_select": (
        "Competitive wavelength reduction by Monte Carlo PLS fits, an exponentially decreasing retained fraction and adaptive reweighted sampling.",
        "CARS is stochastic and keeps the subset of least RMSECV among many, so that RMSECV is optimistic; nested or external validation is required.",
        _src("cpp/src/core/cars_selection.cpp"),
    ),
    "random_frog_select": (
        "Estimating variable selection probabilities from a reversible-jump-like chain over PLS variable subsets.",
        "Finite-chain probabilities depend on the chain length, initial size and draws; they are not Bayesian posterior probabilities, and top_k sets the subset size.",
        _src("cpp/src/core/random_frog_selection.cpp"),
    ),
    "scars_select": (
        "CARS with coefficient stability over Monte Carlo fits, rather than coefficient magnitude, as the competition weight.",
        "No published implementation exists and the paper leaves choices open (documented here); the subset of least RMSECV is optimistic.",
        _src("cpp/src/core/scars_selection.cpp"),
    ),
    "ga_select": (
        "Leardi's hybrid genetic algorithm with backward stepwise elimination, repeated over independent runs, for small high-variance spectral subsets.",
        "The search is stochastic and reuses the CV data heavily; set the number of evaluations with care and validate the selection externally.",
        _src("cpp/src/core/ga_selection.cpp"),
    ),
    "pso_select": (
        "Population-based exploration of binary wavelength masks under a PLS cross-validation RMSE.",
        "Binary PSO has no global-optimum guarantee and can overfit the queried folds; masks with fewer than n_components variables are completed by a declared repair outside the paper.",
        _src("cpp/src/core/pso_selection.cpp"),
    ),
    "vissa_select": (
        "Iteratively shrinking the variable space by weighted binary matrix sampling while the RMSECV of the best sub-models improves.",
        "Thousands of sub-models per step make it costly; sampling weights are path-dependent and stochastic, so reported subsets need independent assessment.",
        _src("cpp/src/core/vissa_selection.cpp"),
    ),
    "shaving_select": (
        "Backward elimination of low-importance wavelengths to trace a nested sequence of compact PLS models.",
        "Removed variables cannot re-enter and correlated importance rankings are unstable; subset choice can overfit CV.",
        _src("cpp/src/core/shaving_selection.cpp"),
    ),
    "bve_select": (
        "Backward elimination of low-VIP variables on one calibration/test split.",
        "One random split decides the stopping point, so the selection varies with the split; correlated variables share VIP and need validation outside the split.",
        _src("cpp/src/core/bve_selection.cpp"),
    ),
    "rep_select": (
        "Parsimonious selection by repeating VIP backward elimination over random splits and keeping frequently selected variables.",
        "Frequencies depend on the number of repeats and the split ratio; the t-test step choice is heuristic and reuses the test rows.",
        _src("cpp/src/core/rep_selection.cpp"),
    ),
    "ipw_select": (
        "Iteratively reweighting predictors by their regression-coefficient importance to concentrate a PLS model on influential wavelengths.",
        "The update is heuristic and can amplify early ranking errors; convergence does not establish causal relevance.",
        _src("cpp/src/core/ipw_selection.cpp"),
    ),
    "st_select": (
        "Sparse PLS by soft-thresholding the loading weights, with the (components, shrinkage) pair chosen by cross-validated PRESS.",
        "The variables kept depend on the shrinkage grid and the random CV segments; the CV minimum over the grid is optimistic.",
        _src("cpp/src/core/st_selection.cpp"),
    ),
    "interval_select": (
        "Selecting contiguous spectral intervals when bands are expected to carry joint chemical information.",
        "The answer depends on interval partition and width; coarse boundaries can split or dilute informative peaks.",
        _src("cpp/src/core/interval_selection.cpp"),
    ),
    "bipls_select": (
        "Backward elimination of predefined spectral intervals using PLS validation error.",
        "Greedy deletion cannot recover removed intervals and repeated CV comparison can produce optimistic subset estimates.",
        _src("cpp/src/core/bipls_selection.cpp"),
    ),
    "sipls_select": (
        "Evaluating combinations of a small number of spectral intervals for interpretable regional models.",
        "Combination count grows rapidly and results depend on the initial interval grid and validation split.",
        _src("cpp/src/core/sipls_selection.cpp"),
    ),
    "t2_select": (
        "Screening variables by their contribution to leverage in the implemented PLS weight space.",
        "The cutoff uses a Beta quantile with an implementation-specific weight-based statistic, not the archived F-limit/top-k algorithm; min_selected may add variables.",
        _src("cpp/src/core/t2_selection.cpp"),
    ),
    "wvc_select": (
        "Ranking wavelengths by the shipped weighted variable-contribution score across sequential PLS1 components.",
        "The implementation uses PLS weights, score energy, and residual energy; it performs no SVD and should not be interpreted as a singular-value criterion.",
        _src("cpp/src/core/wvc_selection.cpp"),
    ),
    "wvc_threshold_select": (
        "Applying an explicit cutoff to WVC scores for a compact selected set.",
        "One cutoff max(score_threshold, threshold_factor*mean_score) is used, with a min_selected fallback; no competing-rule CV selection is performed.",
        _src("cpp/src/core/wvc_selection.cpp"),
    ),
    "emcuve_select": (
        "Voting over an ensemble of UVE runs, each with its own artificial variables, for a more stable wavelength screen.",
        "Members inherit the UVE cutoff caveats; the vote threshold sets the subset size, and stability is not evidence of mechanistic relevance.",
        _src("cpp/src/core/emcuve_selection.cpp"),
    ),
    "randomization_select": (
        "Permutation testing of individual wavelength association under a specified exchangeability null.",
        "Current selection uses p <= alpha without multiplicity correction; Benjamini--Hochberg is only a recommendation, not implemented.",
        _src("cpp/src/core/randomization_selection.cpp"),
    ),
    "iriv_select": (
        "Iteratively comparing variable subsets to classify informative and interfering wavelengths.",
        "Repeated random subset tests are stochastic and computationally expensive; significance labels depend on the sampled combinations.",
        _src("cpp/src/core/iriv_selection.cpp"),
    ),
    "irf_select": (
        "Searching contiguous wavelength intervals with random-frog proposals and a PLS cross-validation objective.",
        "IRF here means Interval Random Frog: it uses no random forest or interaction-aware tree importance, and depends on interval width and chain mixing.",
        _src("cpp/src/core/irf_selection.cpp"),
    ),
    "vip_spa_select": (
        "Seeding a low-collinearity SPA wavelength sequence from a response-aware VIP ranking.",
        "The hybrid is heuristic with no single canonical estimator; VIP and SPA tuning must be repeated within validation folds.",
        _src("cpp/src/core/vip_spa_selection.cpp"),
    ),
}


_OVERRIDES: dict[str, dict[str, str]] = {'approximate_press': {'implementation': 'Cost scales with n refits per component count. The '
                                         'compatibility-only legacy branch avoids those refits '
                                         'with a constant k/n residual inflation; it does not '
                                         'calculate observation-specific leverage h_ii.',
                       'paper': 'Allen, D. M. (1974). *The relationship between variable selection '
                                'and data augmentation and a method for prediction*. Technometrics '
                                '16(1), 125–127. Verified primary link: '
                                '[https://doi.org/10.1080/00401706.1974.10489157](https://doi.org/10.1080/00401706.1974.10489157).',
                       'principle': 'The default path computes prediction residual error sums of '
                                    'squares by leaving out each observation, refitting PLS, and '
                                    'predicting the held-out row for every requested component '
                                    'count. This is direct LOO PRESS rather than a hat-matrix '
                                    'shortcut.',
                       'title': 'PRESS by leave-one-out refitting'},
 'bagging_pls': {'paper': 'Breiman, L. (1996). *Bagging predictors*. Machine Learning 24(2), '
                          '123–140. — adapted for PLS by various chemometric authors. Verified '
                          'primary link: '
                          '[https://doi.org/10.1023/A:1018054314350](https://doi.org/10.1023/A:1018054314350).'},
 'bipls_select': {'paper': 'Leardi, R. & Nørgaard, L. (2004). *Sequential application of backward '
                           'interval partial least squares and genetic algorithms for the '
                           'selection of relevant spectral regions*. Journal of Chemometrics '
                           '18(11), 486–497. Verified primary link: '
                           '[https://doi.org/10.1002/cem.893](https://doi.org/10.1002/cem.893).'},
 'boosting_pls': {'implementation': (
                      r"`n4m_ensemble_boosting_pls_fit` (role regressor, state `n4mm`). "
                      r"Parameters: `n_components` (default 2), `n_estimators` (default 50) and "
                      r"`learning_rate` (default 0.1, in $(0,1]$). X and Y are centred by their "
                      r"column means and not scaled. Each stage runs SIMPLS with "
                      r"$\min(k,n-1,p)$ components on the current residual; the stored model is "
                      r"the accumulated coefficient matrix with the X and Y means. Cost is "
                      r"$M$ SIMPLS fits plus one $O(npq)$ residual update per stage."),
                  'paper': (
                      r"Zhang, M. H., Xu, Q. S. & Massart, D. L. (2005). *Boosting partial least "
                      r"squares*. Analytical Chemistry 77(5), 1423--1431. DOI "
                      r"[10.1021/ac048561m](https://doi.org/10.1021/ac048561m). Their boosting "
                      r"PLS combines shrunken PLS models, each with one component, fitted "
                      r"iteratively to the residuals; the shrinkage value and the number of "
                      r"iterations are its two tuning parameters." "\n\n"
                      r"Related stagewise fitting of residuals with shrinkage: Friedman, J. H. "
                      r"(2001). *Greedy function approximation: a gradient boosting machine*. "
                      r"Annals of Statistics 29(5), 1189--1232. DOI "
                      r"[10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451). "
                      r"Bühlmann, P. & Yu, B. (2003). *Boosting with the L2 loss: regression and "
                      r"classification*. Journal of the American Statistical Association 98(462), "
                      r"324--339. DOI "
                      r"[10.1198/016214503000125](https://doi.org/10.1198/016214503000125)."),
                  'principle': (
                      r"Centre $\mathbf X$ and $\mathbf Y$ by their column means. Set "
                      r"$\mathbf R_0=\mathbf Y_c$ and $\mathbf B_0=\mathbf 0$. At stage "
                      r"$m=1,\dots,M$ ($M$ = `n_estimators`) fit a SIMPLS regression with $k$ "
                      r"components (`n_components`) of $\mathbf R_{m-1}$ on $\mathbf X_c$, with "
                      r"coefficient matrix $\mathbf C_m$, then set "
                      r"$\mathbf B_m=\mathbf B_{m-1}+\nu\mathbf C_m$ and "
                      r"$\mathbf R_m=\mathbf R_{m-1}-\nu\mathbf X_c\mathbf C_m$, where "
                      r"$\nu\in(0,1]$ is the learning rate. The prediction is "
                      r"$(\mathbf x-\bar{\mathbf x})^\top\mathbf B_M+\bar{\mathbf y}$." "\n\n"
                      r"This is the stagewise refit of residuals with shrinkage of Zhang et al. "
                      r"(2005), whose base model has one PLS component ($k=1$); here the number "
                      r"of components per stage is a parameter. The sum of the base predictors "
                      r"is still one linear map from X to Y, so boosting changes the "
                      r"regularization path and not the model class."),
                  'title': 'Boosting PLS'},
 'bve_select': {'implementation': '`cpp/src/core/bve_selection.cpp` with the elimination path '
                                  'shared with REP-PLS (`cpp/src/core/rep_selection.cpp`). Primary '
                                  'reference: R plsVarSel 0.10 `bve_pls` (pls 2.8-5), written by '
                                  "the method's authors; no secondary reference. The direct C "
                                  'function takes `n_components`, `ratio`, `vip_threshold` and the '
                                  '`seed` of the split permutation. The native result is proven '
                                  'against the primary reference with its recorded random draws '
                                  'injected through the `draws` fit input: the selected variables '
                                  'and the exposed criteria agree within atol 1e-12 + rtol 1e-10 '
                                  '([selector published '
                                  'references](../parity/selector_published_references.md)).',
                'paper': 'Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). '
                         '*A partial least squares based algorithm for parsimonious variable '
                         'selection*. Algorithms for Molecular Biology 6, 27. Verified primary '
                         'link: '
                         '[https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27). '
                         'The VIP backward elimination of this algorithm is R plsVarSel `bve_pls`. '
                         'Backward variable selection for PLS: Fernández Pierna, J. A., Abbas, O., '
                         'Baeten, V. & Dardenne, P. (2009). *A Backward Variable Selection method '
                         'for PLS regression (BVSPLS)*. Analytica Chimica Acta 642(1–2), 89–93. '
                         '[https://doi.org/10.1016/j.aca.2008.12.002](https://doi.org/10.1016/j.aca.2008.12.002).',
                'principle': 'One permutation of the rows splits them: the first floor(n · '
                             '`ratio`) calibrate, the others test. Each iteration fits kernel PLS '
                             'on the calibration rows with up to min(`n_components`, variables − '
                             '1) components, takes the number of components at the first minimum '
                             'of the leave-one-out PRESS, refits, and records the test error '
                             'sqrt(Σ (y_test − ŷ)²) of the current set. It then removes the '
                             'variables whose VIP is below `vip_threshold` (the `n_components` '
                             'smallest VIPs when no more than `n_components` + 1 fall under it) '
                             'and the calibration columns of zero variance. The loop stops when no '
                             'more than `n_components` + 1 variables remain. The selection is the '
                             'set recorded at the first minimum of the test error; as in '
                             'plsVarSel, the error of an iteration is measured before its removal '
                             'and the set returned is the one after it.'},
 'cars_select': {'implementation': '`cpp/src/core/cars_selection.cpp`, the libPLS 1.95 `carspls` '
                                   'algorithm with `originalVersion = 1`, including the libPLS '
                                   '`plscv` fold layout. Primary reference: libPLS 1.95 `carspls`, '
                                   'run in GNU Octave with the statistics package. Secondary '
                                   'references, all known-divergence: auswahl CARS (different '
                                   'sampling and fold design, not run), R carsAlgo 0.5.0 `fit` '
                                   '(its own feature budget and coefficient-weighted draws) and R '
                                   'enpls 6.1.1 `enpls.fs` (Monte Carlo ensemble importance '
                                   'without the CARS elimination path). The native result is '
                                   'proven against the primary reference with its recorded random '
                                   'draws injected through the `draws` fit input: the selected '
                                   'variables and the exposed criteria agree within atol 1e-12 + '
                                   'rtol 1e-10 ([selector published '
                                   'references](../parity/selector_published_references.md)).',
                 'paper': 'Li, H., Liang, Y., Xu, Q. & Cao, D. (2009). *Key wavelengths screening '
                          'using competitive adaptive reweighted sampling method for multivariate '
                          'calibration*. Analytica Chimica Acta 648(1), 77–84. Verified primary '
                          'link: '
                          '[https://doi.org/10.1016/j.aca.2009.06.046](https://doi.org/10.1016/j.aca.2009.06.046).',
                 'principle': 'With A = min(n, p, `n_components`) and Q = floor(0.9 n), each of '
                              'the `n_runs` runs draws Q calibration rows (Monte Carlo sampling) '
                              'and fits PLS on the current variables, after centring or '
                              'autoscaling (`pretreatment`). The exponentially decreasing function '
                              'keeps the K = round(p a e^(−k(i+1))) largest absolute regression '
                              'coefficients, with a = (p/2)^(1/(N−1)) and k = ln(p/2)/(N−1); '
                              'adaptive reweighted sampling then draws p indices with replacement, '
                              'weighted by those coefficients, and their distinct values form the '
                              "next subset. Each run's subset is cross-validated with `n_folds` "
                              'folds (rows sorted by y, permuted or kept, `cv_order`); its RMSECV '
                              'is the minimum over components or the one-standard-deviation choice '
                              '(`lv_rule`). The selection is the subset of the first minimum '
                              'RMSECV over the runs.'},
 'continuum_regression': {'implementation': (
                              r"`n4m_estimators_continuum_regression_fit_v2` (ABI 2.29; role "
                              r"regressor `ContinuumRegression`, state `n4mm`). Parameters: "
                              r"`n_components` (default 2) and `alpha` (default 0.5, in $[0,1)$). "
                              r"X and Y are centred and not scaled. The SVD of the centred X is the "
                              r"one-sided Jacobi SVD; singular values above "
                              r"$\max(n,p)\,\varepsilon\,\sigma_{\max}$ are kept (the rank rule of "
                              r"`Matrix::rankMatrix` used by JICO). Each fixed point is solved by "
                              r"Newton steps with a forward-difference slope from the previous root "
                              r"(the largest eigenvalue for the first component), as JICO's "
                              r"`nleqslv(method = \"Newton\")`, until the step is below "
                              r"$10^{-14}\rho$ (at most 150 steps; `N4M_ERR_CONVERGENCE_FAILED` "
                              r"otherwise). The role and direct bindings share this implementation."),
                          'paper': (
                              r"Stone, M. & Brooks, R. J. (1990). *Continuum regression: "
                              r"cross-validated sequentially constructed prediction embracing "
                              r"ordinary least squares, partial least squares and principal "
                              r"components regression*. Journal of the Royal Statistical Society: "
                              r"Series B 52(2), 237--258. DOI "
                              r"[10.1111/j.2517-6161.1990.tb01786.x](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x). "
                              r"One objective criterion, indexed by $\alpha\in[0,1]$, places "
                              r"ordinary least squares ($\alpha=0$) and principal components "
                              r"regression ($\alpha=1$) at the ends of a continuous spectrum with "
                              r"partial least squares at $\alpha=1/2$." "\n\n"
                              r"Reference package: Wang, P., Wang, H., Li, Q., Shen, D. & Liu, Y. "
                              r"(2024). *Joint and individual component regression*. Journal of "
                              r"Computational and Graphical Statistics 33(3), 763--773. DOI "
                              r"[10.1080/10618600.2023.2284227](https://doi.org/10.1080/10618600.2023.2284227). "
                              r"Its R package `JICO` 0.1 (Wang, 2025, "
                              r"[CRAN](https://CRAN.R-project.org/package=JICO)) exports the "
                              r"continuum-regression solver `continuum` with the parameter "
                              r"$\gamma=\alpha/(1-\alpha)$ (its help page calls `gam = 0.5` PLS; "
                              r"in its code PLS is `gam = 1`). The article records were checked "
                              r"against Crossref."),
                          'principle': (
                              r"Centre $\mathbf X$ and $\mathbf y$. Component $k$ maximises the "
                              r"Stone-Brooks criterion $(\mathbf w^\top\mathbf X^\top\mathbf y)^2"
                              r"(\mathbf w^\top\mathbf X^\top\mathbf X\mathbf w)^{\gamma-1}$, "
                              r"$\gamma=\alpha/(1-\alpha)$, over unit $\mathbf w$ whose score "
                              r"$\mathbf X\mathbf w$ is orthogonal to the earlier scores. With "
                              r"$\mathbf X=\mathbf U\mathbf D\mathbf V^\top$, "
                              r"$\mathbf E=\mathbf D^2$ and $\mathbf d=\mathbf V^\top\mathbf X^\top\mathbf y$, "
                              r"the solution in the eigenbasis is "
                              r"$\mathbf z\propto\mathbf M\mathbf d$ with "
                              r"$\mathbf A=\gamma\rho\mathbf I+(1-\gamma)\mathbf E$, "
                              r"$\mathbf B=\mathbf E\mathbf Z_{\text{prev}}$ and "
                              r"$\mathbf M=\mathbf A^{-1}-\mathbf A^{-1}\mathbf B(\mathbf B^\top"
                              r"\mathbf A^{-1}\mathbf B)^{-1}\mathbf B^\top\mathbf A^{-1}$, where "
                              r"$\rho$ solves the fixed point $\rho=\mathbf z^\top\mathbf E\mathbf z$ "
                              r"(the ridge-path form of Sundberg; JICO `continuum` with "
                              r"`lambda = 0`). The weights are $\mathbf C=\mathbf V\mathbf Z$ and "
                              r"the coefficients the least-squares fit of $\mathbf y$ on the scores, "
                              r"$\boldsymbol\beta=\mathbf C(\mathbf C^\top\mathbf X^\top\mathbf X"
                              r"\mathbf C)^{-1}\mathbf C^\top\mathbf X^\top\mathbf y$ (JICO `C2beta`). "
                              r"$\alpha=0$ gives OLS, $\alpha=1/2$ PLS and $\alpha\to1$ PCR. Each "
                              r"response column is fitted on its own."),
                          'title': 'Continuum regression (Stone and Brooks 1990)'},
 'cppls': {'implementation': 'The default Canonical Powered PLS path records gamma but does not '
                             'currently use it in component extraction. Only the explicitly '
                             'selected legacy SIMPLS branch applies gamma as a '
                             'column-standard-deviation power rescaling; it still does not '
                             'implement the formerly documented closed form.',
           'paper': 'Indahl, U. G., Liland, K. H. & Næs, T. (2009). *Canonical partial least '
                    'squares---a unified PLS approach to classification and regression problems*. '
                    'Journal of Chemometrics 23(9--10), 495--504. DOI '
                    '[10.1002/cem.1243](https://doi.org/10.1002/cem.1243).',
           'principle': 'Canonical Powered PLS combines PLS covariance information with a '
                        'canonical-correlation criterion so that multivariate or class-coded '
                        'responses can guide a common latent space. In the current default '
                        'implementation, components are extracted from the centred X--Y '
                        'cross-product and X is deflated after each score. This is the CPPLS '
                        'family implemented by R `pls::cppls`, rather than the unrelated 2005 '
                        '$\\operatorname{sign}(X^Ty)|X^Ty|^\\gamma$ formula formerly shown here.',
           'title': 'Canonical Powered PLS (CPPLS)'},
 'di_pls': {'paper': 'Nikzad-Langerodi, R., Zellinger, W., Saminger-Platz, S. & Moser, B. A. '
                     '(2018). *Domain-invariant partial-least-squares regression*. Analytical '
                     'Chemistry 90(11), 6693–6701. Verified primary link: '
                     '[https://doi.org/10.1021/acs.analchem.8b00498](https://doi.org/10.1021/acs.analchem.8b00498).'},
 'ds': {'paper': 'Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). *Multivariate instrument '
                 'standardisation*. Analytical Chemistry 63(23), 2750–2756. Verified primary link: '
                 '[https://doi.org/10.1021/ac00023a016](https://doi.org/10.1021/ac00023a016).'},
 'ecr': {'implementation': 'The earlier scalar formula mixing $w^TX^TXw$ with $w^TX^TY$ was '
                           'dimensionally incomplete for multivariate Y. The matrix H above is the '
                           'authoritative implemented criterion.',
         'paper': 'Li, H.-D., Liang, Y.-Z. & Xu, Q.-S. (2010). *Uncover the path from PCR to PLS '
                  'via elastic component regression*. Chemometrics and Intelligent Laboratory '
                  'Systems 104(2), 341--346. DOI '
                  '[10.1016/j.chemolab.2010.08.003](https://doi.org/10.1016/j.chemolab.2010.08.003).',
         'principle': 'For each component the implementation forms $\\mathbf H=(1-\\alpha)\\mathbf '
                      'X^T\\mathbf X+\\alpha(\\mathbf X^T\\mathbf Y)(\\mathbf X^T\\mathbf Y)^T$, '
                      'takes its dominant eigenvector, computes the corresponding scores and '
                      'loadings, and sequentially deflates X and Y. alpha therefore interpolates '
                      'the implemented variance and squared-covariance criteria.'},
 'emcuve_select': {'implementation': '`cpp/src/core/emcuve_selection.cpp`, on the UVE kernel '
                                     'above; one noise draw record per member, in member order. '
                                     'Primary reference: the paper-derived ensemble of the harness '
                                     'UVE (`run_uve_paper`), comparing the vote frequencies and '
                                     'mean stabilities. No secondary reference. The native result '
                                     'is proven against the primary reference with its recorded '
                                     'random draws injected through the `draws` fit input: the '
                                     'selected variables and the exposed criteria agree within '
                                     'atol 1e-12 + rtol 1e-10 ([selector published '
                                     'references](../parity/selector_published_references.md)).',
                   'paper': 'Han, Q.-J., Wu, H.-L., Cai, C.-B., Xu, L. & Yu, R.-Q. (2008). *An '
                            'ensemble of Monte Carlo uninformative variable elimination for '
                            'wavelength selection*. Analytica Chimica Acta 612(2), 121–125. '
                            'Verified primary link: '
                            '[https://doi.org/10.1016/j.aca.2008.02.032](https://doi.org/10.1016/j.aca.2008.02.032). '
                            'UVE: Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., '
                            'Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative '
                            'variables for multivariate calibration*. Analytical Chemistry 68(21), '
                            '3851–3858. Verified primary link: '
                            '[https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).',
                   'principle': 'EMCUVE runs `n_ensembles` UVE members, each with its own '
                                'artificial variables (`noise_scale` · U(0, 1), as UVE). The vote '
                                'frequency of a variable is the fraction of members that keep it; '
                                'the variables with a frequency of at least `vote_threshold` are '
                                'selected, ordered by frequency and then by mean stability.'},
 'fused_sparse_pls': {'implementation': '`l1_lambda` shrinks the full predictive coefficient matrix '
                                        'as one group before four neighbour-averaging passes. '
                                        '`fusion_lambda` controls a smoothing heuristic, not a '
                                        'converged fused-lasso solution.',
                      'paper': 'Implementation-specific heuristic inspired by fused sparsity; no '
                               'canonical fused-lasso solver is implemented.',
                      'principle': 'The routine delegates to the current group-sparse path with '
                                   'all variables in one group and then applies four fixed passes '
                                   'of neighbour averaging to adjacent coefficient rows. It '
                                   'neither minimizes an L1 plus total-variation objective nor '
                                   'calls the Condat fused-lasso algorithm described in the '
                                   'historical text.'},
 'ga_select': {'implementation': "`cpp/src/core/ga_selection.cpp`, a port of the authors' MATLAB "
                                 '`gapls.m` with its defaults (100 runs). Primary reference: '
                                 "Leardi's `gapls.m` from the PLS-Genetic Algorithm toolbox "
                                 '([genpls.zip](https://ucphchemometrics.com/pls-genetic/)), run '
                                 'in GNU Octave. Its sources carry no license, so they are never '
                                 'redistributed; the harness reads them from '
                                 'the `N4M_SELECTOR_REFERENCES` directory and pins them by SHA-256. Secondary '
                                 'reference: R plsVarSel `ga_pls` (via genalg), known-divergence '
                                 '(a different GA design). The native result is proven against the '
                                 'primary reference with its recorded random draws injected '
                                 'through the `draws` fit input: the selected variables and the '
                                 'exposed criteria agree within atol 1e-12 + rtol 1e-10 ([selector '
                                 'published '
                                 'references](../parity/selector_published_references.md)).',
               'paper': 'Leardi, R. (2000). *Application of genetic algorithm–PLS for feature '
                        'selection in spectral data sets*. Journal of Chemometrics 14(5–6), '
                        '643–655. Verified primary link: '
                        '[https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E](https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E). '
                        'The hybrid algorithm with backward stepwise elimination: Leardi, R. & '
                        'Lupiáñez González, A. (1998). *Genetic algorithms applied to feature '
                        'selection in PLS regression: how and when to use them*. Chemometrics and '
                        'Intelligent Laboratory Systems 41(2), 195–207. '
                        '[https://doi.org/10.1016/S0169-7439(98)00051-3](https://doi.org/10.1016/S0169-7439(98)00051-3).',
               'principle': 'Each of `n_runs` independent runs evolves `population_size` '
                            'chromosomes (30), binary masks started with on average '
                            '`initial_variables_mean` variables and at most `max_variables`. The '
                            'response of a chromosome is the percentage of y variance explained in '
                            'cross-validation with `n_deletion_groups` venetian-blind deletion '
                            'groups (5), at the best number of components. Crossover and mutation '
                            'produce new chromosomes, and a backward stepwise elimination runs '
                            'every `backward_frequency` evaluations (100) until `n_evaluations` '
                            'evaluations. The variables are then ranked by how many runs select '
                            'them, and a final stepwise over that ranking selects the prefix of '
                            'maximum cross-validated variance.'},
 'gpr_pls': {'implementation': 'No marginal-likelihood search or L-BFGS hyperparameter '
                               'optimization is run. The seed is currently unused, so the '
                               'documented fit is deterministic for fixed inputs and parameters.',
             'paper': 'Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §6.4 '
                      '(Gaussian Processes). — combined with a preliminary PLS dimensionality '
                      'reduction for spectroscopy. Verified primary link: '
                      '[https://link.springer.com/book/9780387310732](https://link.springer.com/book/9780387310732).',
             'principle': 'The method first obtains PLS scores and performs Gaussian-process '
                          'regression in that reduced space with a unit-amplitude kernel, '
                          'caller-supplied length scale, and caller-supplied diagonal noise level. '
                          'Posterior means follow the usual kernel solve for those fixed '
                          'hyperparameters.'},
 'group_sparse_pls': {'implementation': (
                          r"`n4m_estimators_group_sparse_pls_fit_v2` (ABI 2.29; role regressor "
                          r"`GroupSparsePLS`, state `n4mm`; inputs `y` and `feature_groups` "
                          r"required). Parameters: `n_components` (default 2), `keep_groups` "
                          r"(default `[0]`: one value for every component or one per component, "
                          r"0 keeps every group), `mode` (`regression` or `canonical`), `scale` "
                          r"(default true), `max_iter` (default 500) and `tol` (default "
                          r"$10^{-6}$). `feature_groups` holds one non-negative group id per "
                          r"feature; a group need not be contiguous, since the fit depends on the "
                          r"membership only. The leading singular pair of $\mathbf Z$ is the "
                          r"one-sided Jacobi SVD; $\boldsymbol\beta$ of the scores is a Householder "
                          r"QR least-squares fit. The number of components is capped at "
                          r"$\min(n-1,p)$. The result also holds `iterations`, the number of "
                          r"inner steps of each component. The ABI 1.0 "
                          r"`n4m_estimators_group_sparse_pls_fit` keeps the earlier estimator "
                          r"(SIMPLS on centred data, then one group shrinkage "
                          r"$\mathbf B_g\leftarrow\max(0,1-\lambda/\lVert\mathbf B_g\rVert_F)\mathbf B_g$ "
                          r"of the coefficients), used by the direct `group_sparse_pls_fit` "
                          r"wrappers and by `fused_sparse_pls`."),
                      'paper': (
                          r"Liquet, B., Lafaye de Micheaux, P., Hejblum, B. P. & Thiébaut, R. "
                          r"(2016). *Group and sparse group partial least square approaches "
                          r"applied in genomics context*. Bioinformatics 32(1), 35--42. DOI "
                          r"[10.1093/bioinformatics/btv535](https://doi.org/10.1093/bioinformatics/btv535). "
                          r"It defines gPLS (group selection) and sgPLS (group and within-group "
                          r"selection) by a group-lasso penalty on the PLS weight vectors; this "
                          r"method is gPLS. The record was checked against Crossref." "\n\n"
                          r"Group-lasso penalty: Yuan, M. & Lin, Y. (2006). *Model selection and "
                          r"estimation in regression with grouped variables*. Journal of the Royal "
                          r"Statistical Society: Series B 68(1), 49--67. DOI "
                          r"[10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x)."),
                      'principle': (
                          r"Centre $\mathbf X$ and $\mathbf Y$ and, by default, divide each column "
                          r"by its standard deviation. For component $h$ let "
                          r"$\mathbf Z=\mathbf X_h^\top\mathbf Y_h$ and start from its leading "
                          r"singular vectors $(\mathbf u,\mathbf v)$. Each step forms "
                          r"$\mathbf z=\mathbf Z\mathbf v$, scores every group by "
                          r"$r_g=2\lVert\mathbf z_g\rVert/\sqrt{p_g}$ ($p_g$ its size), takes "
                          r"$\lambda$ as the $(G-k_h)$-th smallest $r_g$ to keep $k_h$ of the $G$ "
                          r"groups ($\lambda=0$ when all are kept), soft-thresholds each group, "
                          r"$\mathbf u_g=\big(1-\tfrac{\lambda}{2}\sqrt{p_g}/\lVert\mathbf z_g\rVert\big)_+\mathbf z_g$ "
                          r"(a factor below $\sqrt{\varepsilon}$ removes the group), and "
                          r"normalises $\mathbf u$; then $\mathbf v=\mathbf Z^\top\mathbf u$ "
                          r"normalised. Steps repeat until $\mathbf u$ moves by at most `tol` "
                          r"(at most `max_iter` steps). This is the group-lasso penalised rank-one "
                          r"approximation of $\mathbf Z$ of Liquet et al. (2016). The score "
                          r"$\mathbf t=\mathbf X_h\mathbf u$ deflates "
                          r"$\mathbf X_{h+1}=\mathbf X_h-\mathbf t\mathbf c^\top$ with "
                          r"$\mathbf c=\mathbf X_h^\top\mathbf t/\mathbf t^\top\mathbf t$; "
                          r"$\mathbf Y$ is deflated by $\mathbf t$ (regression mode) or by its own "
                          r"score $\mathbf Y_h\mathbf v$ (canonical mode). As in `predict.gPLS`, "
                          r"the coefficients are "
                          r"$\mathbf B=\mathbf A(\mathbf C^\top\mathbf A)^{-1}\boldsymbol\beta$ with "
                          r"$\mathbf A$ the weights, $\mathbf C$ the X loadings and "
                          r"$\boldsymbol\beta$ the least-squares fit of the scaled $\mathbf Y$ on "
                          r"the scores, mapped back to the original units."),
                      'title': 'Group PLS (gPLS, Liquet et al. 2016)'},
 'interval_select': {'paper': 'Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & '
                              'Engelsen, S. B. (2000). *Interval partial least-squares regression '
                              '(iPLS): a comparative chemometric study with an example from '
                              'near-infrared spectroscopy*. Applied Spectroscopy 54(3), 413–419. '
                              'Verified primary link: '
                              '[https://doi.org/10.1366/0003702001949500](https://doi.org/10.1366/0003702001949500).'},
 'ipw_select': {'implementation': '`cpp/src/core/ipw_selection.cpp`, the regression-coefficient '
                                  'filter (`filter = "RC"`). Primary reference: R plsVarSel 0.10 '
                                  '`ipw_pls` (pls 2.8-5); no secondary reference. The direct C '
                                  'function takes `n_components`, `n_iterations`, `threshold`, '
                                  '`scale` and the `seed` of the CV segments. The native result is '
                                  'proven against the primary reference with its recorded random '
                                  'draws injected through the `draws` fit input: the selected '
                                  'variables and the exposed criteria agree within atol 1e-12 + '
                                  'rtol 1e-10 ([selector published '
                                  'references](../parity/selector_published_references.md)).',
                'paper': 'Forina, M., Casolino, C. & Pizarro Millán, C. (1999). *Iterative '
                         'predictor weighting (IPW) PLS: a technique for the elimination of '
                         'useless predictors in regression problems*. Journal of Chemometrics '
                         '13(2), 165–184. Verified primary link: '
                         '[https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y](https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y).',
                'principle': 'With s the column standard deviations of X, the weights start at z = '
                             's / Σ s (X and y standardized when `scale` is true). Each iteration '
                             'fits kernel PLS on X · z with ten random cross-validation segments, '
                             'takes the number of components at the first minimum of the CV PRESS, '
                             'and sets z = |b| s / Σ |b| s from its regression coefficients b. '
                             'Weights below `threshold` are set to 0; when every weight vanishes, '
                             'only the largest is kept and the iterations stop early. The '
                             'selection is the set of weights at or above `threshold` after '
                             '`n_iterations`.'},
 'irf_select': {'implementation': '`cpp/src/core/irf_selection.cpp` contains no decision trees or '
                                  'random-forest feature importance. Interval width, proposal '
                                  'count, seed, and chain mixing determine the frequency '
                                  'estimates.',
                'paper': 'Yun, Y.-H. et al. (2013). *An efficient method of wavelength interval '
                         'selection based on random frog for multivariate spectral calibration*. '
                         'Spectrochimica Acta Part A 111, 31--36. DOI '
                         '[10.1016/j.saa.2013.03.083](https://doi.org/10.1016/j.saa.2013.03.083). '
                         'The shipped libPLS-compatible path may differ in details; it is not the '
                         'random-forest IRF of Basu et al.',
                'principle': 'IRF partitions the ordered variables into sliding intervals, uses '
                             'absolute PLS coefficients to score them, and proposes random changes '
                             'to the active interval subset. Cross-validated RMSE accepts or '
                             'rejects proposals and selection frequencies summarize the sampled '
                             'chain.',
                'title': 'Interval Random Frog (IRF) selection'},
 'iriv_select': {'paper': 'Yun, Y. H., Wang, W. T., Tan, M. L., Liang, Y. Z., Li, H. D., Cao, D. '
                          'S., Lu, H. M. & Xu, Q. S. (2014). *A strategy that iteratively retains '
                          'informative variables for selecting optimal variable subset in '
                          'multivariate calibration*. Analytica Chimica Acta 807, 36–43. Verified '
                          'primary link: '
                          '[https://doi.org/10.1016/j.aca.2013.11.032](https://doi.org/10.1016/j.aca.2013.11.032).'},
 'kernel_pls_rbf': {'implementation': 'The fit is the SIMPLS recursion of `pls::plsr(method = "simpls")` '
                                      'applied to the centred Gram matrix as the design '
                                      '(`cpp/src/core/kernel_pls.cpp`). Out-of-sample prediction is '
                                      'implemented and requires the stored training predictors. Its memory '
                                      'is $O(n_{train}^2)$ for the Gram matrix and prediction kernel work '
                                      'is $O(n_{train}n_{new})$.',
                    'limitations': 'Prediction needs all training rows, costs O(n_train*n_new), and '
                                   'training stores an O(n_train^2) Gram matrix; kernel parameters '
                                   'require nested validation.\n\n'
                                   'The estimator is PLS on the Gram design, not the algorithm of '
                                   'Rosipal & Trejo (2001), so a result obtained with the latter '
                                   '(for example `bigPLSR::pls_fit(algorithm = "rkhs")` 0.7.2) is not a '
                                   'reference for this method. Scoped observation, kept apart from the '
                                   'SDK comparison table: on the four archived kernel scopes '
                                   '(72 × 12 and 48 × 64 calibration rows; RBF with 1 component, '
                                   'polynomial with 2 components) the predictions of the portable C++ '
                                   'operation and of `bigPLSR` differ by a relative RMSE of 0.136, '
                                   '0.230, 2.2e-7 and 0.402. The 2.2e-7 case is a saturated RBF Gram '
                                   'matrix, where the two estimators coincide. A NumPy transcription of '
                                   'the Rosipal & Trejo algorithm reproduces `bigPLSR` to 3e-15, and one '
                                   'of ordinary PLS on the centred Gram design reproduces the C++ '
                                   'operation to 1.2e-15. These are standalone witnesses on fixed '
                                   'archived inputs, not SDK archives, and an agreement or a difference '
                                   'on those scenarios is not an algorithm-level claim. The scope, '
                                   'versions and controls are in '
                                   '[parity/SCIENTIFIC_QUALIFICATION.md]'
                                   '(https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md) '
                                   '(*MIR-PLS, fused sparse PLS and kernel PLS references*) and '
                                   '`benchmarks/cross_binding/kernel_pls_controls.py`.',
                    'paper': 'Rosipal, R. & Trejo, L. J. (2001). *Kernel partial least squares '
                             'regression in reproducing kernel Hilbert space*. Journal of Machine '
                             'Learning Research 2, 97–123. Verified primary link: '
                             '[https://www.jmlr.org/papers/v2/rosipal01a.html](https://www.jmlr.org/papers/v2/rosipal01a.html).',
                    'principle': 'Kernel PLS here is ordinary partial least squares fitted on the '
                                 'centred Gram matrix. With training rows $x_1, \\dots, x_n$, '
                                 '$K_{ij} = k(x_i, x_j)$ and $J$ the all-ones matrix, the centred '
                                 'matrix $K_c = (I - J/n) K (I - J/n)$ is the $n \\times n$ design '
                                 'matrix of a SIMPLS regression of the centred response: the '
                                 'cross-covariance is $K_c^T Y_c$, each score is $t = K_c r$, and '
                                 'the dual coefficients $\\alpha$ are the regression coefficients on '
                                 'that design. For new rows the implementation evaluates their '
                                 'kernel against every stored training row, centres that '
                                 'cross-kernel with the saved training row and grand means, and '
                                 'applies the learned dual coefficients. RBF, polynomial, and '
                                 'sigmoid kernels are available through the kernel configuration.\n\n'
                                 'This is the estimator that R `kernlab::kernelMatrix` followed by '
                                 '`pls::plsr(method = "simpls")` on the centred Gram matrix computes. The '
                                 'related algorithm of Rosipal & Trejo (2001) scores with $t = K_c u$ and '
                                 'deflates the Gram matrix on both sides, $K \\leftarrow (I - t t^T) '
                                 'K (I - t t^T)$, which is ordinary linear PLS on the predictors for a '
                                 'linear kernel. The estimators can agree when $K_c$ is a projector, as in the saturated '
                                 'RBF limit. The benchmark controls show different predictions with '
                                 'a linear kernel too.'},
 'lw_pls': {'implementation': (
                r"`n4m_estimators_lw_pls_fit` (role regressor; the fitted state is the training "
                r"rows). Parameters: `n_components` (default 2), `n_neighbors` (at least 2, and "
                r"between `n_components` + 1 and the number of training rows) and `mode` "
                r"(`weighted`, the default, or `knn`). In `weighted` mode `n_neighbors` only sets "
                r"the bandwidth $\phi=\max(1,n_{\mathrm{nn}}/2)$ and every training row keeps a "
                r"non-zero weight; distances use the rows as given, so scaling is the caller's "
                r"choice. In `knn` mode X is standardized internally for the distance and for the "
                r"local fit. Several responses are fitted one at a time with the same weights. "
                r"Each prediction recomputes $m$ distances and a weighted PLS fit."),
            'paper': (
                r"Kim, S., Kano, M., Nakagawa, H. & Hasebe, S. (2011). *Estimation of active "
                r"pharmaceutical ingredients content using locally weighted partial least "
                r"squares and statistical wavelength selection*. International Journal of "
                r"Pharmaceutics 421(2), 269--274. DOI "
                r"[10.1016/j.ijpharm.2011.10.007](https://doi.org/10.1016/j.ijpharm.2011.10.007). "
                r"The similarity weight $\exp(-d_i/(\sigma_d\phi))$ used below is quoted from the "
                r"documentation of the R package `lwpls` 0.3.0, which attributes the method to "
                r"this paper and credits H. Kaneko's reference LW-PLS implementation; the paper "
                r"itself was not read for this page." "\n\n"
                r"Comparison of the two strategies of locally weighted PLS (weights on every "
                r"calibration row, and weights on preselected nearest neighbours only): Lesnoff, "
                r"M., Metz, M. & Roger, J.-M. (2020). *Comparison of locally weighted PLS "
                r"strategies for regression and discrimination on agronomic NIR data*. Journal "
                r"of Chemometrics 34(5), e3209. DOI "
                r"[10.1002/cem.3209](https://doi.org/10.1002/cem.3209)." "\n\n"
                r"Reference package: Goueguel, C. L. (2026). *lwpls: locally-weighted partial "
                r"least squares for 'tidymodels'*. R package version 0.3.0, "
                r"<https://CRAN.R-project.org/package=lwpls>. The article records were checked "
                r'against Crossref; the package citation is the output of R `citation("lwpls")`.'),
            'principle': (
                r"For a query $\mathbf x_q$ and each of the $m$ training rows, the Euclidean "
                r"distance $d_i=\lVert\mathbf x_i-\mathbf x_q\rVert$ is computed on the rows as "
                r"given. The weights are $\omega_i=\exp\!\big(-d_i/(s_d\,\phi)\big)$, where $s_d$ "
                r"is the sample standard deviation (divisor $m-1$) of the $m$ distances (taken as "
                r"1 if it is zero or not finite) and $\phi=\max(1,n_{\mathrm{nn}}/2)$ with "
                r"$n_{\mathrm{nn}}$ = `n_neighbors`. If $\sum_i\omega_i\le10^{-10}$ the weights "
                r"are replaced by $1/m$. A weighted PLS1 regression is then fitted per response "
                r"on all rows: weighted means $\bar{\mathbf x}_\omega$ and $\bar y_\omega$ centre "
                r"the data (and the query), and for $a=1,\dots,k$ "
                r"$\mathbf w_a\propto\mathbf X_c^\top\mathrm{diag}(\omega)\mathbf y_c$, "
                r"$\mathbf t_a=\mathbf X_c\mathbf w_a$, "
                r"$\mathbf p_a=\mathbf X_c^\top\mathrm{diag}(\omega)\mathbf t_a/(\mathbf t_a^\top\mathrm{diag}(\omega)\mathbf t_a)$, "
                r"$q_a=\mathbf y_c^\top\mathrm{diag}(\omega)\mathbf t_a/(\mathbf t_a^\top\mathrm{diag}(\omega)\mathbf t_a)$, "
                r"followed by deflation of $\mathbf X_c$, $\mathbf y_c$ and the centred query. "
                r"The prediction is $\bar y_\omega+\sum_a t_{q,a}\,q_a$ with "
                r"$t_{q,a}=\mathbf x_{q,c}^\top\mathbf w_a$ at each deflation step. A model is "
                r"fitted for every query, which is what makes the method local." "\n\n"
                r"In `knn` mode the columns of X are standardized with the training means and "
                r"sample standard deviations, the `n_neighbors` training rows nearest to the "
                r"standardized query in squared Euclidean distance are selected, and an "
                r"ordinary unweighted PLS regression with centred and scaled X and Y and "
                r"`n_components` components is fitted to them and applied to the query. This "
                r"mode follows no cited publication and has no independent reference."),
            'title': 'Locally weighted PLS (LW-PLS)'},
 'mb_pls': {'paper': ('Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of '
                      'multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics '
                      '12(5), 301–321. DOI link: '
                      '[https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S). '
                      'Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data '
                      'Fusion in Statistics and Machine Learning*. R package version 0.8.10, '
                      '<https://CRAN.R-project.org/package=multiblock>. The article record was '
                      'checked against Crossref; the package citation is the output of R '
                      '`citation("multiblock")`.'),
            'principle': (r'Westerhuis, Kourti and MacGregor show that block-scaled MB-PLS is PLS '
                          r'regression on the concatenation of the scaled blocks: the super scores, '
                          r'super weights and regression coefficients are those of that single-block '
                          r'PLS, and the block weights and block scores are by-products. The native '
                          r'fit centres every predictor column on the calibration rows (the '
                          r'`mb_pls` profile does not standardize columns), divides block $b$ of '
                          r'width $p_b$ by $\sqrt{p_b}$, so $\tilde{\mathbf X}_b=(\mathbf X_b-'
                          r'\bar{\mathbf x}_b)/\sqrt{p_b}$, concatenates the blocks, centres the '
                          r'responses and fits a PLS2 regression with $k$ components (NIPALS '
                          r'directions) on all response columns together, so the fit does not '
                          r'depend on the order of the responses. The coefficients are mapped back '
                          r'to the original columns, $\mathbf B_{j\cdot}=p_{b(j)}^{-1/2}'
                          r'\tilde{\mathbf B}_{j\cdot}$, and the intercept is $\bar{\mathbf y}-'
                          r'\bar{\mathbf x}\mathbf B$, so held-out rows receive the calibration '
                          r'transformation.'),
            'implementation': ('`n4m_estimators_mb_pls_fit` (`fit_predict_mb_pls` in '
                               '`cpp/src/core/mb_pls.cpp`; Python role `n4m.roles.MBPLS`). '
                               'Parameter: `n_components` (default 2). The fit input `blocks` '
                               'lists the ordered block widths, which are positive and sum to the '
                               'number of columns. The role sets `scale_x` to false and keeps the '
                               'NIPALS solver; it is the `scale = FALSE` profile of R '
                               '`multiblock::mbpls` with its default `blockScale = "sqrtnvar"`. '
                               'The [standardized SIMPLS profile](mb_pls_standardized_simpls.md) '
                               'additionally standardizes every column (divisor $n-1$) before the '
                               'block weighting and selects SIMPLS. The result holds the '
                               'coefficients on the original scale, the intercept, the column '
                               'means and scales, the block weights, in-sample predictions and '
                               'the RMSE.')},
 'mir_pls': {'implementation': 'The pseudoinverse regularizer is fixed at $10^{-6}$. Treat this as '
                               'a compact library-specific variant and validate it directly rather '
                               'than attributing properties of unrelated MIR or OSC algorithms.',
             'paper': 'Implementation-specific inverse-regression construction; no canonical paper '
                      'is claimed.',
             'principle': 'This routine fits a SIMPLS mapping from Y to X and then converts that '
                          'map into a predictor from X to Y with the regularized right '
                          'pseudoinverse $\\mathbf A^T(\\mathbf A\\mathbf A^T+10^{-6}\\mathbf '
                          'I)^{-1}$. The name does not denote a fixed mid-infrared absorbance '
                          'transform or OSC procedure.',
             'title': 'MIR-PLS inverse-regression variant'},
 'missing_aware_nipals': {
     'principle': 'MixOmics-style regression NIPALS skips missing predictor entries when '
                  'computing weights and scores. Calibration uses complete-case responses '
                  'and centres each predictor using its observed entries on the retained rows.',
     'implementation': 'The latent fit updates the observed predictor residuals component by '
                       'component. Prediction uses the fitted affine coefficients and replaces '
                       'a missing query value with its calibration column mean.',
     'paper': 'Walczak, B. & Massart, D. L. (2001). *Dealing with missing '
                                   'data: Part I and Part II*. Chemometrics and Intelligent '
                                   'Laboratory Systems 58(1), 15--27 and 29--42. DOIs '
                                   '[10.1016/S0169-7439(01)00131-9](https://doi.org/10.1016/S0169-7439(01)00131-9) '
                                   'and '
                                   '[10.1016/S0169-7439(01)00132-0](https://doi.org/10.1016/S0169-7439(01)00132-0).'},
 'n_pls': {'implementation': (
               r"`n4m_estimators_n_pls_fit` (role regressor, state `n4mm`). Parameters: "
               r"`n_components` (default 2) and the recorded tensor sizes `mode_j` and `mode_k`; "
               r"X must have `mode_j * mode_k` columns, flattened with column index $jK+k$. "
               r"Each component uses two compact SVDs (`n4m_svd_compact`): one of the "
               r"$JK\times q$ cross-covariance of the deflated X and Y, one of the $J\times K$ "
               r"reshape of its dominant left singular vector; the extraction stops early when "
               r"the cross-covariance or the scores vanish. X and Y are centred by their "
               r"training means (`center_x`, `center_y`, default on); the scale flags are not "
               r"used. Predictions are $\bar{\mathbf y}+(\mathbf x-\bar{\mathbf x})^\top\mathbf B$ "
               r"with the $JK\times q$ coefficients $\mathbf B$, and the per-mode weights, scores, "
               r"Y loadings and inner-relation coefficients are kept with the fit."),
          'paper': (
               r"Bro, R. (1996). *Multiway calibration. Multilinear PLS*. Journal of "
               r"Chemometrics 10(1), 47--61. DOI "
               r"[10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C). "
               r"The paper presents N-way PLS with the emphasis on the three-way (tri-PLS) "
               r"version and states that its algorithm consists of solving eigenvalue problems." "\n\n"
               r"Reference code: Andersson, C. A. & Bro, R. (2000). *The N-way Toolbox for "
               r"MATLAB*. Chemometrics and Intelligent Laboratory Systems 52(1), 1--4. DOI "
               r"[10.1016/S0169-7439(00)00071-X](https://doi.org/10.1016/S0169-7439(00)00071-X). "
               r"The toolbox function `npls` is the authors' implementation of the algorithm. "
               r"Version 3.5 is distributed under the GNU General Public License, version 2 or "
               r"later (copyright 1995--2006 Rasmus Bro and Claus Andersson, header of `npls.m`)." "\n\n"
               r"Comparison package: Kossaifi, J., Panagakis, Y., Anandkumar, A. & Pantic, M. "
               r"(2019). *TensorLy: tensor learning in Python*. Journal of Machine Learning "
               r"Research 20(26), 1--6, <https://jmlr.org/papers/v20/18-277.html>. The article "
               r"records were checked against Crossref and the JMLR page."),
          'principle': (
               r"The predictor is a three-way array $\underline{\mathbf X}\in\mathbb R^{n\times J\times K}$ "
               r"stored as an $n\times JK$ matrix (`mode_j` $=J$, `mode_k` $=K$, column index "
               r"$jK+k$). After centring X across samples and Y by its mean, component $a$ is "
               r"built from $\mathbf Z=\mathbf X_{a-1}^\top\mathbf Y_{a-1}$ ($JK\times q$): its "
               r"dominant left singular vector is reshaped to a $J\times K$ matrix whose dominant "
               r"singular pair gives the unit weights $\mathbf w^J$ and $\mathbf w^K$, and the "
               r"scores are $t_i=\sum_{j,k}x_{ijk}\,w^J_j\,w^K_k$. The Y loading is "
               r"$\mathbf q=\mathbf Y^\top\mathbf t/(\mathbf t^\top\mathbf t)$, the inner relation "
               r"is $b=\mathbf u^\top\mathbf t/(\mathbf t^\top\mathbf t)$ with "
               r"$\mathbf u=\mathbf Y\mathbf q/(\mathbf q^\top\mathbf q)$, and the X loading is "
               r"$\mathbf p=\mathbf X^\top\mathbf t/(\mathbf t^\top\mathbf t)$. X is deflated by "
               r"$\mathbf t\mathbf p^\top$ and Y by $b\,\mathbf t\mathbf q^\top$. The coefficients "
               r"are $\mathbf W(\mathbf P^\top\mathbf W)^{-1}\mathrm{diag}(\mathbf b)\mathbf Q^\top$ "
               r"with columns $\mathbf w^J\otimes\mathbf w^K$ in $\mathbf W$." "\n\n"
               r"For one response, $\mathbf Z$ is the weight array $\sum_i y_i\mathbf X_i$ and the "
               r"weights are its rank-one factors, as in the trilinear PLS of Bro (1996); held-out "
               r"predictions equal those of the toolbox function `npls` followed by `npred` "
               r"(`npls` deflates Y by the regression on the scores and leaves X undeflated, the "
               r"native code deflates both; the two recursions gave the same predictions on every "
               r"cell measured). For several responses the weights come from two successive "
               r"SVDs, whereas the toolbox iterates the scores of X and Y jointly; that case was "
               r"not compared with the toolbox."),
          'title': 'N-way PLS (trilinear PLS, Bro 1996)'},
 'o2pls': {'paper': ('Trygg, J. & Wold, S. (2003). *O2-PLS, a two-block (X–Y) latent variable '
                     'regression (LVR) method with an integral OSC filter*. Journal of '
                     'Chemometrics 17(1), 53–64. DOI '
                     '[10.1002/cem.775](https://doi.org/10.1002/cem.775). Implemented '
                     'formulation and reference package: Bouhaddani, S. el, Uh, H.-W., '
                     'Jongbloed, G., Hayward, C., Klarić, L., Kiełbasa, S. M. & '
                     'Houwing-Duistermaat, J. (2018). *Integrating omics datasets with the '
                     'OmicsPLS package*. BMC Bioinformatics 19, 371. DOI '
                     '[10.1186/s12859-018-2371-3](https://doi.org/10.1186/s12859-018-2371-3). '
                     'Both records were checked against the Crossref entry of their DOI.'),
            'principle': (r'The generic role fits the joint-SVD formulation of O2PLS used by the '
                          r'R package OmicsPLS, not the NIPALS peel-and-fit recipe of the original '
                          r'article. It works on the blocks as given: nothing is centred or scaled '
                          r'(the stored means are zero), so centre and scale them beforehand when '
                          r'the model assumes it. For $n$ rows, $\mathbf X$ with $p$ columns, '
                          r'$\mathbf Y$ with $q$ columns, $k$ joint components and $n_x$, $n_y$ '
                          r'orthogonal components: (1) when an orthogonal count is nonzero, the SVD '
                          r'of $\mathbf Y^\top\mathbf X$ gives '
                          r'the leading $k+\max(n_x,n_y)$ weight vectors $\mathbf W$ (in $\mathbf X$) '
                          r'and $\mathbf C$ (in $\mathbf Y$); (2) the $n_x$ X-orthogonal weights '
                          r'$\mathbf W_\perp$ are the leading left singular vectors of the '
                          r'covariance between the part of $\mathbf X$ outside the span of '
                          r'$\mathbf W$ and the scores $\mathbf X\mathbf W$, computed in the '
                          r'orthogonal complement of $\mathbf W$ from a Householder QR basis; '
                          r'their scores $\mathbf X\mathbf W_\perp$ are regressed back on '
                          r'$\mathbf X$ to give the loadings $\mathbf P_\perp$ and $\mathbf X$ is '
                          r'replaced by $\mathbf X-\mathbf X\mathbf W_\perp\mathbf P_\perp^\top$; '
                          r'$\mathbf Y$ is filtered in the same way with $n_y$ components; (3) the '
                          r'SVD of the filtered $\mathbf Y^\top\mathbf X$ gives the final $k$ '
                          r'weight pairs $\mathbf W$, $\mathbf C$, the scores $\mathbf T=\mathbf '
                          r'X\mathbf W$ and $\mathbf U=\mathbf Y\mathbf C$, and the inner '
                          r'regression $\mathbf B_T$ of $\mathbf U$ on $\mathbf T$, solved from the '
                          r'SVD of $\mathbf T$. Prediction of Y uses the X side only, '
                          r'$\hat{\mathbf y}=\mathbf x\,(\mathbf I-\mathbf W_\perp\mathbf P_\perp^'
                          r'\top)\,\mathbf W\mathbf B_T\mathbf C^\top$, stored as one $p\times q$ '
                          r'coefficient matrix.'),
            'implementation': ('`n4m_estimators_o2pls_fit` (`fit_o2pls` in '
                               '`cpp/src/core/multiblock_extensions.cpp`; Python role '
                               '`n4m.roles.O2PLS`). Parameters: `n_predictive` (default 2, at '
                               'least 1), `n_x_orthogonal` (default 1) and `n_y_orthogonal` '
                               '(default 1). The generic estimator role selects the SVD solver, '
                               'which is the joint-SVD profile described above; `N4M_SOLVER_NIPALS` '
                               'in the direct C API runs the older centred peel-and-fit '
                               'algorithm, the only path that fills the per-component fields '
                               '`w_predictive`, `c_predictive`, `w_x_orthogonal`, '
                               '`c_y_orthogonal` and `b_predictive`. The joint-SVD fit requires '
                               '$k\\le\\min(n,p,q)$ and, when an orthogonal count is nonzero, '
                               '$k+\\max(n_x,n_y)\\le\\min(p,q)$ and each orthogonal count at most '
                               'the smaller of $k+\\max(n_x,n_y)$ and the block width minus '
                               '$k+\\max(n_x,n_y)$. A rank-deficient SVD or score regression '
                               'returns a numerical-failure status; the rank test uses a relative '
                               'singular-value cutoff of machine epsilon times the matrix '
                               'dimension and the largest singular value. Existing serialized '
                               'affine estimators replay their saved coefficients. The result '
                               'holds the $p\\times q$ coefficients, zero `x_mean` and `y_mean`, '
                               'in-sample predictions and the RMSE.')},
 'on_pls': {'paper': 'Löfstedt, T. & Trygg, J. (2011). *OnPLS — a novel multiblock method for the '
                     'modelling of predictive and orthogonal variation*. Journal of Chemometrics '
                     '25(8), 441–455. Verified primary link: '
                     '[https://doi.org/10.1002/cem.1388](https://doi.org/10.1002/cem.1388).'},
 'one_se_rule': {'paper': 'Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of '
                          'Statistical Learning*, 2nd ed., Springer, §7.10. Verified primary link: '
                          '[https://doi.org/10.1007/978-0-387-84858-7](https://doi.org/10.1007/978-0-387-84858-7).'},
 'opls': {'paper': 'Trygg, J. & Wold, S. (2002). *Orthogonal projections to latent structures '
                   '(O-PLS)*. Journal of Chemometrics 16(3), 119--128. DOI '
                   '[10.1002/cem.695](https://doi.org/10.1002/cem.695).'},
 'pcr': {'implementation': ('`n4m_estimators_pcr_fit` (`fit_pcr_svd` in `cpp/src/core/model.cpp`; '
                           'Python role `n4m.roles.PCR`). Parameters: `n_components` (default 2), '
                           '`center_x` (true), `scale_x` (true), `center_y` (true) and `scale_y` '
                           '(false); the ABI fixes the SVD solver. Scaling divides by the sample '
                           'standard deviation (divisor $n-1$); a column whose deviation is not '
                           'finite or is below ten machine epsilons keeps scale one. The SVD is a '
                           'one-sided Jacobi SVD of the preprocessed matrix itself, so the Gram '
                           'matrix is never formed. Right singular vectors take a deterministic '
                           'sign. The number of components cannot exceed $\\min(n,p)$. A direction '
                           'whose singular value is at most $(n+p)\\,\\varepsilon\\,\\sigma_1$ is '
                           'unresolved: it and every later component are returned as null '
                           'components (zero weights, loadings, scores and response loadings) that '
                           'add nothing to the coefficients. The result holds the coefficients in '
                           'input units, the means and scales of both blocks, weights, loadings, '
                           'rotations, in-sample predictions and the RMSE; prediction replays the '
                           'affine map with the training means.'),
         'paper': ('Massy, W. F. (1965). *Principal Components Regression in Exploratory '
                   'Statistical Research*. Journal of the American Statistical Association '
                   '60(309), 234–256. DOI '
                   '[10.1080/01621459.1965.10480787](https://doi.org/10.1080/01621459.1965.10480787). '
                   'Reference package: Mevik, B.-H. & Wehrens, R. (2007). *The pls Package: '
                   'Principal Component and Partial Least Squares Regression in R*. Journal of '
                   'Statistical Software 18(2). DOI '
                   '[10.18637/jss.v018.i02](https://doi.org/10.18637/jss.v018.i02). Both records '
                   'were checked against the Crossref entry of their DOI.'),
         'principle': (r'Preprocessing uses the calibration rows only: every column of X is '
                       r'centred and, by default, divided by its sample standard deviation '
                       r'(divisor $n-1$), and every response is centred and, by default, not '
                       r'scaled. The compact SVD of the preprocessed predictors, '
                       r'$\mathbf X_s=\mathbf U\boldsymbol\Sigma\mathbf V^\top$, supplies the $k$ '
                       r'leading right singular vectors $\mathbf V_k$ and the orthogonal scores '
                       r'$\mathbf T_k=\mathbf X_s\mathbf V_k=\mathbf U_k\boldsymbol\Sigma_k$. The '
                       r'response loadings are the least-squares coefficients of the centred '
                       r'responses on these scores, $\mathbf Q=\mathbf Y_c^\top\mathbf T_k'
                       r'\boldsymbol\Sigma_k^{-2}$, which gives the coefficient matrix '
                       r'$\mathbf B_s=\mathbf V_k\boldsymbol\Sigma_k^{-1}\mathbf U_k^\top'
                       r'\mathbf Y_c=\mathbf V_k\boldsymbol\Sigma_k^{-2}\mathbf T_k^\top'
                       r'\mathbf Y_c$. The coefficients are mapped back to the input units and '
                       r'predictions are $\hat{\mathbf y}=\bar{\mathbf y}+(\mathbf x-'
                       r'\bar{\mathbf x})\mathbf B$. Components are ordered by predictor variance '
                       r'without using Y, which is the defining contrast with PLS.')},
 'pls': {'paper': 'de Jong, S. (1993). *SIMPLS: an alternative approach to partial least squares '
                  'regression*. Chemometrics and Intelligent Laboratory Systems 18(3), 251--263. '
                  'DOI '
                  '[10.1016/0169-7439(93)85002-X](https://doi.org/10.1016/0169-7439(93)85002-X).',
         'implementation': ('Dispatched through `Algorithm.PLS_REGRESSION` + `Solver.SIMPLS` in '
                            'libn4m (the `n4m_model_fit` C entry point). The same `Model.fit` / '
                            '`Model.predict` surface is used by every binding. NIPALS, SVD, '
                            'power-iteration, randomised-SVD, orthogonal-scores, kernel and '
                            'wide-kernel solver variants are all available — see the `Solver` '
                            'enum.\n\n'
                            'The catalog method `models.pls.pls_fit_simple` (C ABI '
                            '`n4m_estimators_pls_fit`, Python role `n4m.roles.SimplePLS`, '
                            '`n4m.estimators.regression.latent.pls`) is the fixed SIMPLS profile '
                            'of this page. Its only parameter is `n_components` (default 2). X '
                            'and Y are both centred and scaled to unit sample standard deviation '
                            '(divisor $n-1$) on the calibration rows, SIMPLS is fitted on all '
                            'response columns together, and the coefficients are returned in the '
                            'original units with `x_mean` and `y_mean`, so predictions are '
                            '$\\bar{\\mathbf y}+(\\mathbf x-\\bar{\\mathbf x})\\mathbf B$. The '
                            'registry note above (centred, unscaled) describes the registry '
                            'comparison and not this profile. The equivalence of SIMPLS and '
                            'NIPALS stated in the principle section holds to rounding error '
                            'for one response in the parity cells of the limits section; with '
                            'several responses the two deflations give different models '
                            '(3.2e-2 in the three-response cell), and this profile is SIMPLS.')},
 'pls_cox': {'implementation': (
                 r"`n4m_estimators_pls_cox_fit` (role regressor, state `pls_cox`). Parameters: "
                 r"`n_components` (default 2), `max_iter` (default 50) and `tol` (default "
                 r"$10^{-10}$). Y has two columns: the survival time, then the event indicator "
                 r"(non-zero = event); the times must be finite and at least one event is "
                 r"required. X is centred and divided by its population standard deviation "
                 r"(divisor $n$; a zero-variance column keeps scale 1). The centred deviance "
                 r"residuals are regressed on X by NIPALS PLS1 with at most $\min(k,n-1,p)$ "
                 r"components (the loop stops early when a weight or score vanishes). The Breslow "
                 r"partial likelihood is maximized on the scores by undamped Newton-Raphson, at "
                 r"most `max_iter` steps, stopping when the largest step is below `tol` or, if a "
                 r"step is not finite, on the last finite coefficients. The fit then tests "
                 r"whether the scores give every event a strictly larger linear predictor than the "
                 r"other members of its risk set and returns `N4M_ERR_CONVERGENCE_FAILED` if so. "
                 r"The state holds the input-scale coefficients and the X mean, and prediction "
                 r"returns $(\mathbf x-\bar{\mathbf x})^\top\mathbf b$. The Breslow baseline hazard "
                 r"at the event times is computed at the fitted risk scores."),
             'paper': (
                 r"Bastien, P. (2008). *Deviance residuals based PLS regression for "
                 r"censored data in high dimensional setting*. Chemometrics and Intelligent "
                 r"Laboratory Systems 91(1), 78--86. DOI "
                 r"[10.1016/j.chemolab.2007.09.009](https://doi.org/10.1016/j.chemolab.2007.09.009)." "\n\n"
                 r"Reference package: Bastien, P., Bertrand, F., Meyer, N. & Maumy-Bertrand, M. "
                 r"(2015). *Deviance residuals-based sparse PLS and sparse kernel PLS regression "
                 r"for censored data*. Bioinformatics 31(3), 397--404. DOI "
                 r"[10.1093/bioinformatics/btu660](https://doi.org/10.1093/bioinformatics/btu660). "
                 r"The documentation of `plsRcox::coxplsDR` cites it for the deviance-residual "
                 r"route. R package `plsRcox` 1.8.2: Bertrand, F. & Maumy-Bertrand, M. (2026). "
                 r"*Partial Least Squares Regression for Cox Models and Related Techniques*. "
                 r"DOI [10.32614/CRAN.package.plsRcox](https://doi.org/10.32614/CRAN.package.plsRcox)." "\n\n"
                 r"Cox model and Breslow ties: Cox, D. R. (1972). *Regression models and "
                 r"life-tables*. Journal of the Royal Statistical Society: Series B 34(2), "
                 r"187--202. DOI "
                 r"[10.1111/j.2517-6161.1972.tb00899.x](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x). "
                 r"Breslow, N. (1974). *Covariance analysis of censored survival data*. "
                 r"Biometrics 30(1), 89--99. DOI "
                 r"[10.2307/2529620](https://doi.org/10.2307/2529620). "
                 r"The article records were checked against Crossref (the abstract of Bastien "
                 r"2008 could not be retrieved); the package citation is the output of R "
                 r'`citation("plsRcox")`.'),
             'principle': (
                 r"Let $t_i$ be the follow-up times and $\delta_i$ the event indicators. The null "
                 r"Cox model (no covariate) has the Breslow cumulative hazard "
                 r"$\hat H_0(t_i)=\sum_{s\le t_i}d_s/n_s$ ($d_s$ events and $n_s$ rows at risk at "
                 r"each distinct time $s$), the martingale residual $m_i=\delta_i-\hat H_0(t_i)$ and "
                 r"the deviance residual "
                 r"$d_i=\operatorname{sign}(m_i)\sqrt{-2\,[m_i+\delta_i\log(\delta_i-m_i)]}$. These "
                 r"residuals summarize the censored response. After centring, NIPALS PLS1 extracts "
                 r"$k$ components $\mathbf T=\mathbf X_s\mathbf W(\mathbf P^\top\mathbf W)^{-1}$ "
                 r"from the standardized predictors $\mathbf X_s$ against the deviance residuals. "
                 r"A Cox model $\lambda(t\mid\mathbf t)=\lambda_0(t)\exp(\mathbf t^\top\boldsymbol\beta)$ "
                 r"is fitted on the scores by maximizing the Breslow partial likelihood. The "
                 r"risk score of a new row is the linear predictor "
                 r"$(\mathbf x-\bar{\mathbf x})^\top\mathbf b$, with $\mathbf b$ the "
                 r"input-scale coefficients $\mathbf W(\mathbf P^\top\mathbf W)^{-1}\boldsymbol\beta$ "
                 r"divided by the column standard deviations."),
             'title': 'Deviance-residual PLS-Cox regression'},
 'pls_diagnostic_dmodx': {'implementation': 'Valid degrees of freedom require p>a and, for '
                                            'reference scaling, n_ref>a+1. With no reference '
                                            'residuals the implementation sets sigma to one rather '
                                            'than estimating a model-population scale.',
                          'paper': 'Eriksson, L., Byrne, T., Johansson, E., Trygg, J. & Vikström, '
                                   'C. (2013). *Multi- and Megavariate Data Analysis. Basic '
                                   'Principles and Applications*, 3rd ed., Umetrics Academy, §4.7. '
                                   'Verified primary catalogue: '
                                   '[https://search.worldcat.org/title/891362497](https://search.worldcat.org/title/891362497).',
                          'principle': "Let Q be an observation's squared X reconstruction "
                                       'residual and let a be the number of components. The '
                                       'implementation reports $\\sqrt{Q/(p-a)}/\\sigma$, where '
                                       '$\\sigma=\\sqrt{\\sum Q_{ref}/((p-a)(n_{ref}-a-1))}$ when '
                                       'a reference set is supplied.'},
 'pls_diagnostic_q': {'paper': 'Jackson, J. E. & Mudholkar, G. S. (1979). *Control procedures for '
                               'residuals associated with principal component analysis*. '
                               'Technometrics 21(3), 341–349. Verified primary link: '
                               '[https://doi.org/10.1080/00401706.1979.10489779](https://doi.org/10.1080/00401706.1979.10489779).'},
 'pls_diagnostic_t2': {'paper': "Hotelling, H. (1931). *The generalization of Student's ratio*. "
                                'Annals of Mathematical Statistics 2(3), 360--378. DOI '
                                '[10.1214/aoms/1177732979](https://doi.org/10.1214/aoms/1177732979).'},
 'pls_glm': {'implementation': 'One model per response column, as plsRglm with scaleX = '
                               'FALSE: Gaussian weights use the closed-form partial regression, '
                               'Poisson and binomial weights and the final score model use IRLS as '
                               'R stats::glm.fit runs it (start, at most `max_iter` steps, stop '
                               'when the relative deviance change is below `tol`; defaults 25 and '
                               '1e-8, the glm.control defaults). Predictions are the '
                               'mean response $g^{-1}(\\mathbf X\\mathbf B+b_0)$.',
             'paper': 'Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised '
                      'linear regression*. Computational Statistics & Data Analysis 48(1), '
                      '17--46. DOI '
                      '[10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).',
             'principle': 'Component $k$ weights column $j$ by the coefficient of the deflated '
                          '$\\mathbf X_j$ in the GLM of $y$ on $(1,\\mathbf t_1,\\dots,'
                          '\\mathbf t_{k-1},\\mathbf X_j)$; the normalized weights give the '
                          'score $\\mathbf t_k$ and $\\mathbf X$ is deflated on it. A final GLM '
                          'of $y$ on $(1,\\mathbf T)$ with the identity, log or logit link is '
                          'folded back to the input scale through $\\mathbf W(\\mathbf P^\\top'
                          '\\mathbf W)^{-1}$.',
             'title': 'PLS generalized linear regression'},
 'pls_lda': {'paper': 'Barker, M. & Rayens, W. (2003). *Partial least squares for discrimination*. '
                      'Journal of Chemometrics 17(3), 166--173. DOI '
                      '[10.1002/cem.785](https://doi.org/10.1002/cem.785).'},
 'pls_logistic': {'implementation': 'Probabilities are produced by the multinomial softmax head in '
                                    '`cpp/src/core/pls_logistic.cpp`. Component count, '
                                    'regularization, and convergence settings all affect '
                                    'calibration.',
                  'paper': 'Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS '
                           'generalised linear regression*. Computational Statistics & Data '
                           'Analysis 48(1), 17–46. Verified primary link: '
                           '[https://doi.org/10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).',
                  'principle': 'The implementation extracts a fixed PLS score matrix, then fits a '
                               'ridge-regularized multinomial logistic model on those scores with '
                               'Newton updates and a softmax likelihood. Unlike iterative PLS-GLR '
                               'variants, it does not recompute PLS directions from an IRLS '
                               'working response.'},
 'pls_monitoring': {'implementation': (
                        r"`n4m_metrics_pls_monitoring_run` (procedure; inputs `y` and "
                        r"`target_domain` required). Parameters: `n_components` (default 2), "
                        r"`center_x`, `scale_x`, `center_y` and `scale_y` (default on) and `alpha` "
                        r"(default 0.05, in $(0,1)$). The procedure fits a PLS model with stored "
                        r"training scores on the training rows (phase one), derives both limits from "
                        r"those rows, and evaluates the target-domain rows (phase two). The result "
                        r"holds `t2` and `q` of the monitored rows, `t2_reference` and "
                        r"`q_reference` of the training rows, `t2_threshold`, `q_threshold` and "
                        r"`alpha`, and the integer alarm vectors `t2_alarms`, `q_alarms` and "
                        r"`any_alarms`. No parametric F approximation for $T^2$ and no "
                        r"Jackson--Mudholkar approximation for $Q$ is evaluated; the reference-set "
                        r"size and representativeness determine the empirical limits."),
                    'paper': (
                        r"Kourti, T. & MacGregor, J. F. (1996). *Multivariate SPC methods for "
                        r"process and product monitoring*. Journal of Quality Technology 28(4), "
                        r"409--428. DOI "
                        r"[10.1080/00224065.1996.11979699](https://doi.org/10.1080/00224065.1996.11979699). "
                        r"The paper covers $T^2$ control charts and monitoring based on principal "
                        r"component analysis and partial least squares. The control limits "
                        r"implemented here are empirical quantiles of the reference statistics, not "
                        r"limits derived from a distributional approximation." "\n\n"
                        r"Reference package: Kucheryavskiy, S. (2020). *mdatools -- R package for "
                        r"chemometrics*. Chemometrics and Intelligent Laboratory Systems 198, "
                        r"103937. DOI "
                        r"[10.1016/j.chemolab.2020.103937](https://doi.org/10.1016/j.chemolab.2020.103937). "
                        r"The article records were checked against Crossref; the package citation is "
                        r'the output of R `citation("mdatools")` (version 0.15.0).'),
                    'principle': (
                        r"A PLS model with $k$ components is fitted on the reference rows (phase "
                        r"one), with the centring and scaling flags of the procedure. For a row in "
                        r"the model's X space the scores are $\mathbf t=\mathbf R^\top\mathbf x$ and "
                        r"the two statistics are $T^2=\sum_a t_a^2/s_a^2$, where $s_a^2$ is the "
                        r"sample variance (divisor $m-1$) of the reference scores of component $a$, "
                        r"and $Q=\lVert\mathbf x-\mathbf P\mathbf t\rVert^2$, the squared residual "
                        r"of $\mathbf x$ after reconstruction by the loadings. Each control limit is "
                        r"the empirical $(1-\alpha)$ quantile of the statistic over the $m$ "
                        r"reference rows, with linear interpolation between order statistics at "
                        r"position $(1-\alpha)(m-1)$ (the type-7 rule of R `quantile`). A monitored "
                        r"row raises a $T^2$ alarm, a $Q$ alarm, or a combined alarm when the "
                        r"statistic is strictly greater than its limit. The reference statistics "
                        r"are in-sample for the PLS model."),
                    'title': 'PLS monitoring (Hotelling T² and Q with empirical limits)'},
 'pls_qda': {'implementation': 'SIMPLS fits centered one-hot targets. The QDA head uses '
                               'empirical class priors and sample covariances in latent space. '
                               'It requires positive definite covariances on the resolved '
                               'directions. The independent reference uses R pls and MASS.',
             'paper': 'Pérez-Enciso, M. & Tenenhaus, M. (2003). *Prediction of clinical outcome '
                      'with microarray data: a partial least squares discriminant analysis '
                      '(PLS-DA) approach*. Human Genetics 112, 581--592. DOI '
                      '[10.1007/s00439-003-0921-9](https://doi.org/10.1007/s00439-003-0921-9).',
             'principle': 'PLS first supplies a low-dimensional supervised score space. QDA then '
                          'estimates a separate mean and sample covariance for each class and '
                          'compares Gaussian discriminant scores including the empirical log class '
                          'prior.'},
 'pso_select': {'implementation': '`cpp/src/core/pso_selection.cpp`. Primary reference: the '
                                  'paper-derived shared-draw binary PSO of the published-reference '
                                  'harness (`run_pso_paper`), with the same declared repair; the '
                                  'number of repaired positions is reported as the scalar '
                                  '`n_repairs`, and its draws come from the draw source like every '
                                  'other random call. Secondary reference: pyswarms 1.3.0 '
                                  '`discrete.BinaryPSO`, equivalent-on-domain: exact where the '
                                  'repair never triggers (pyswarms shares one vector of position '
                                  'uniforms across the particles). The native result is proven '
                                  'against the primary reference with its recorded random draws '
                                  'injected through the `draws` fit input: the selected variables '
                                  'and the exposed criteria agree within atol 1e-12 + rtol 1e-10 '
                                  '([selector published '
                                  'references](../parity/selector_published_references.md)).',
                'paper': 'Kennedy, J. & Eberhart, R. C. (1997). *A discrete binary version of the '
                         'particle swarm algorithm*. IEEE International Conference on Systems, '
                         'Man, and Cybernetics, vol. 5, 4104–4108. Verified primary link: '
                         '[https://doi.org/10.1109/ICSMC.1997.637339](https://doi.org/10.1109/ICSMC.1997.637339). '
                         'Particle swarm optimization: Kennedy, J. & Eberhart, R. (1995). IEEE '
                         'ICNN 1995, vol. 4, 1942–1948. '
                         '[https://doi.org/10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968).',
                'principle': 'Each of the `n_swarm` particles is a binary mask over the p '
                             'variables with a continuous velocity. Positions start uniform on {0, '
                             '1} and velocities uniform on [−`v_max`, `v_max`]. Each step '
                             'evaluates every particle by the CV RMSE of PLS on its variables; a '
                             'personal best moves only on a strictly smaller RMSE, and the global '
                             'best is updated once the whole swarm is evaluated (synchronous). The '
                             'velocity becomes clamp(w v + c1 r1 (pbest − x) + c2 r2 (gbest − x), '
                             '±`v_max`) and each bit is set when a uniform draw is below the '
                             'sigmoid 1 / (1 + e^(−v)). Declared repair, outside the paper: a mask '
                             'with fewer than `n_components` variables gets random unselected '
                             'variables turned on until it has `n_components`. The selection is '
                             'the global-best mask.'},
 'random_frog_select': {'implementation': '`cpp/src/core/random_frog_selection.cpp`, the '
                                          'reversible-jump chain of libPLS 1.95 `randomfrog_pls` '
                                          'with the regression-coefficient criterion; `top_k` is '
                                          'required. Primary reference: libPLS 1.95 '
                                          '`randomfrog_pls`, run in GNU Octave. Secondary '
                                          'reference: auswahl RandomFrog, known-divergence (its '
                                          'own proposal chain and candidate-size policy). The '
                                          'native result is proven against the primary reference '
                                          'with its recorded random draws injected through the '
                                          '`draws` fit input: the selected variables and the '
                                          'exposed criteria agree within atol 1e-12 + rtol 1e-10 '
                                          '([selector published '
                                          'references](../parity/selector_published_references.md)).',
                        'paper': 'Li, H., Xu, Q. & Liang, Y. (2012). *Random frog: an efficient '
                                 'reversible jump Markov chain Monte Carlo-like approach for '
                                 'variable selection with applications to gene selection and '
                                 'disease classification*. Analytica Chimica Acta 740, 20–26. '
                                 'Verified primary link: '
                                 '[https://doi.org/10.1016/j.aca.2012.06.031](https://doi.org/10.1016/j.aca.2012.06.031).',
                        'principle': 'The chain starts from `initial_size` random variables (at '
                                     'least 2). Each of the `n_iterations` steps draws a candidate '
                                     'size from a normal centred on the initial size (standard '
                                     'deviation 0.3 times it, at least 2 and at most p). A larger '
                                     'candidate adds random variables outside the current set, '
                                     'refits PLS on the union and keeps the variables of largest '
                                     'absolute coefficients; a smaller one keeps the largest '
                                     'coefficients of the current set. The candidate replaces the '
                                     'current set when its RMSECV (3 folds, rows sorted by y) is '
                                     'lower, otherwise with probability 0.1 RMSECV_current / '
                                     'RMSECV_candidate. Every variable of the resulting set is '
                                     'counted; the selection probability is the count over the '
                                     'iterations, and the selection is the `top_k` most probable '
                                     'variables.'},
 'random_subspace_pls': {'paper': 'Ho, T. K. (1998). *The random subspace method for constructing '
                                  'decision forests*. IEEE TPAMI 20(8), 832–844. — adapted for PLS '
                                  'regressors. Verified primary link: '
                                  '[https://doi.org/10.1109/34.709601](https://doi.org/10.1109/34.709601).'},
 'randomization_select': {'implementation': '`cpp/src/core/randomization_selection.cpp` applies '
                                            'the unadjusted per-variable cutoff `p <= alpha`. No '
                                            'published implementation of this per-variable '
                                            'response-permutation test of PLS coefficients was '
                                            'found (plsVarSel, pls, mvdalab and auswahl were '
                                            'checked). Primary reference: the paper-derived '
                                            'procedure restated from R pls `simpls.fit` on the '
                                            'native permutations (shared draws). Secondary '
                                            'reference: the same test on base R `sample()` '
                                            'permutations, known-divergence (another realisation '
                                            'of the null distribution). False-discovery-rate '
                                            'control such as Benjamini--Hochberg is advisable for '
                                            'many simultaneous tests but is not implemented here.',
                          'paper': 'Phipson, B. & Smyth, G. K. (2010). *Permutation p-values '
                                   'should never be zero: calculating exact p-values when '
                                   'permutations are randomly drawn*. Statistical Applications in '
                                   'Genetics and Molecular Biology 9(1), article 39. Verified '
                                   'primary link: '
                                   '[https://doi.org/10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585). '
                                   'Westad, F. & Martens, H. (2000), JNIRS 8(2), 117–124 '
                                   '([https://doi.org/10.1255/jnirs.271](https://doi.org/10.1255/jnirs.271)), '
                                   'formerly cited here, describes a different method: '
                                   'jack-knife significance tests of PLS coefficients in '
                                   'cross-validation (R pls `jack.test`).',
                          'principle': 'The PLS model is fitted on the observed responses, and the '
                                       'score of each variable is the largest absolute regression '
                                       'coefficient over the responses. The responses are permuted '
                                       '`n_permutations` times (B) and the model refitted each '
                                       'time; with c the number of permutations whose score '
                                       'reaches the observed one, the p-value is (c + 1) / (B + '
                                       '1), and the variables with p <= alpha are retained.'},
 'recursive_pls': {'paper': 'Helland, K., Berntsen, H. E., Borgen, O. S. & Martens, H. (1992). '
                            '*Recursive algorithm for partial least squares regression*. '
                            'Chemometrics and Intelligent Laboratory Systems 14(1--3), 129--137. '
                            'DOI '
                            '[10.1016/0169-7439(92)80098-O](https://doi.org/10.1016/0169-7439(92)80098-O).'},
 'rep_select': {'implementation': '`cpp/src/core/rep_selection.cpp`. Primary reference: R '
                                  'plsVarSel 0.10 `rep_pls` (pls 2.8-5); no secondary reference. '
                                  'The direct C function takes `n_components`, `ratio`, '
                                  '`vip_threshold`, `n_repeats` and `seed`. The native result is '
                                  'proven against the primary reference with its recorded random '
                                  'draws injected through the `draws` fit input: the selected '
                                  'variables and the exposed criteria agree within atol 1e-12 + '
                                  'rtol 1e-10 ([selector published '
                                  'references](../parity/selector_published_references.md)).',
                'paper': 'Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). '
                         '*A partial least squares based algorithm for parsimonious variable '
                         'selection*. Algorithms for Molecular Biology 6, 27. Verified primary '
                         'link: '
                         '[https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27).',
                'principle': 'REP-PLS runs the BVE-PLS VIP elimination path on `n_repeats` '
                             'independent calibration/test splits. On each split the chosen step '
                             'starts at the first minimum of the test error and moves to every '
                             'later step whose test predictions a paired one-sided t test (the '
                             "minimum's predictions against the later step's) does not separate at "
                             'p > 0.1; the last such step wins. A variable is kept when its '
                             'selection frequency over the splits exceeds mean(frequency) + '
                             'sd(frequency) / p, with p the number of variables.',
                'title': 'REP-PLS — Regularized elimination procedure'},
 'ridge_pls': {'implementation': 'The fit honours the requested centring and scaling for X and Y '
                                 'and the selected PLS solver. It fits the augmented matrices '
                                 'without re-centring and maps coefficients back to the original units.',
               'paper': 'Hoerl, A. E. & Kennard, R. W. (1970). *Ridge regression: biased '
                        'estimation for nonorthogonal problems*. Technometrics 12(1), 55–67. — '
                        'combined with PLS via Tikhonov regularisation of the inner regression. '
                        'Verified primary link: '
                        '[https://doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634).',
               'principle': 'The method augments the configured training design with '
                            '$\\sqrt{\\lambda}\\mathbf I_p$ rows in X and matching zero rows in Y, '
                            'then fits PLS to that augmented problem. Consequently the penalty can '
                            'alter the latent directions as well as shrink the final regression '
                            'coefficients.'},
 'robust_pls': {'implementation': 'PRM centres each training column at its median by default, '
                                  'matching the preprocessing of `chemometrics::prm(opt="median")`. '
                                  'Both scale flags default to false. An enabled scale flag divides the '
                                  'corresponding columns by their MAD, with R\'s factor 1.4826 and '
                                  'unit scaling for zero MAD. Centre flags control the median '
                                  'subtraction. The weighted latent fits reuse that preprocessing '
                                  'without re-centring. The public `huber_k` is the Fair tuning constant '
                                  'in PRM mode. The legacy branch performs Huber IRLS.',
                'paper': 'Serneels, S., Croux, C., Filzmoser, P. & Van Espen, P. J. (2005). '
                         '*Partial robust M-regression*. Chemometrics and Intelligent Laboratory '
                         'Systems 79(1--2), 55--64. DOI '
                         '[10.1016/j.chemolab.2005.04.007](https://doi.org/10.1016/j.chemolab.2005.04.007).',
                'principle': 'The default robust path follows a partial robust M-regression style '
                             'iteration: residual and leverage information update Fair robustness '
                             'weights before weighted latent fits. Fair weights decay smoothly '
                             'rather than clipping residual influence at the Huber threshold.'},
 'rosa': {'paper': ('Liland, K. H., Næs, T. & Indahl, U. G. (2016). *ROSA—a fast extension of '
                    'partial least squares regression for multiblock data analysis*. Journal of '
                    'Chemometrics 30(11), 651–662. DOI '
                    '[10.1002/cem.2824](https://doi.org/10.1002/cem.2824). Reference package: '
                    'Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and '
                    'Machine Learning*. R package version 0.8.10, '
                    '<https://CRAN.R-project.org/package=multiblock>. Canonical weights for '
                    'several responses: Indahl, U. G., Liland, K. H. & Næs, T. (2009). '
                    '*Canonical partial least squares—a unified PLS approach to classification '
                    'and regression problems*. Journal of Chemometrics 23(9), 495–504. DOI '
                    '[10.1002/cem.1243](https://doi.org/10.1002/cem.1243). The article records '
                    'were checked against Crossref; the package citation is the output of R '
                    '`citation("multiblock")`.'),
         'principle': (r'The blocks are centred column-wise on the calibration rows and are '
                       r'neither scaled nor weighted; every response is centred by its own mean. '
                       r'Components are added one at a time. For component $a$ and each block $b$, '
                       r'with $\mathbf R$ the current response residual and $\mathbf X_b$ the '
                       r'block after the deflations so far, the candidate weight is '
                       r'$\mathbf w_b\propto\mathbf W_0\mathbf a$ with $\mathbf W_0=\mathbf X_b^\top'
                       r'\mathbf R$ and $\mathbf a$ the first canonical coefficient vector of the '
                       r'centred, undeflated $\mathbf X_b\mathbf W_0$ against $\mathbf R$ (the '
                       r'canonical PLS weight of `multiblock::rosa(canonical = TRUE)`, the default '
                       r'`weight_rule = "canonical"`); `weight_rule = "pls2"` takes the dominant '
                       r'left singular vector of $\mathbf W_0$ instead (`canonical = FALSE`), and '
                       r'the candidate score $\mathbf t_b=\mathbf X_b\mathbf w_b$ is '
                       r'orthogonalised against the scores already extracted. The block whose '
                       r'candidate maximises $\sum_j(\mathbf t_b^\top\mathbf r_j)^2/'
                       r'(\mathbf t_b^\top\mathbf t_b)$, the reduction of the residual sum of '
                       r'squares of Y, is selected (the lowest block index wins a tie). The '
                       r'response loading $\mathbf q=\mathbf R^\top\mathbf t/(\mathbf t^\top'
                       r'\mathbf t)$ is added to the fit, $\mathbf R$ is updated, and only the '
                       r'selected block is deflated by $\mathbf t$ with the loading $\mathbf p='
                       r'\mathbf X_b^\top\mathbf t/(\mathbf t^\top\mathbf t)$; the package does '
                       r'not deflate the blocks, which gives the same scores because every '
                       r'candidate score is orthogonalised against the earlier ones. With one '
                       r'response both rules give the normalised $\mathbf X_b^\top\mathbf r$. The number of '
                       r'components is an input and is not cross-validated by the native fit. The '
                       r'maps of all components are accumulated into one affine predictor over '
                       r'the concatenated blocks, so held-out rows are centred with the '
                       r'calibration means, and the block selected for each component is '
                       r'returned as `selected_block_per_component`.'),
         'implementation': ('`n4m_estimators_rosa_fit` (`fit_rosa` in '
                            '`cpp/src/core/multiblock_extensions.cpp`; Python role '
                            '`n4m.roles.ROSA`). Parameters: `n_components` (default 2) and '
                            '`weight_rule`. The fit '
                            'input `blocks` lists the ordered block widths, which sum to the '
                            'number of columns. No block scaling or block weights are applied. '
                            'Parameter `weight_rule` (`canonical`, default, or `pls2`; '
                            '`n4m_estimators_rosa_fit_v2`, ABI 2.29). Singular vectors come from '
                            'the one-sided Jacobi SVD. The result holds the '
                            'coefficients over the concatenated blocks, the per-block '
                            'coefficient rows `block_coefficients_<b>`, `x_mean`, `y_mean`, '
                            '`selected_block_per_component` and the in-sample predictions.')},
 'scars_select': {'implementation': '`cpp/src/core/scars_selection.cpp`. No implementation of the '
                                    "paper was published; H. D. Li's `scarspls.m` is a simplified "
                                    'CARS, a different method. Primary reference: the '
                                    'paper-derived '
                                    '`benchmarks/cross_binding/selector_references/octave/scars_ref.m`, '
                                    'written as a sibling of libPLS 1.95 `carspls` so that every '
                                    'shared step is libPLS, run in GNU Octave. The choices the '
                                    'paper leaves open (schedule index, defaults) are listed in '
                                    'the source header. No secondary reference. The native result '
                                    'is proven against the primary reference with its recorded '
                                    'random draws injected through the `draws` fit input: the '
                                    'selected variables and the exposed criteria agree within atol '
                                    '1e-12 + rtol 1e-10 ([selector published '
                                    'references](../parity/selector_published_references.md)).',
                  'paper': 'Zheng, K., Li, Q., Wang, J., Geng, J., Cao, P., Sui, T., Wang, X. & '
                           'Du, Y. (2012). *Stability competitive adaptive reweighted sampling '
                           '(SCARS) and its applications to multivariate calibration of NIR '
                           'spectra*. Chemometrics and Intelligent Laboratory Systems 112, 48–54. '
                           'Verified primary link: '
                           '[https://doi.org/10.1016/j.chemolab.2012.01.002](https://doi.org/10.1016/j.chemolab.2012.01.002).',
                  'principle': 'Each of the `n_loops` loops (N) fits PLS on `n_monte_carlo` random '
                               'subsets of floor(n · `sample_ratio`) rows. The stability of '
                               'variable j is |mean(b_j)| / sd(b_j) over these fits. Enforced '
                               'selection keeps the K = round(p r_i) most stable variables, with '
                               'r_i = a e^(−k i) for i = 1..N, a = (p/2)^(1/(N−1)) and k = '
                               'ln(p/2)/(N−1), so r_1 = 1 and r_N = 2/p. Adaptive reweighted '
                               'sampling then draws p indices with replacement, weighted by '
                               "stability, and their distinct values form the loop's subset. Each "
                               'subset is cross-validated as in CARS (`n_folds`, `cv_order`, '
                               '`lv_rule`); the selection is the subset of the first minimum '
                               'RMSECV.'},
 'shaving_select': {'paper': 'Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review '
                             'of variable selection methods in partial least squares regression*. '
                             'Chemometrics and Intelligent Laboratory Systems 118, 62–69 (§3.2 '
                             'Shaving). Verified primary link: '
                             '[https://doi.org/10.1016/j.chemolab.2012.07.010](https://doi.org/10.1016/j.chemolab.2012.07.010).'},
 'sipls_select': {'paper': 'Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & '
                           'Engelsen, S. B. (2000). *Interval partial least-squares regression '
                           '(iPLS): a comparative chemometric study with an example from '
                           'near-infrared spectroscopy*. Applied Spectroscopy 54(3), 413–419 — '
                           'same paper as `interval_select`; siPLS is the synergy-combinations '
                           'extension proposed in §3. Verified primary link: '
                           '[https://doi.org/10.1366/0003702001949500](https://doi.org/10.1366/0003702001949500).'},
 'so_pls': {'paper': ('Næs, T., Tomic, O., Mevik, B.-H. & Martens, H. (2011). *Path modelling by '
                      'sequential PLS regression*. Journal of Chemometrics 25(1), 28–40. DOI '
                      '[10.1002/cem.1357](https://doi.org/10.1002/cem.1357). Reference package: '
                      'Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics '
                      'and Machine Learning*. R package version 0.8.10, '
                      '<https://CRAN.R-project.org/package=multiblock>. The article record was '
                      'checked against Crossref (online 2010-12-29, issue 25(1) of January '
                      '2011); the package citation is the output of R `citation("multiblock")`.'),
            'principle': (r'The blocks are processed in the order given. Y and every block are '
                          r'centred on the calibration rows; there is no scaling and there are no '
                          r'block weights. Block $b$ is first orthogonalised against every score '
                          r'vector $\mathbf t_a$ extracted from the previous blocks, '
                          r'$\mathbf X_b^{\perp}=\mathbf X_b-\sum_a\mathbf t_a(\mathbf t_a^\top'
                          r'\mathbf X_b)/(\mathbf t_a^\top\mathbf t_a)$. A PLS2 regression with '
                          r'$k_b$ components, fitted on all response columns together (NIPALS components whose '
                          r'weight is the dominant left singular vector of the current '
                          r'$\mathbf X_b^{\perp\top}\mathbf Y$, computed exactly), '
                          r'then relates $\mathbf X_b^{\perp}$ to the current response residual, '
                          r'and its fitted contribution $\mathbf T_b\operatorname{diag}(\mathbf b)'
                          r'\mathbf Q^\top$ is subtracted from the residual before the next block. '
                          r'A block with $k_b=0$ contributes nothing. The coefficients of each '
                          r'block are composed with its accumulated orthogonalisation map, so '
                          r'the predictor is affine over the concatenated centred columns, '
                          r'$\hat{\mathbf y}=\bar{\mathbf y}+(\mathbf x-\bar{\mathbf x})'
                          r'\mathbf B$. The allocation $(k_1,\dots,k_B)$ is an input, and the '
                          r'block order changes the result because each block is judged only on '
                          r'what the previous blocks left unexplained.'),
            'implementation': ('`n4m_estimators_so_pls_fit` (`fit_so_pls` in '
                               '`cpp/src/core/multiblock_extensions.cpp`; Python role '
                               '`n4m.roles.SOPLS`). Parameter: `n_components_per_block`, an '
                               'integer array with one non-negative entry per block, and the fit '
                               'input `blocks` with the ordered block widths. Each component weight is '
                               'the dominant left singular vector of the block cross-product '
                               '(one-sided Jacobi SVD), the converged NIPALS PLS2 weight. The '
                               'result holds the coefficients over the concatenated blocks, the '
                               'per-block rows `block_coefficients_<b>`, `x_mean`, `y_mean` and '
                               'the in-sample predictions.')},
 'spa_select': {'paper': 'Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., '
                         'Chame, H. C. & Visani, V. (2001). *The successive projections algorithm '
                         'for variable selection in spectroscopic multicomponent analysis*. '
                         'Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. Verified '
                         'primary link: '
                         '[https://doi.org/10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).'},
 'sparse_pls_da': {'implementation': (
                       r"`n4m_estimators_sparse_pls_da_fit` (role classifier). Parameters: "
                       r"`n_components` (default 2) and `sparsity_lambda` (the sparsity level "
                       r"$\eta$, default 0.05, in $[0,1)$); labels are non-negative integers and "
                       r"at least two classes are required. The `spls::splsda` settings "
                       r"$\kappa=0.5$, `select = simpls`, `fit = simpls`, `eps` $=10^{-4}$ and "
                       r"`maxstep` $=100$ are fixed by the role. A zero-variance column of X is "
                       r"refused. The scores are the affine map "
                       r"$(\mathbf x-\bar{\mathbf x})^\top\mathbf B+\bar{\mathbf y}$ and the "
                       r"prediction is the arg-max class written as a one-hot vector; no "
                       r"probabilities and no LDA head. The C function also has a legacy flag "
                       r"(`sparse_simpls_legacy`), not exposed by the role, that restores an older "
                       r"absolute soft-thresholding recipe so that old bundles can be reproduced."),
                   'paper': (
                       r"Chun, H. & Keleş, S. (2010). *Sparse partial least squares regression "
                       r"for simultaneous dimension reduction and variable selection*. Journal "
                       r"of the Royal Statistical Society: Series B 72(1), 3--25. DOI "
                       r"[10.1111/j.1467-9868.2009.00723.x](https://doi.org/10.1111/j.1467-9868.2009.00723.x)." "\n\n"
                       r"PLS used for discrimination: Barker, M. & Rayens, W. (2003). *Partial "
                       r"least squares for discrimination*. Journal of Chemometrics 17(3), "
                       r"166--173. DOI "
                       r"[10.1002/cem.785](https://doi.org/10.1002/cem.785). The paper relates "
                       r"PLS to canonical correlation analysis and linear discriminant analysis "
                       r"to explain why PLS locates group structure." "\n\n"
                       r"Related sparse PLS formulations, not implemented here: Lê Cao, K.-A., "
                       r"Rossouw, D., Robert-Granié, C. & Besse, P. (2008). *A sparse PLS for "
                       r"variable selection when integrating omics data*. Statistical Applications "
                       r"in Genetics and Molecular Biology 7(1). DOI "
                       r"[10.2202/1544-6115.1390](https://doi.org/10.2202/1544-6115.1390); its "
                       r"sparsity is a Lasso penalization of the PLS loading vectors in the "
                       r"singular value decomposition. Lê Cao, K.-A., Boitard, S. & Besse, P. "
                       r"(2011). *Sparse PLS discriminant analysis: biologically relevant feature "
                       r"selection and graphical displays for multiclass problems*. BMC "
                       r"Bioinformatics 12, 253. DOI "
                       r"[10.1186/1471-2105-12-253](https://doi.org/10.1186/1471-2105-12-253)." "\n\n"
                       r"Reference package: Chung, D., Chun, H. & Keleş, S. (2025). *spls: sparse "
                       r"partial least squares (SPLS) regression and classification*. R package "
                       r"version 2.3-2, <https://CRAN.R-project.org/package=spls>. The article "
                       r"records were checked against Crossref (the abstracts of Barker and "
                       r"Rayens and of both Lê Cao papers were read); the package citation is "
                       r'the output of R `citation("spls")`.'),
                   'principle': (
                       r"Class labels $0,\dots,C-1$ are one-hot coded in $\mathbf Y\in\mathbb R^{n\times C}$ "
                       r"and $\mathbf Y$ is centred (not scaled); X is centred and divided by its "
                       r"sample standard deviation (divisor $n-1$). The sparse PLS of Chun and "
                       r"Keleş (2010) is run with the settings of `spls::splsda`. For component "
                       r"$k=1,\dots,K$, let $\mathbf Z=\mathbf X_1^\top\mathbf Y_c$ divided by the "
                       r"median of $|\mathbf Z|$, where $\mathbf X_1$ is the current deflated "
                       r"predictor matrix ($\mathbf X_1=\mathbf X$ at the start). The sparse direction "
                       r"$\mathbf c$ comes from the $\kappa=0.5$ power iteration "
                       r"$\mathbf a\propto\mathbf M\mathbf c$, "
                       r"$\mathbf c\leftarrow\operatorname{soft}_{\eta}(\mathbf M\mathbf a)$ with "
                       r"$\mathbf M=\mathbf Z\mathbf Z^\top$, where $\operatorname{soft}_\eta$ "
                       r"soft-thresholds at $\eta\max|\cdot|$. The columns with a non-zero "
                       r"direction in any step so far form the active set; a SIMPLS regression "
                       r"of $\mathbf Y_c$ on the active columns with $\min(k,|\text{active}|)$ "
                       r"components gives $\hat{\mathbf B}$ and the SIMPLS projection "
                       r"$\mathbf R$; the next step uses $\mathbf X_1=\mathbf X$ with its active "
                       r"columns replaced by $\mathbf X_A-\mathbf X_A\mathbf R(\mathbf R^\top"
                       r"\mathbf R)^{-1}\mathbf R^\top$ (deflation of X, the `simpls` rule of "
                       r"`spls::splsda`; the response is not deflated). The coefficients are mapped "
                       r"back to the input scale. Prediction selects the class with the largest "
                       r"score; the scores are regression outputs, not probabilities." "\n\n"
                       r"`spls::splsda` also fits an LDA or logistic classifier on the sparse "
                       r"scores; the native returns the arg-max of the regression scores instead. "
                       r"`spls::spls` defaults to `select = pls2` (deflation of the response), "
                       r"which agrees with one component only."),
                   'title': 'Sparse PLS-DA (spls::splsda sparse PLS on dummy-coded classes)'},
 'sparse_simpls': {'implementation': 'The standard branch is implemented in '
                                     '`cpp/src/core/model.cpp`. Setting the legacy compatibility '
                                     'switch selects the older per-component absolute-threshold '
                                     'algorithm, so results from the two branches are not '
                                     'interchangeable.',
                   'paper': 'Chun, H. & Keleş, S. (2010). *Sparse partial least squares regression '
                            'for simultaneous dimension reduction and variable selection*. Journal '
                            'of the Royal Statistical Society: Series B 72(1), 3--25. DOI '
                            '[10.1111/j.1467-9868.2009.00723.x](https://doi.org/10.1111/j.1467-9868.2009.00723.x).',
                   'principle': 'The default sparse path follows the Chun--Keles/R `spls` pattern. '
                                'At each step a cross-covariance direction Z is soft-thresholded '
                                'at $\\eta\\max_j|Z_j|$; nonzero variables are accumulated, '
                                'ordinary SIMPLS is refitted on that active union, and Y is '
                                'deflated for the next component. The final model is therefore a '
                                'SIMPLS refit on the selected columns, not merely a permanently '
                                'thresholded weight vector.'},
 'st_select': {'implementation': '`cpp/src/core/st_selection.cpp`. Primary reference: R plsVarSel '
                                 '0.10 `stpls` (`stpls.fit` with CV PRESS; pls 2.8-5); no '
                                 'secondary reference. The direct C function takes `n_components`, '
                                 'the `shrink` array, `n_segments` and the `seed` of the CV '
                                 'segments. The native result is proven against the primary '
                                 'reference with its recorded random draws injected through the '
                                 '`draws` fit input: the selected variables and the exposed '
                                 'criteria agree within atol 1e-12 + rtol 1e-10 ([selector '
                                 'published '
                                 'references](../parity/selector_published_references.md)).',
               'paper': 'Sæbø, S., Almøy, T., Aarøe, J. & Aastveit, A. H. (2008). *ST-PLS: a '
                        'multi-directional nearest shrunken centroid type classifier via PLS*. '
                        'Journal of Chemometrics 22(1), 54–62. Verified primary link: '
                        '[https://doi.org/10.1002/cem.1101](https://doi.org/10.1002/cem.1101).',
               'principle': 'For each shrinkage s of the `shrink` grid and each component, the '
                            "loading weight w = X'u / max |X'u| of the centred, deflated X is "
                            'soft-thresholded (|w_j| < s gives 0, otherwise sign(w_j)(|w_j| − s)) '
                            'and normalised; t = X w and the deflation follow PLS. Several '
                            'responses iterate u from the response of largest sum of squares until '
                            'the scores converge. `n_segments` random CV segments give the PRESS '
                            'of every (components, shrinkage) pair; the pair of least PRESS summed '
                            'over responses is refitted on all rows, and the variables with a '
                            'nonzero coefficient for some response are selected.',
               'title': 'ST-PLS — Soft-threshold PLS'},
 'stability_select': {'implementation': '`cpp/src/core/stability_selection.cpp`, the Monte Carlo '
                                        'loop of libPLS 1.95 `mcuvepls`; `top_k` is required. '
                                        'Primary reference: libPLS 1.95 `mcuvepls`, run in GNU '
                                        'Octave. Secondary references: R plsVarSel `mcuve_pls`, '
                                        "known-divergence (Centner's UVE with artificial noise "
                                        'variables), and the former R pls fold restatement, '
                                        'known-divergence. The native result is proven against '
                                        'the primary reference with its recorded random draws '
                                        'injected through the `draws` fit input: the reliability '
                                        'index, coefficient means and standard deviations, the '
                                        'signed ranking and the selected variables agree within '
                                        'atol 1e-12 + rtol 1e-10 ([selector published '
                                        'references](../parity/selector_published_references.md)).',
                      'limitations': 'The paper eliminates low-stability variables, but no '
                                     'published package implements its cutoff: libPLS returns a '
                                     'ranking only, so the native method keeps a declared '
                                     '`top_k` of the largest |mean/sd| rather than a threshold. '
                                     'One response only. The Monte Carlo subsets are drawn from '
                                     'the training rows, so the selector must be refitted inside '
                                     'each outer validation fold.',
                      'paper': 'Cai, W., Li, Y. & Shao, X. (2008). *A variable selection method '
                               'based on uninformative variable elimination for multivariate '
                               'calibration of near-infrared spectra*. Chemometrics and '
                               'Intelligent Laboratory Systems 90(2), 188–194. Verified primary '
                               'link: '
                               '[https://doi.org/10.1016/j.chemolab.2007.10.001](https://doi.org/10.1016/j.chemolab.2007.10.001).',
                      'principle': 'Each of `n_runs` Monte Carlo runs draws a random permutation '
                                   'of the m rows and keeps the first floor(m * `ratio`) as a '
                                   'calibration subset. A PLS model with min(m, p, '
                                   '`n_components`) components is fitted on it after centering '
                                   'or autoscaling, and its regression coefficients on the '
                                   'pretreated scale are stored. The reliability index of '
                                   'variable j is the mean of its coefficients divided by their '
                                   'sample standard deviation; the `top_k` variables of largest '
                                   '|reliability index| are selected, and the libPLS ranking by '
                                   'decreasing signed index is returned as `sorted_variables`.',
                      'use_cases': 'Ranking wavelengths by the stability of their PLS coefficient '
                                   'over Monte Carlo calibration subsets (MC-UVE) and keeping a '
                                   'fixed number of them.'},
 't2_select': {'implementation': 'This is not the F control-limit plus top-k procedure formerly '
                                 'documented. Beta-quantile parameter validity and the fallback '
                                 'selected count depend on p and a; alpha selection and its CV '
                                 'must be performed inside an outer validation loop to avoid '
                                 'selection leakage.',
               'principle': 'The routine derives a variable statistic from PLS weight '
                            'contributions and compares it with a cutoff based on a Beta quantile '
                            '$B_{1-\\alpha}(a/2,(p-a-1)/2)$ and factor $(p-1)^2/p$. Variables '
                            'above the cutoff are selected; the highest statistics fill any '
                            '`min_selected` shortfall. It repeats this process for each supplied '
                            'alpha, evaluates a PLS cross-validation fit for every resulting '
                            'subset, and reports both `selected_indices_best_error` (smallest CV '
                            'RMSE) and `selected_indices_min_set` (fewest variables, then CV-RMSE '
                            'tie-break).'},
 'uve_select': {'implementation': '`cpp/src/core/uve_selection.cpp`; the noise amplitude is the '
                                  'declared parameter `noise_scale` (after `noise_features` in the '
                                  'direct C function). Primary reference: the paper-derived '
                                  'shared-draw UVE of the published-reference harness '
                                  '(`run_uve_paper`). Secondary reference: R plsVarSel '
                                  '`mcuve_pls`, known-divergence (Monte Carlo resampling and '
                                  'unit-amplitude noise); the opt-in `N4M_RNG_MT_R` path still '
                                  'reproduces it and is checked by the ctest `test_uve_r_exact`. '
                                  'The selector role completes a short selection to `min_features` '
                                  'with the most stable real variables (unchanged). The native '
                                  'result is proven against the primary reference with its '
                                  'recorded random draws injected through the `draws` fit input: '
                                  'the selected variables and the exposed criteria agree within '
                                  'atol 1e-12 + rtol 1e-10 ([selector published '
                                  'references](../parity/selector_published_references.md)).',
                'paper': 'Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, '
                         'B. M. & Sterna, C. (1996). *Elimination of uninformative variables for '
                         'multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. '
                         'Verified primary link: '
                         '[https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).',
                'principle': 'X is augmented with `noise_features` artificial variables (0 means '
                             'as many as X has columns) drawn as `noise_scale` · U(0, 1), without '
                             'standardization; the default `noise_scale` 1e-10 follows Centner et '
                             'al., so the artificial variables do not change the PLS model while '
                             'their coefficient stability, which is scale invariant, stays '
                             'defined. PLS is fitted on [X, noise] on every training fold '
                             "(leave-one-out when the role's `cv` is 0, the jackknife of the "
                             'paper). The stability of variable j is mean(b_j) / sd(b_j) over the '
                             'fits; a real variable is kept when its |stability| exceeds the '
                             'largest |stability| of the artificial variables.'},
 'variable_select_coef': {'paper': 'Martens, H. & Næs, T. (1989). *Multivariate Calibration*, §5. '
                                   '— the simplest ranking baseline. Verified primary catalogue: '
                                   '[https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282](https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282).'},
 'variable_select_sr': {
     'principle': 'Rajalahti target projection projects centred X onto the score from the '
                  'normalized regression coefficient vector. Each variable is ranked by its '
                  'explained energy divided by its residual energy in that projection.',
     'paper': 'Rajalahti, T., Arneberg, R., Berven, F. S., Myhr, K.-M., Ulvik, '
                                 'R. J. & Kvalheim, O. M. (2009). *Biomarker discovery in mass '
                                 'spectral profiles by means of selectivity ratio plot*. '
                                 'Chemometrics and Intelligent Laboratory Systems 95(1), 35–48. '
                                 'Verified primary link: '
                                 '[https://doi.org/10.1016/j.chemolab.2008.08.004](https://doi.org/10.1016/j.chemolab.2008.08.004).'},
 'variable_select_vip': {
     'principle': 'Wold VIP weights the squared, normalized NIPALS loading weights by the '
                  'response energy explained by each component. SIMPLS uses its projection '
                  'weights orthonormalized in component order for the same calculation.',
     'paper': 'Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: '
                                  'a basic tool of chemometrics*. Chemometrics and Intelligent '
                                  'Laboratory Systems 58(2), 109–130. Verified primary link: '
                                  '[https://doi.org/10.1016/S0169-7439(01)00155-1](https://doi.org/10.1016/S0169-7439(01)00155-1).'},
 'vissa_select': {'implementation': "`cpp/src/core/vissa_selection.cpp`, a port of the authors' "
                                    'MATLAB code of 3 April 2014 that the paper links (`vissa.m`, '
                                    '`vissa_round.m`, `plscvfold.m`). Primary reference: that code '
                                    '(SourceForge `multivariate-analysis`, VISSA.rar), run in GNU '
                                    'Octave; it is not redistributed, and the harness reads it '
                                    'from the `N4M_SELECTOR_REFERENCES` directory, pinned by SHA-256. The later '
                                    'File Exchange version (BSD-2, August 2014) is a different '
                                    'procedure and is not ported. Secondary reference: auswahl '
                                    'VISSA, known-divergence (fixed `n_features_to_select`, '
                                    'scikit-learn PLS without component optimisation, '
                                    'integer-truncated frequencies). The native result is proven '
                                    'against the primary reference with its recorded random draws '
                                    'injected through the `draws` fit input: the selected '
                                    'variables and the exposed criteria agree within atol 1e-12 + '
                                    'rtol 1e-10 ([selector published '
                                    'references](../parity/selector_published_references.md)).',
                  'paper': 'Deng, B.-C., Yun, Y.-H., Liang, Y.-Z. & Yi, L.-Z. (2014). *A novel '
                           'variable selection approach that iteratively optimizes variable space '
                           'using weighted binary matrix sampling*. Analyst 139(19), 4836–4845. '
                           'Verified primary link: '
                           '[https://doi.org/10.1039/C4AN00730A](https://doi.org/10.1039/C4AN00730A).',
                  'principle': 'Each step draws `n_submodels` sub-models (5000) by weighted binary '
                               'matrix sampling: variable j enters a sub-model with its current '
                               'weight. Every sub-model is scored by its minimum RMSECV over 1 to '
                               '`n_components` components (`n_folds` folds, centred or autoscaled '
                               'data); the new weight of a variable is its frequency in the best '
                               '`ratio` (5 %) of the sub-models. A step is kept only while it '
                               'lowers the mean RMSECV of the best sub-models. Outer rounds repeat '
                               'these inner shrinking steps on the variables of weight 1 and stop '
                               'at the first round that does not improve the RMSECV; the selection '
                               'is the last improving variable space.'},
 'weighted_pls': {'implementation': 'The centring and scaling flags control weighted preprocessing '
                                    'of X and Y. The fit multiplies the preprocessed rows by the '
                                    'square roots of their weights and fits PLS without re-centring. '
                                    'It exports a replayable affine coefficient matrix in the original '
                                    'coordinates.',
                  'paper': 'Martens, H. & Næs, T. (1989). *Multivariate Calibration*. Wiley. §4.5 '
                           "'Weighted regression for non-i.i.d. errors'. Verified primary "
                           'catalogue: '
                           '[https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282](https://search.worldcat.org/title/Multivariate-calibration/oclc/19847282).',
                  'principle': 'Weighted PLS applies nonnegative row weights when estimating '
                               "centres and the latent regression. This changes each observation's "
                               'contribution while retaining one global linear coefficient '
                               'matrix.'},
 'wvc_select': {'implementation': '`cpp/src/core/wvc_selection.cpp` implements the PLS1 '
                                  'weight/score/loading loop and its cumulative WVC formula. Treat '
                                  'the ranking as an implementation-specific component '
                                  'contribution; the threshold selector is a separate method with '
                                  'its own cutoff rule.',
                'paper': 'Andries, J. P. M. & Vander Heyden, Y. (2011). *Improved variable '
                         'reduction in partial least squares modelling based on '
                         'predictive-property-ranked variables and adaptation of partial least '
                         'squares complexity*. Analytica Chimica Acta 705(1–2), 292–305. Verified '
                         'primary link: '
                         '[https://doi.org/10.1016/j.aca.2011.06.037](https://doi.org/10.1016/j.aca.2011.06.037).',
                'principle': 'The code runs sequential PLS1/NIPALS: for each component it '
                             'normalizes $w=X^\\top y$, forms $t=Xw$, estimates loadings, and '
                             'accumulates score/residual energy terms. For feature $j$, WVC is '
                             '$\\sqrt{p\\sum_a ee_a w_{ja}^2 ss_a / \\sum_a ee_a ss_a}$, '
                             'optionally normalized before returning the `top_k` scores. No '
                             'singular-value decomposition or cross-validation occurs in this '
                             'selector.'},
 'wvc_threshold_select': {'implementation': 'The routine does not compare two thresholding rules '
                                            'by cross-validation. Any predictive validation of the '
                                            'chosen cutoff must be performed by the caller.',
                          'principle': 'After WVC scores are computed, the implementation uses one '
                                       'cutoff: the larger of `score_threshold` and '
                                       '`threshold_factor` times the mean score. Variables meeting '
                                       'it are retained, with the largest scores added if fewer '
                                       'than `min_selected` survive.'}}

_FIELDS = (
    "title",
    "paper",
    "principle",
    "use_cases",
    "limitations",
    "implementation",
    "provenance",
)

def _build_content() -> dict[str, dict[str, str]]:
    if set(_ANNOTATIONS) != set(_LEGACY):
        missing = sorted(set(_LEGACY) - set(_ANNOTATIONS))
        extra = sorted(set(_ANNOTATIONS) - set(_LEGACY))
        raise RuntimeError(
            f"scientific legacy key mismatch: missing={missing}, extra={extra}"
        )

    content: dict[str, dict[str, str]] = {}
    for stem, historical in _LEGACY.items():
        use_cases, limitations, provenance = _ANNOTATIONS[stem]
        entry = {
            "title": str(historical.get("title") or stem.replace("_", " ").title()),
            "paper": str(
                historical.get("paper") or "No single canonical paper identified."
            ),
            "principle": str(
                historical.get("principle")
                or "See the verified implementation provenance."
            ),
            "use_cases": use_cases,
            "limitations": limitations,
            "implementation": str(
                historical.get("implementation")
                or "See the verified implementation provenance."
            ),
            "provenance": provenance,
        }
        # One explicit key per method; no duplicate dictionary literals or
        # post-merge layers can silently discard a scientific correction.
        for field, value in _OVERRIDES.get(stem, {}).items():
            entry[field] = value
        if tuple(entry) != _FIELDS or any(
            not value.strip() for value in entry.values()
        ):
            raise RuntimeError(f"invalid scientific legacy record: {stem}")
        content[stem] = entry
    return content


SCIENTIFIC_CONTENT = _build_content()

REGISTRY_NOTES = {
    "continuum_regression": (
        "The role and direct bindings fit the Stone-Brooks (1990) continuum (alpha = 0 OLS, 0.5 PLS, towards 1 PCR) as JICO::continuum does. "
        "The historical C symbol with tau returns N4M_ERR_UNSUPPORTED. Use n4m_estimators_continuum_regression_fit_v2 with alpha."
    ),
    "group_sparse_pls": (
        "The role and direct bindings fit the gPLS of Liquet et al. (2016), as R sgPLS::gPLS: whole groups are selected inside every latent weight. "
        "The historical C symbol with group_lambda returns N4M_ERR_UNSUPPORTED. Use n4m_estimators_group_sparse_pls_fit_v2 with keep_groups."
    ),
    "lw_pls": (
        "The Gaussian-weighted mode is compared with R `lwpls::lwpls_fit` 0.3.0 (Kim et al. 2011); "
        "the nearest-neighbour mode (`mode = knn`) has no independent reference."
    ),
    "n_pls": (
        "`npls` and `npred` from the authors’ [N-way Toolbox 3.5](https://ucphchemometrics.com/nway/) (GPL), "
        "executed in GNU Octave 10.3.0, are the independent reference for one response. "
        "The NumPy calculation listed under registry parity references is an analytical control."
    ),
    "o2pls": (
        "`OmicsPLS::o2m` (OmicsPLS 2.1.0, R 4.3.3) is the independent qualification reference for the joint-SVD "
        "prediction profile in both execution modes. The NumPy calculation listed under registry parity references "
        "serves as an analytical control."
    ),
    "pls_cox": (
        "The independent reference is R `plsRcox::coxplsDR` 1.8.2 (deviance-residual PLS-Cox, Breslow ties). "
        "Strictly separated risk sets return `N4M_ERR_CONVERGENCE_FAILED`."
    ),
    "pls_monitoring": (
        "R `mdatools::pls` 0.15.0 is compared on centred data (statistics, empirical limits and alarms). "
        "Its stock moment-based limits and its uncentred T² are other definitions."
    ),
    "sparse_pls_da": (
        "The native follows the sparse PLS of `spls::splsda` (`select = 'simpls'`) on the dummy-coded classes and takes the class with the largest decision score. "
        "R `spls::splsda` by default fits an LDA classifier on the sparse scores; `spls::spls` defaults to `select = 'pls2'`. "
        "[R spls manual](https://cran.r-project.org/web/packages/spls/refman/spls.html#splsda)"
    ),
}

# Compatibility name for the integration branch while the generator migrates
# from overlays to uniform seven-field content modules.
SCIENTIFIC_OVERLAY = SCIENTIFIC_CONTENT
