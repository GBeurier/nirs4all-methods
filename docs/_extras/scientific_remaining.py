"""Curated scientific documentation for preprocessing and ABI-2 utility pages.

This module deliberately contains no generic fallback.  Every key names one
generated documentation page and records the behaviour of the implementation
currently shipped by nirs4all-methods.
"""

from __future__ import annotations

_REPO = "https://github.com/GBeurier/nirs4all-methods/blob/main/"


def _entry(
    title: str,
    paper: str,
    principle: str,
    use_cases: str,
    limitations: str,
    implementation: str,
    provenance: str,
) -> dict[str, str]:
    return {
        "title": title,
        "paper": paper,
        "principle": principle,
        "use_cases": use_cases,
        "limitations": limitations,
        "implementation": implementation,
        "provenance": provenance,
    }


SCIENTIFIC_CONTENT: dict[str, dict[str, str]] = {
    "models_specialized_exponential_pls": _entry(
        "Recursive exponentially weighted partial least squares",
        "Dayal and MacGregor (1997). Recursive exponentially weighted PLS and its applications "
        "to adaptive control and prediction. [DOI](https://doi.org/10.1016/S0959-1524(97)80001-7).",
        "Discount the previous centered predictor and predictor-response cross-products before "
        "adding the new row. Extract the final regression from those moments by improved kernel PLS.",
        "Adapt a calibration to gradual process drift when observations arrive in chronological order.",
        "Every fit begins a new stream. The final predictor retains no continuation state. A factor "
        "near zero can leave too few informative rows for the requested rank.",
        "Each update uses a rank-one correction to the discounted cross-products. The independent "
        "weighted IKPLS comparison reconstructs every row weight explicitly.",
        _REPO + "cpp/src/core/model.cpp; " + _REPO + "cpp/include/n4m/estimator.h",
    ),
    "models_specialized_koopman_pls": _entry(
        "PLS regression with extended dynamic mode decomposition of its scores",
        "PLS: Wold et al. (2001). PLS-regression: a basic tool of chemometrics. "
        "[DOI](https://doi.org/10.1016/S0169-7439(01)00155-1). "
        "Dynamics: Williams et al. (2015). A data-driven approximation of the Koopman operator: extending "
        "dynamic mode decomposition. [DOI](https://doi.org/10.1007/s00332-015-9258-5). "
        "Random features: Rahimi and Recht (2007). Random features for large-scale kernel machines. "
        "[Publication](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines). "
        "No publication describes the whole under the name Koopman PLS.",
        "Fit PLS on a feature map, then the linear matrix that moves its scores by one time step.",
        "Forecast a response from a spectrum, or describe the evolution of the scores of a process.",
        "Without a forecast, the identity map gives the predictions of PLS regression and the Gaussian map "
        "approximates kernel PLS. The time step must be constant. Random validation folds break the pairs.",
        "Pairs come from the series and the time of the rows. Without a time, the rows of a series count as "
        "consecutive. The reference composes scikit-learn 1.9.1 and PyDMD 2025.8.1.",
        _REPO + "cpp/src/core/koopman_pls.cpp; "
        + _REPO + "parity/koopman_pls_reference.py",
    ),
    "models_pls_kopls": _entry(
        "Kernel orthogonal projections to latent structures",
        "Rantalainen et al. (2007). Kernel-based orthogonal projections to latent structures. "
        "[DOI](https://doi.org/10.1002/cem.1071).",
        "Extract predictive scores from the response covariance in the centered kernel and "
        "project orthogonal scores out before the final least-squares regression.",
        "Separate predictive and orthogonal variation when predictors have nonlinear structure.",
        "The training Gram matrix needs quadratic space. Fitted models retain the training predictors. "
        "Unresolved directions cause a numerical refusal.",
        "The native implementation tracks each score as a dual vector and saves the combined "
        "regression map. A query only needs its kernel row against training predictors.",
        _REPO + "cpp/src/core/kernel_pls.cpp; " + _REPO + "cpp/include/n4m/estimator.h",
    ),
    "models_local_local_ridge": _entry(
        "Local Ridge with kernel neighborhoods",
        "Beurier et al. (2026). [Operator-adaptive PLS and Ridge, supplements S7 and S11]"
        "(https://arxiv.org/abs/2605.13587).",
        "Select the training rows nearest to each query in kernel distance, solve ridge on the "
        "corresponding training submatrix and optionally blend with global ridge. The largest "
        "inner products with the query do not identify the nearest rows.",
        "Compare locality on training-only partitions. The published local ablation can perform "
        "worse than global ridge. Keep an independent evaluation set.",
        "Fix the training representation before querying. A distance tie favors the earlier training row.",
        "A fixed candidate returns predictions and the effective neighbor count. The caller owns "
        "fold identities, branch training and selection across candidates.",
        _REPO + "cpp/src/core/aom_superblock.cpp; " + _REPO + "cpp/include/n4m/estimator.h",
    ),
    "models_pls_dynamic_pls": _entry(
        "Dynamic-inner partial least squares",
        "Dong and Qin (2015). Dynamic-Inner Partial Least Squares for Dynamic Data Modeling. "
        "[Table 1](https://skoge.folk.ntnu.no/prost/proceedings/adchem2015/media/papers/0234.pdf).",
        "Learn one predictor direction and lag weights jointly, then regress each response score "
        "on the current and preceding predictor scores. Deflate the aligned response rows only.",
        "Use for equally spaced time series with delayed effects. Preserve chronological order.",
        "One independent sequence per input block. The first lags query observations supply history "
        "and have no prediction. No past responses are used as predictors.",
        "The compact SVD solves the inner regression. The procedure returns coefficients in "
        "current-to-past order, an intercept, held-out predictions and zero-based row indices.",
        _REPO + "cpp/src/core/model.cpp; " + _REPO + "cpp/include/n4m/estimator.h",
    ),
    "models_classification_pls_da": _entry(
        "Partial least squares discriminant analysis",
        "Barker, M. and Rayens, W. (2003). Partial least squares for discrimination. "
        "[DOI](https://doi.org/10.1002/cem.785).",
        "Fit regression on one indicator per class and predict the class with the highest response.",
        "Supervised classification of collinear spectra. Select the rank using validation rows.",
        "Scores can exceed the unit interval. Class imbalance affects the indicator variances.",
        "The classifier learns its sorted class list and NIPALS calibration from the training fold. "
        "The binary reference uses ropls 1.34.0 with one component and unit-variance scaling.",
        _REPO + "cpp/src/core/estimator/classifier_adapters.cpp; "
        + _REPO + "cpp/include/n4m/estimator.h",
    ),
    "aom_pop_aom_ridge_classifier": _entry(
        "AOM-Ridge classifier",
        "Beurier, G. et al. (2026). Reframing preprocessing selection as model-internal calibration in "
        "near-infrared spectroscopy. [arXiv](https://arxiv.org/abs/2605.13587). "
        "Ridge: Hoerl, A. and Kennard, R. (1970). [DOI](https://doi.org/10.1080/00401706.1970.10488634). "
        "Held-out outputs for the logistic head: Platt, J. (1999). Probabilistic outputs for support vector "
        "machines and comparisons to regularized likelihood methods.",
        "Fit one ridge on the scaled outputs of all strict-linear operators for balanced class columns, then "
        "a class-weighted logistic regression on the standardized held-out ridge outputs.",
        "Classification of spectra when no single preprocessing is expected to be enough.",
        "The selection needs an outer assessment. Every class needs rows in two folds at least, and few rows "
        "for each class give a weak head.",
        "The state is one affine model from the spectra to the log odds. The reference enumerates every "
        "penalty and fold with NumPy and scikit-learn 1.9.1.",
        _REPO + "cpp/src/core/estimator/classifier_adapters.cpp; "
        + _REPO + "cpp/src/core/aom_superblock.cpp; "
        + _REPO + "parity/aom_ridge_classifier_reference.py",
    ),
    "aom_pop_aom_pls_da": _entry(
        "AOM-PLS discriminant analysis",
        "Beurier, G. et al. (2026). Reframing preprocessing selection as model-internal calibration in "
        "near-infrared spectroscopy. [arXiv](https://arxiv.org/abs/2605.13587). The paper reports the "
        "method but does not define its encoding, its selection criterion or its logistic head. "
        "PLS-DA: Barker, M. and Rayens, W. (2003). [DOI](https://doi.org/10.1002/cem.785).",
        "Choose strict-linear operators and the PLS component count by the fold error on balanced class "
        "columns, then fit a class-weighted logistic regression on the standardized scores.",
        "Classification of spectra when the best preprocessing is not known.",
        "The selection needs an outer assessment. Large classes keep more weight in the PLS directions.",
        "The state is one affine model from the spectra to the log odds. The reference enumerates every "
        "operator, component count and fold with NumPy, R pls 2.8.5 and scikit-learn 1.9.1.",
        _REPO + "cpp/src/core/estimator/classifier_adapters.cpp; "
        + _REPO + "cpp/src/core/aom_selection.cpp; "
        + _REPO + "parity/aom_pls_da_reference.py",
    ),
    "models_classification_opls_da": _entry(
        "Orthogonal partial least squares discriminant analysis",
        "Bylesjö et al. (2006). OPLS discriminant analysis. "
        "[DOI](https://doi.org/10.1002/cem.1006).",
        "Filter variation orthogonal to the leading predictive direction before regressing class indicators.",
        "Separate within-class variation from a predictive spectral direction in binary classification.",
        "For multiple classes the filter is relative to the leading direction. Scores are unbounded. "
        "The ropls reference covers one predictive and one orthogonal component on binary labels.",
        "The fitted rotations project new spectra without new labels. The class with the largest "
        "response wins, with ties resolved in ascending class order.",
        _REPO + "cpp/src/core/estimator/classifier_adapters.cpp; "
        + _REPO + "cpp/include/n4m/estimator.h",
    ),
    "models_ensembles_componentwise_boosting": _entry(
        "Componentwise L2 boosting",
        "Bühlmann, P. & Yu, B. (2003). Boosting with the L2 loss: regression and "
        "classification. Journal of the American Statistical Association 98(462), 324–339. "
        "[DOI](https://doi.org/10.1198/016214503000125).",
        "Choose the single linear base learner that reduces the squared training residual most. "
        "Add a shrunken coefficient and continue on the updated residual.",
        "Fitting an interpretable linear calibration that uses a small fraction of a spectral grid.",
        "Early stopping and shrinkage govern complexity. Correlated wavelengths can exchange ranks "
        "between training splits, even when held-out predictions are stable.",
        "The generic regressor retains a fitted affine predictor. The mboost profile follows "
        "the Gaussian matrix API's single-constant-column handling and its norm floor.",
        _REPO + "cpp/src/core/componentwise_boosting.cpp",
    ),
    "selection_enpls_fs": _entry(
        "Ensemble PLS feature importance",
        "Cao, D.-S., Liang, Y.-Z., Xu, Q.-S., Yun, Y.-F. & Li, H.-D. (2011). "
        "*Toward better QSAR/QSPR modeling: simultaneous outlier detection and variable selection "
        "using distribution of model features*. Journal of Computer-Aided Molecular Design "
        "25(1), 67–80. [DOI](https://doi.org/10.1007/s10822-010-9401-1).\n\n"
        "Xiao, N., Cao, D.-S., Li, M.-Z. & Xu, Q.-S. (2025). "
        "*enpls: Ensemble Partial Least Squares Regression*, 6.1.1. "
        "[Package DOI](https://doi.org/10.32614/CRAN.package.enpls).",
        "Fit a sequence of PLS1 models on resampled rows. Autoscale each replicate's predictors "
        "with its sample standard deviations. Choose the component count by adjusted CV RMSEP "
        "over positive component counts. The adjusted MSEP adds the full-fit training MSE to "
        "PRESS/n and subtracts the fold-size-weighted all-row MSE of the fold fits. Score feature "
        "j as |mean(b_j)|/sd(b_j), with sample SD over the resampled coefficients. The coefficient "
        "matrix is on the replicate-standardized predictor scale.",
        "Rank bands or descriptors by the magnitude and persistence of their PLS coefficients "
        "under row resampling. Choose top_k on training data before evaluating a new calibration.",
        "One numeric response. Constant columns in a replicate prevent scaling. Correlated bands "
        "can exchange importance. The serial enpls 6.1.1 enpls.fs implementation is primary. "
        "Bootstrap and Monte Carlo comparisons cover ordered selection, tuned components, "
        "coefficients and importance. The package returns scores in input order and ranks them "
        "for display.",
        "Python uses `n4m.roles.method_class('selection.enpls_fs')(top_k=...)` and "
        "R uses `n4m::n4m_constructor('selection.enpls_fs')(top_k=...)`. Both use the "
        "generic selector fit and transform declared in "
        "[estimator.h](../abi/estimator_roles.md) (`cpp/include/n4m/estimator.h`). "
        "Set max_components=0 for the CV rank limit, "
        "cv_folds=5 and n_runs=500 by default. resampling='mc' uses ratio=0.8 by default "
        "and rounds ties to even, while resampling='boot' samples n rows with replacement. "
        "seed drives the native stream. Optional draws contain all row samples, then all CV "
        "permutations, with zero-based positions.",
        _REPO + "cpp/src/core/enpls_selection.cpp",
    ),
    "selection_swpa_pls": _entry(
        "Subwindow permutation analysis with PLS",
        "Li, H.-D., Zeng, M.-M., Tan, B.-B., Liang, Y.-Z., Xu, Q.-S. & Cao, D.-S. "
        "(2010). *Recipe for revealing informative metabolites based on model population analysis*. "
        "Metabolomics 6(3), 353–361. [DOI](https://doi.org/10.1007/s11306-010-0213-z).",
        "Sample calibration rows and a feature subwindow independently in each replicate. "
        "Tune PLS by calibration LOO PRESS, then predict the complementary rows. For each "
        "sampled feature, shuffle its validation values and record the changed error. "
        "The Li regression profile uses validation RMSE and a two-sided Mann–Whitney rank-sum "
        "test with tie and continuity corrections. A selected feature has a positive mean "
        "error increase and a p-value below alpha.",
        "Identify predictors whose perturbation repeatedly worsens predictions across sampled "
        "combinations of bands. Run selection inside training folds.",
        "One numeric response. The paper demonstrates classification with PLS-LDA. "
        "The native regression default applies the same screening idea with PLS1 and RMSE. "
        "plsVarSel 0.10.0 spa_pls is the primary regression reference, with known divergences "
        "from the Li profile. The authors' libPLS 1.95 spa.m uses PLS-LDA classification "
        "and is a known-divergence secondary. Features absent from all draws have no evidence.",
        "Python uses `n4m.roles.method_class('selection.swpa_pls')(...)` and R uses "
        "`n4m::n4m_constructor('selection.swpa_pls')(...)`. The generic fit and transform use "
        "`cpp/include/n4m/estimator.h`. n_components caps latent variables, "
        "n_runs sets the replicate count, ratio sets the calibration share, window_size sets "
        "the number of predictors (0 means min(10, p)), alpha sets the strict cutoff and seed "
        "controls the native stream. preset='plsvarsel' uses paired signed ranks. "
        "permutation_rule=cumulative_prefixes additionally replays the package's tail, loss aggregation, "
        "unvisited p-value and fallback decisions. Each draw group contains row and feature "
        "permutations followed by one validation-row permutation per sampled column.",
        _REPO + "cpp/src/core/swpa_selection.cpp",
    ),
    "mb_pls_standardized_simpls": {
        "title": "Multi-block PLS with standardized SIMPLS",
        "paper": "Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of "
        "multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), "
        "301–321, https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S. "
        "The paper shows that multiblock PLS results can be computed from standard PLS on the "
        "concatenated blocks when the same variable scalings are applied; the block scaling "
        "and the SIMPLS solver (de Jong (1993), *SIMPLS: an alternative approach to partial "
        "least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), "
        "251–263, https://doi.org/10.1016/0169-7439(93)85002-X) are choices of this profile.\n\n"
        "Reference implementations: R `multiblock::mbpls` 0.8.10, Liland (2025), *multiblock: "
        "Multiblock Data Fusion in Statistics and Machine Learning*, R package version 0.8.10, "
        "https://CRAN.R-project.org/package=multiblock, which supports Smilde, Næs & Liland, "
        "*Multiblock Data Fusion in Statistics and Machine Learning*, Wiley, "
        "https://doi.org/10.1002/9781119600978; Python `mbpls` 1.0.3, Baum & Vermue (2019), "
        "*Multiblock PLS: Block dependent prediction modeling for Python*, Journal of Open "
        "Source Software 4(34), 1190, https://doi.org/10.21105/joss.01190; R `ade4::mbpls` "
        "1.7.24, Bougeard & Dray (2018), *Supervised Multiblock Analysis in R with the ade4 "
        "Package*, Journal of Statistical Software 86(1), https://doi.org/10.18637/jss.v086.i01; "
        "R `MBAnalysis::MBPLS` 2.1.1, Mahieu, Tchandao Mangamana, Vigneau & Cariou (2025), "
        "*MBAnalysis: Multiblock Exploratory and Predictive Data Analysis*, R package version "
        "2.1.1, https://CRAN.R-project.org/package=MBAnalysis.",
        "principle": "On the calibration rows, center each predictor column and divide it by its "
        "sample standard deviation (a constant column keeps scale one), divide each block by the "
        "square root of its column count, concatenate the blocks, center the responses (they are "
        "not scaled) and fit SIMPLS on the concatenation. Super scores, X weights and "
        "regression coefficients are then those of the single-block PLS; block weights and block "
        "scores are by-products that this profile does not return. The model is stored as an "
        "affine predictor in the original feature coordinates, and the same calibration "
        "transformation applies to every prediction batch.",
        "use_cases": "Joint calibration with blocks of different widths and units, such as spectral "
        "ranges or different instruments. Use fixed, explicitly declared feature order and block widths.",
        "limitations": "Preserve the block partition and calibration fit scope; the block sizes "
        "must sum to the number of columns. The component count depends on calibration rank. A "
        "match with this profile does not establish equivalence to other MB-PLS weighting or "
        "deflation rules.\n\n"
        "The default fits SIMPLS. With several responses, MBAnalysis 2.1.1 uses NIPALS-style "
        "deflation, which can change predictions from the second component onward. "
        "The `mbanalysis_2_1_1` preset reproduces this reference variant with the same "
        "calibration scaling. The held-out check measures both fits.",
        "implementation": "The generic `models.multiblock.mb_pls_standardized_simpls` role "
        "(Python `n4m.roles.MBPLSStandardizedSIMPLS`, parameter `n_components`, default 2) uses "
        "`n4m_estimators_mb_pls_fit` with predictor standardization and the SIMPLS solver; the "
        "block widths are an input of the fit. It stores an affine predictor in the original "
        "feature coordinates (coefficients and intercept), in `cpp/src/core/mb_pls.cpp`; the "
        "unscaled sibling `models.multiblock.mb_pls` shares the code with `scale_x` off.",
        "provenance": "https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S; "
        "https://doi.org/10.1016/0169-7439(93)85002-X; " + _REPO + "cpp/src/core/mb_pls.cpp",
    },
    "models_pls_kernel_rosipal_trejo": _entry(
        "Rosipal–Trejo kernel PLS",
        "Roman Rosipal and Leonard J. Trejo (2001), *Kernel Partial Least Squares Regression in "
        "Reproducing Kernel Hilbert Space*, Journal of Machine Learning Research 2, 97–123. "
        "https://www.jmlr.org/papers/v2/rosipal01a.html.",
        "Center the training Gram matrix and targets. Extract a unit score t from the current "
        "kernel and the iterated response score, deflate the kernel on both sides by I − ttᵀ, "
        "and deflate the targets on the left. Predict with the training-centered cross-Gram "
        "matrix, the fitted dual coefficients and the training response mean.",
        "Nonlinear one- or multi-target calibration with linear, RBF or polynomial kernels.",
        "Fit stores a dense Gram matrix and prediction needs the retained training rows. "
        "Rank exhaustion can reduce the effective component count. The profile uses equal "
        "observation weights and an explicit convergence failure after 500 updates.",
        "The generic regressor `models.pls.kernel_rosipal_trejo` is exposed in Python as "
        "`KernelRosipalTrejo` and R as `n4m_kernel_rosipal_trejo`. "
        "Primary `rchemo::kplsr` 0.1.4 with uniform weights, tol=1e-13 and maxit=500 "
        "agreed on all six held-out cells within atol 1e-12 + rtol 1e-10 "
        "(largest absolute difference 1.44e-13). The dense bigPLSR 0.7.2 `rkhs` fit "
        "keeps the centered Gram fixed. Use `deflation='response_only'` for that "
        "implementation. It also passes all six held-out cells within the same budget.",
        "https://www.jmlr.org/papers/v2/rosipal01a.html; "
        "https://search.r-project.org/CRAN/refmans/rchemo/html/kplsr.html; "
        + _REPO + "cpp/src/core/kernel_pls.cpp",
    ),
    "preprocessing_scaling_block_rms": _entry(
        "Train-fitted block RMS scaling",
        "No single canonical paper is asserted for this elementary block scaling rule. "
        "The exact normalization, finite-input boundary and retained-scalar state are "
        "specified by the native source and catalog declaration linked below; no "
        "external-reference parity is claimed.",
        "For a source block X with n training rows, fit one scalar "
        "s=sqrt(sum_ij X_ij^2/n), without implicit centering, and transform new rows "
        "as X/s. An all-zero training block retains s=1. The native implementation "
        "uses a scaled sum of squares to avoid forming overflowing X_ij^2. With "
        "population-standardized columns, s=sqrt(p), so the block multiplier is "
        "1/sqrt(p), where p is the block width.",
        "Balancing source magnitudes before early feature fusion or a multiblock "
        "model when a single training-fitted scale per source is intended. Apply "
        "it after explicitly chosen source preprocessing and inside each training "
        "scope; holdout rows never contribute to the fitted scalar.",
        "No centering, featurewise scaling or imputation occurs. Input values must "
        "be finite, and an unrepresentable fitted scale or transformed value is "
        "refused. This is not per-sample L2 normalization. A downstream model's "
        "per-column autoscaling or internal branch normalization can absorb the "
        "source scalar, so it must not be presented as an effective intervention "
        "when that downstream normalization cancels it. The shared role fixture "
        "predates this addition; registration is not a cross-binding parity claim.",
        "The native preprocessing.scaling.block_rms transformer uses "
        "cpp/src/core/estimator/block_rms_adapter.cpp through the generic "
        "n4m_estimator_* lifecycle. Python and JS expose BlockRms and R exposes "
        "n4m_block_rms through generated thin role bindings. The BRS1 state "
        "inside N4ME stores only input width and fitted scalar; prediction-time "
        "transforms reuse that state without fitting. Strided F32/F64 input and "
        "output views are accepted; optional y is ignored. No public C symbol, "
        "ABI change or host numerical implementation is added.",
        _REPO + "cpp/src/core/estimator/block_rms_adapter.cpp; "
        + _REPO + "catalog/methods/preprocessing.scaling.block_rms.yaml; "
        + _REPO + "cpp/include/n4m/estimator.h",
    ),
    "utilities_finite_column_quantiles": _entry(
        "Finite-only column quantiles with caller-ordered probabilities",
        "The primary comparison uses NumPy 1.26.4 nanquantile(method='linear') on columns "
        "where NaN is the only nonfinite value. On two 40-row designs the counts agree "
        "exactly and the maximum absolute quantile error is 1.39e-17. See "
        "https://numpy.org/doc/1.26/reference/generated/numpy.nanquantile.html.",
        "For each column of X, collect and sort only finite observations. With n finite "
        "values sorted as v[0], ..., v[n-1], compute h=(n-1)*p, i=floor(h) and "
        "f=h-i for each requested probability p. Return v[i]+f*(v[i+1]-v[i]) "
        "when interpolation is needed; exact nodes use v[i] directly. Probabilities "
        "zero and one return the minimum and maximum, respectively, and a singleton "
        "returns its sole finite value for every p. Preserve caller probability order "
        "and duplicates. A column with no finite values returns NaN for every p.",
        "Computing descriptive per-channel summaries of incomplete numerical matrices "
        "while reporting the finite sample count for each channel. If summaries inform "
        "a learned threshold or preprocessing choice, callers must restrict their inputs "
        "to the appropriate training scope.",
        "X must be an F64 matrix with positive row and column counts. The required "
        "probabilities parameter is a non-empty double array of finite values in [0,1]; "
        "the Python constructor's None default does not supply probabilities. NaN and "
        "both infinities in X are excluded rather than imputed, so columns may summarize "
        "different populations. No weighting, fitted state, uncertainty interval or "
        "statistical coverage guarantee is provided. The public C test covers signed "
        "infinities, empty columns and endpoint interpolation separately.",
        "The registered utilities.finite_column_quantiles procedure calls "
        "run_finite_column_quantiles in cpp/src/core/estimator/procedures.cpp through "
        "the shared n4m_procedure_run ABI in cpp/include/n4m/estimator.h. It reads X "
        "using explicit row and column strides and returns quantiles as an F64 matrix "
        "of shape (number of probabilities, number of columns), plus finite_counts as "
        "an int64 vector with one entry per column. Python exposes "
        "n4m.roles.FiniteColumnQuantiles(probabilities=...).run(X) through the generic "
        "native procedure transport without recomputing quantiles.",
        _REPO + "cpp/include/n4m/estimator.h; "
        + _REPO + "cpp/src/core/estimator/procedures.cpp; "
        + _REPO + "catalog/methods/utilities.finite_column_quantiles.yaml; "
        + _REPO + "cpp/tests/test_finite_column_quantiles.c",
    ),
    "augmentation_noise_detector_noise": _entry(
        "Photodetector noise in electrons",
        "[EMVA 1288](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf), release 4.0 linear (2021), "
        "equations 13 and 14. 1/f noise: Timmer, J. and König, M. (1995). On generating power law noise. Astronomy and "
        "Astrophysics 300, 707-710. Poisson numbers: Hörmann, W. (1993). Insurance: Mathematics and Economics 12(1), 39-45. "
        "[DOI](https://doi.org/10.1016/0167-6687(93)90997-4). Cross-check with GalSim: Rowe, B. T. P. et al. (2015). "
        "Astronomy and Computing 10, 121-150. [DOI](https://doi.org/10.1016/j.ascom.2015.02.002).",
        "Turn the light of each channel into electrons, add shot, dark, read and 1/f noise, then saturate and round.",
        "Noise that depends on the light, as in an instrument.",
        "The noise of the reference scan is not added. One value of each setting holds for all channels.",
        "The PCG64 stream of a seed gives the Poisson matrix, the read noise matrix, then the 1/f noise, each only when it is "
        "used. The first two are the draws of numpy.random.default_rng.",
        _REPO + "cpp/src/core/augmentation/noise/detector_noise.cpp; "
        + _REPO + "parity/synthesis_reference.py; "
        + _REPO + "bindings/python/tests/test_synthesis_references.py",
    ),
    "utilities_concentration_sampler": _entry(
        "Concentrations drawn from a statistical law",
        "Aitchison, J. and Shen, S. M. (1980). Logistic-normal distributions: some properties and uses. Biometrika "
        "67(2), 261-272. [DOI](https://doi.org/10.1093/biomet/67.2.261). Gamma variables: Marsaglia, G. and Tsang, W. W. "
        "(2000). ACM Transactions on Mathematical Software 26(3), 363-372. [DOI](https://doi.org/10.1145/358407.358414).",
        "Draw Dirichlet, uniform, log-normal or logistic-normal concentrations. The logarithms of the last two laws can "
        "have a correlation matrix.",
        "Compositions of the mixtures in a simulated data set.",
        "The covariances of a Dirichlet law are all negative. The draws have no link with a real product.",
        "The PCG64 stream of a seed gives the draws of numpy.random.default_rng. Gamma variables are drawn by their "
        "logarithm, so very small Dirichlet parameters keep a sum of one.",
        _REPO + "cpp/src/core/utilities/concentration_sampler.cpp; "
        + _REPO + "parity/synthesis_reference.py; "
        + _REPO + "bindings/python/tests/test_synthesis_references.py",
    ),
    "utilities_target_sampler": _entry(
        "Targets and classes from concentrations",
        "Beasley, T. M., Erickson, S. and Allison, D. B. (2009). Rank-based inverse normal transformations are "
        "increasingly used, but are they merited? Behavior Genetics 39(5), 580-595. "
        "[DOI](https://doi.org/10.1007/s10519-009-9281-0). Ordered classes from a cut score: McCullagh, P. (1980). "
        "Regression models for ordinal data. Journal of the Royal Statistical Society B 42(2), 109-127. "
        "[DOI](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x).",
        "Take the weighted sum of the concentrations, give it a uniform, normal or log-normal law through its ranks, or "
        "cut it into ordered classes.",
        "Targets of simulated samples with a known link to the composition.",
        "The laws by ranks use all samples of the call. Draw training and test samples together or use the linear law.",
        "The ranks are divided by n + 1, as in Beasley et al. with the van der Waerden offset. The result holds the target "
        "with and without noise, or the labels, the thresholds and the score.",
        _REPO + "cpp/src/core/utilities/target_sampler.cpp; "
        + _REPO + "parity/synthesis_reference.py; "
        + _REPO + "bindings/python/tests/test_synthesis_references.py",
    ),
    "utilities_ragged_summary": _entry(
        "Deterministic ragged sequence summaries",
        "Descriptive population statistics and explicit temporal support. This operator "
        "is specified by its native sequence contract rather than a separate learned model. "
        "NumPy documents the same population-standard-deviation convention (ddof=0): "
        "https://numpy.org/doc/stable/reference/generated/numpy.std.html.",
        "For each observed sequence and channel, emit the arithmetic mean, population "
        "standard deviation (ddof=0), minimum and maximum. Append the sequence length, "
        "last-minus-first physical time (or index span when times are absent), and presence "
        "indicator one. Explicitly absent sequences receive zeros and indicator zero only "
        "under the opt-in zero_with_indicator policy; the default reject policy refuses absence.",
        "Creating a fixed-width tabular view of variable-duration, multichannel records "
        "before fold-scoped predictive fitting, while retaining source presence evidence.",
        "Summaries discard detailed temporal ordering and cannot replace a sequence model. "
        "No resampling, padding or learned imputation occurs. Offsets must be integral and "
        "bound the packed rows; present sequences must be nonempty, absent sequences empty, "
        "and optional finite times strictly increasing per sequence. The shared procedure "
        "input contract requires at least one observed packed row. Nonfinite output is refused.",
        "The native utilities.ragged_summary procedure uses the existing n4m_procedure_run "
        "ABI. cpp/src/core/estimator/procedures.cpp accumulates means and squared deviations "
        "by Welford updates in double on each channel prescaled by an exact power of two, so "
        "no intermediate overflows for finite input on any platform, and checks the resulting "
        "double features. Python/R/JS/Rust "
        "bindings marshal typed parameters and matrices without recomputing statistics. "
        "Independent NumPy population reductions and malformed-boundary cases qualify it.",
        _REPO + "cpp/include/n4m/estimator.h; "
        + _REPO + "cpp/src/core/estimator/procedures.cpp; "
        + _REPO + "catalog/methods/utilities.ragged_summary.yaml; "
        + _REPO + "bindings/python/tests/test_ragged_summary.py",
    ),
    "preprocessing_scaling_row_l2_normalize": _entry(
        "Independent per-row Euclidean normalization",
        "No single canonical paper is asserted for this elementary Euclidean normalization. The implementation-specific finite-input, zero-row and portable-width-state contract is defined by the native source and analytic contract tests linked below.",
        "For each row x, return x/sqrt(sum_j x_j^2) when the row is nonzero; preserve a zero row unchanged. Compute s=max_j abs(x_j), then u_j=x_j/s and return u_j/sqrt(sum_j u_j^2). The scaled calculation avoids forming an overflowing or underflowing unscaled squared norm. Every row is independent of other batch rows and of the rows used for fitting.",
        "Normalizing finite spectra to unit Euclidean length before similarity comparisons or native role pipelines when absolute spectral magnitude should be removed.",
        "Only L2 normalization is supported; there are no order, L1 or axis parameters. Fit and transform refuse NaN and infinity rather than imputing or propagating them. Zero rows stay zero and have no unit direction. Fit retains input width only and transform requires that width; empty dimensions follow the shared native estimator boundary. Large and small finite rows require scaled arithmetic rather than naive sum-of-squares.",
        "The native preprocessing.scaling.row_l2_normalize transformer is exposed as RowL2Normalize through generated Python and JS adapters and as n4m_row_l2_normalize in R. Its kernel accepts explicit input and output strides. The shared n4m_estimator_* lifecycle and WTD1 width state supply fit, transform and N4ME replay without new C symbols. Available since project 1.3.16; ABI 2.22.0 is unchanged. Existing Normalize remains a distinct column-wise operation.",
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/row_l2_normalize.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_estimator.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_row_l2_normalize.mjs",
    ),
    "preprocessing_scaling_standard_scale": _entry(
        "Training-fitted column standardization",
        "Population standardization uses the arithmetic mean and population variance. "
        "The public StandardScaler reference documents the same ddof=0 convention: "
        "https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html.",
        "For each training column, the native fitter stores its mean and "
        "population standard deviation. Transform applies (x-mean)/scale, "
        "with centering and scaling independently controlled by with_mean and "
        "with_std. A zero-variance column receives scale one. Held-out rows "
        "reuse the learned vectors; they never update training statistics.",
        "Standardizing heterogeneous numerical predictors before a fitted "
        "encoder or estimator, with a separate scaler fitted on each training fold.",
        "Fitting on validation or Test rows leaks their distribution into training. "
        "Standardization is sensitive to outliers and does not establish normality. "
        "Population variance differs from sample variance; ddof=1 references "
        "require an explicit convention adjustment before parity comparisons.",
        "The native transformer preprocessing.scaling.standard_scale is exposed "
        "as n4m.roles.StandardScale through the shared n4m_estimator_* lifecycle. "
        "cpp/include/n4m/estimator.h defines the shared ABI. "
        "cpp/src/core/estimator/fitted_core.cpp owns fitting, transformation and "
        "portable learned means/scales; bindings marshal inputs without numerical logic.",
        _REPO + "cpp/src/core/estimator/fitted_core.cpp; "
        + _REPO + "catalog/methods/preprocessing.scaling.standard_scale.yaml",
    ),
    "preprocessing_feature_selection_spectral_encoding": _entry(
        "Training-fitted LVSE and GCU spectral encoders",
        "No single canonical paper specifies this combined n4m lifecycle. The exact local "
        "subspace and global nonnegative constructions are defined by the current C++ "
        "implementation and its spectral-encoding contract.",
        "LVSE centers and optionally scales each channel on training rows, then uses exact "
        "local Gram SVD bases over fixed or overlapping windows; small singular modes are "
        "zeroed and the retained coordinates form a fitted spectral representation. GCU "
        "subtracts training channel minima, applies a global scale and fits nonnegative "
        "factors with NNDSVDa initialization and cyclic coordinate descent. Query rows "
        "reuse the fitted bases and scaling instead of refitting them.",
        "Representing NIR spectra by local subspaces or global nonnegative factors before "
        "a downstream estimator, with encoder window, rank and overlap chosen inside "
        "training-fold validation.",
        "Fitting an encoder before the data split leaks validation spectra. Overlapping "
        "LVSE windows do not generally form one orthogonal projector; SNV-enabled LVSE "
        "and GCU are non-affine in raw inputs. Exact SVD on all supplied rows does not "
        "promise bitwise parity with stochastic or subsampled research prototypes.",
        "The `n4m_decomposition_spectral_*` C ABI owns the fitted lifecycle. "
        "`cpp/src/core/spectral_encoding.cpp` implements the numerical transforms; "
        "Python, R, MATLAB and WASM bindings marshal data to that same native engine.",
        _REPO + "cpp/src/core/spectral_encoding.cpp; "
        + _REPO + "docs/methods/spectral_encoding.md",
    ),
    "models_pls_pls_canonical": _entry(
        "Canonical partial least squares (mode A)",
        "Lafaye de Micheaux, Liquet and Sutton (2019). PLS for Big Data. "
        "[DOI](https://doi.org/10.1214/19-SS125). See the two-block methods in section 2.",
        "Extract the leading pair of singular vectors of the residual cross-product. "
        "Remove each block's projection onto its own score before extracting the next pair. "
        "For a new row, the X rotations give scores and the Y loadings map those scores to predictions.",
        "Study the common variation of paired spectra and assays. Validate predictions on unseen samples.",
        "Fit at most one component per target column. Scale choices affect the directions. "
        "Refit both blocks in each validation fold.",
        "The PLS model adapter calls n4m_model_fit with canonical deflation. NIPALS is the default. "
        "The SVD solver recomputes a singular pair at each step. The saved N4ME contains an N4MM model.",
        _REPO + "cpp/src/core/model.cpp and the "
        "[scikit-learn reference](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L660).",
    ),
    "models_pls_pls_svd": _entry(
        "Partial least squares by singular value decomposition (PLS-SVD)",
        "Lafaye de Micheaux, Liquet and Sutton (2019). PLS for Big Data. "
        "[DOI](https://doi.org/10.1214/19-SS125). Section 2 describes PLS-SVD.",
        "Compute the leading left singular vectors of the cross-product of the two training blocks. "
        "Project new X rows onto these axes using the training means and scales.",
        "Extract features associated with paired responses before fitting a downstream predictor.",
        "The scores may be correlated. Repeated singular values leave individual directions ambiguous. "
        "Fit the projection inside every training fold and keep the component count within the target width.",
        "The PLS adapter saves the rotation in N4MM inside N4ME. The estimator returns X scores only. "
        "The affine prediction in the low-level C model and pls4all.sklearn is a Methods extension.",
        _REPO + "cpp/src/core/model.cpp and the "
        "[scikit-learn reference](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L903).",
    ),
    "models_pls_pls_regression": _entry(
        "PLS regression with a selectable solver",
        "Wold, Sjöström & Eriksson (2001), *PLS-regression: a basic tool of "
        "chemometrics*, Chemometrics and Intelligent Laboratory Systems 58(2), 109–130, "
        "https://doi.org/10.1016/S0169-7439(01)00155-1 (the PLS regression model); Geladi & "
        "Kowalski (1986), *Partial least-squares regression: a tutorial*, Analytica Chimica "
        "Acta 185, 1–17, https://doi.org/10.1016/0003-2670(86)80028-9 (the NIPALS algorithm); "
        "de Jong (1993), *SIMPLS: an alternative approach to partial least squares "
        "regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263, "
        "https://doi.org/10.1016/0169-7439(93)85002-X; Lindgren, Geladi & Wold (1993), *The "
        "kernel algorithm for PLS*, Journal of Chemometrics 7(1), 45–59, "
        "https://doi.org/10.1002/cem.1180070104 and Rännar, Lindgren, Geladi & Wold (1994), "
        "*A PLS kernel algorithm for data sets with many variables and fewer objects. Part 1: "
        "Theory and algorithm*, Journal of Chemometrics 8(2), 111–125, "
        "https://doi.org/10.1002/cem.1180080204 (the kernel solvers). The `svd`, `power` and "
        "`randomized_svd` solvers are n4m variants of NIPALS and cite no separate paper.\n\n"
        "Reference implementations: R `pls::plsr`, Mevik & Wehrens (2007), *The pls Package: "
        "Principal Component and Partial Least Squares Regression in R*, Journal of "
        "Statistical Software 18(2), https://doi.org/10.18637/jss.v018.i02, and Liland, Mevik "
        "& Wehrens (2024), *pls: Partial Least Squares and Principal Component Regression*, R "
        "package version 2.8-5, https://CRAN.R-project.org/package=pls; R `mixOmics::pls` "
        "6.26.0, Rohart, Gautier, Singh & Lê Cao (2017), *mixOmics: An R package for 'omics "
        "feature selection and multiple data integration*, PLOS Computational Biology 13(11), "
        "e1005752, https://doi.org/10.1371/journal.pcbi.1005752; Python `ikpls` 6.3.0, "
        "Engstrøm, Dreier, Jespersen & Pedersen (2024), *IKPLS: Improved Kernel Partial Least "
        "Squares and Fast Cross-Validation Algorithms for Python with CPU and GPU "
        "Implementations Using NumPy and JAX*, Journal of Open Source Software 9(99), 6533, "
        "https://doi.org/10.21105/joss.06533; scikit-learn 1.9.1 `PLSRegression`, Pedregosa et "
        "al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning "
        "Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.",
        "PLS regression centers and (optionally) scales $X$ and $Y$ to unit sample standard "
        "deviation on the training rows, then extracts $k$ latent components $t_a = X_a w_a$ "
        "whose weights maximize the covariance between predictors and responses, deflates, and "
        "regresses $Y$ on the scores. The fitted model is the affine predictor "
        "$\\hat Y = \\bar y + (X-\\bar x) B$ with $B = W(P^T W)^{-1} Q^T$. The `solver` selects "
        "how each component is found. `nipals` and `orthogonal_scores` alternate between an X "
        "score and a Y score and deflate $X$ by the score. `simpls` takes the dominant left "
        "singular vector of the deflated cross-product $X^T Y$ and deflates only that "
        "cross-product. `kernel_algorithm` and `wide_kernel` run the same alternation on the "
        "score kernel $X X^T u$, formed matrix-free as $X(X^T u)$. `svd`, `power` and "
        "`randomized_svd` take the dominant singular pair of $X_a^T Y$ by exact SVD, power "
        "iteration or a seeded random-start iteration, then deflate $X$. With several "
        "responses the iterated direction is accepted only when it is certified against the "
        "dominant singular pair of the deflated cross-covariance, which replaces it otherwise, "
        "so the result does not depend on an early stop of the inner iteration.",
        "General multivariate calibration of spectra to one or several responses, as the "
        "reference linear model and as a latent-score feature extractor ahead of another "
        "estimator.",
        "The component count must be chosen by validation on held-out data; solvers can "
        "differ at the last digits and SIMPLS deflates only the cross-covariance, so "
        "multi-response scores are not identical across solvers. Scaling choices change "
        "the fitted subspace. The fit needs at least two rows and `n_components` at most "
        "min(rows, columns); a component whose cross-covariance does not exceed the numerical "
        "resolution is published as a flagged null component (zero columns, no contribution to "
        "the coefficients) and every later component is null as well.\n\n"
        "Stock pls::plsr qualification uses scale_y=False. The native also exposes independent response scaling.",
        "Generic role estimator `models.pls.pls_regression` (regressor and transformer, Python "
        "`n4m.roles.PLSRegression`) over `n4m_model_fit` with algorithm PLS regression; state "
        "is an N4MM model inside the N4ME format. Parameters: `n_components` (default 2), "
        "`solver` (`nipals` default, `simpls`, `orthogonal_scores`, `kernel_algorithm`, "
        "`wide_kernel`, `svd`, `power`, `randomized_svd`), and `center_x`, `scale_x`, "
        "`center_y`, `scale_y` (all true by default; scaling divides by the sample standard "
        "deviation, ddof 1). The iterative solvers run at the configuration defaults `tol` "
        "1e-6 and 500 iterations, which the role does not expose.",
        "https://doi.org/10.1016/S0169-7439(01)00155-1; "
        "https://doi.org/10.1016/0003-2670(86)80028-9; "
        "https://doi.org/10.1016/0169-7439(93)85002-X; "
        "https://doi.org/10.1002/cem.1180070104; "
        "https://doi.org/10.1002/cem.1180080204; "
        + _REPO
        + "cpp/src/core/model.cpp",
    ),
    "models_neural_multibranch_regressor": _entry(
        "Jointly trained multibranch neural regressor for intermediate fusion",
        "Implementation-specific compact architecture; no single canonical paper is "
        "asserted. Its components follow standard references: LeCun, Bottou, Bengio & "
        "Haffner (1998), *Gradient-based learning applied to document recognition*, "
        "Proceedings of the IEEE 86, 2278-2324, https://doi.org/10.1109/5.726791 "
        "(convolution and backpropagation); Kingma & Ba (2015), *Adam: a method for "
        "stochastic optimization*, https://arxiv.org/abs/1412.6980; Loshchilov & Hutter "
        "(2019), *Decoupled weight decay regularization*, https://arxiv.org/abs/1711.05101. "
        "No deep-learning framework parity is claimed.",
        "X concatenates ordered blocks; each block feeds one branch. A dense branch maps "
        "its standardized block to an embedding e_b = act(W_b x_b + c_b). A conv1d branch "
        "applies a valid convolution with F filters of length K, a leaky ReLU act "
        "(slope 0.01), non-overlapping average pooling of width P and a dense embedding. "
        "A conv2d branch does the same on an H x W x C block with F kernels C x K x K and "
        "P x P pooling. Embeddings are concatenated in block order and a common head "
        "(optional hidden layer with act, then a linear output) predicts the standardized "
        "targets. All kernels, embeddings and head weights are trained jointly by "
        "backpropagation of the mean squared error with Adam and decoupled weight decay "
        "for a fixed number of epochs; the model after the last epoch is returned.",
        "Teaching and small-sample studies of intermediate (mid-level) fusion of several "
        "measurements of the same samples, for example spectra plus marker dosages or "
        "spectra plus small images, and per-source CNN baselines with a single branch.",
        "Small fixed architecture without early stopping or internal validation: epochs "
        "and every other hyperparameter must be fixed a priori or chosen inside a "
        "training scope, never on a retained test set. Networks can overfit or "
        "underperform linear models on small or linear data. Marker order is not a "
        "physical convolution axis, so markers should use a dense branch. Fit refuses NaN "
        "or infinity (no imputation). Images are not resized; the declared H x W x C must "
        "match the block. Bounded to 2,000,000 parameters; CPU only, no pretrained "
        "backbone. Results are deterministic for a build without floating-point "
        "contraction; other builds agree to rounding.",
        "The native models.neural.multibranch_regressor estimator (regressor and "
        "transformer) runs cpp/src/core/neural/multibranch_network.cpp through the "
        "adapter in cpp/src/core/estimator/neural_adapters.cpp and the shared "
        "n4m_estimator_* lifecycle; strided inputs are copied to row-major. branch_kinds "
        "(0 dense, 1 conv1d, 2 conv2d) and branch_shapes (3 integers per branch) declare "
        "the branches against the optional blocks fit input. Standardization is fitted "
        "on training rows only (dense per column, conv1d per block, conv2d per channel, "
        "y per target). PCG64 seeds He/Glorot initialization and the per-epoch "
        "minibatch permutation. transform returns the learned embeddings; the fit result "
        "holds loss_history. The MBN1 N4ME block stores architecture, scaling and weights "
        "so import predicts without refitting. ABI 2.22.0 is unchanged.",
        _REPO + "cpp/src/core/neural/multibranch_network.cpp; "
        + _REPO + "cpp/src/core/estimator/neural_adapters.cpp; "
        + _REPO + "catalog/methods/models.neural.multibranch_regressor.yaml; "
        + _REPO + "cpp/tests/test_multibranch_regressor.cpp",
    ),
    "pp_airpls": _entry(
        "Adaptive iteratively reweighted penalized least squares (airPLS)",
        "Zhang, Z.-M., Chen, S. & Liang, Y.-Z. (2010), *Baseline correction using adaptive "
        "iteratively reweighted penalized least squares*, Analyst 135(5), 1138–1146, "
        "https://doi.org/10.1039/B922045C.",
        "As the authors' airPLS.m: for a spectrum $y$ of $n$ points, start from unit weights and "
        "solve at most `max_iter` + 1 Whittaker problems "
        "$(W+\\lambda D_2^\\top D_2)z=Wy$ with a second-order difference penalty. After solve "
        "$j$, with $d=y-z$ and $s=|\\sum_{d_i<0} d_i|$, stop when $s<\\mathrm{tol}\\,\\|y\\|_1$; "
        "otherwise the next weights are 0 where $d_i\\ge 0$, `edge_weight` on the first "
        "$\\lceil n\\,\\mathrm{edge\\_fraction}\\rceil$ and the last channels from "
        "$\\lfloor n-n\\,\\mathrm{edge\\_fraction}\\rfloor$ (1-based) where $d_i\\ge 0$, and "
        "$\\exp(j|d_i|/s)$ where $d_i<0$. The output is $y-z$.",
        "Removal of smooth fluorescence or background drift when peaks are expected to "
        "lie mainly above the baseline.",
        "The defaults `edge_fraction` = 0.1 and `edge_weight` = 0.05 are the authors' edge "
        "weights (wep, p), which keep the baseline anchored at both ends; `edge_fraction` = "
        "`edge_weight` = 0 is Eq. 9 of the paper (as corrected by the authors) and the rule of "
        "pybaselines. Without edge weights a single negative residual leaves one positive weight "
        "and a singular system: such rows are refused (`N4M_ERR_NUMERICAL_FAILURE`), never "
        "returned from a rounding-determined solve. The result depends strongly on $\\lambda$ "
        "and on stopping; on rows that do not converge the reweighting path is chaotic (the "
        "weights reach $e^{j}$), so solvers that differ only by rounding end on different "
        "baselines. Broad, dense or negative bands can be mistaken for baseline. Methods "
        "releases before 1.7.0 used the pybaselines rule (no edge weights, weight exponent "
        "capped at 50, early exit with fewer than two negative residuals).",
        "`n4m.transform.baseline.AirPLS` and the generic role use "
        "`n4m_transform_airpls_create_v2` (`n4m_transform_airpls_create` applies the default "
        "edge weights); the loop is in `cpp/src/core/preprocessing/baselines/airpls.c`. Primary "
        "reference: the authors' airPLS.m (2011-03-30) under GNU Octave 10.3, order 2, itermax = "
        "`max_iter` + 1, wep = `edge_fraction`, p = `edge_weight`. The weight update "
        "uses the penalty product divided by positive weights to avoid cancellation. "
        "At lambda 4000, rounding the residual at a heavily weighted channel changes later weights. On 15 late rows native follows the 80-digit replay within 4.825e-09. Octave differs by 0.117 to 2.08 on 14 normal-tall rows and by 2.98e-12 on heavy-square row 5. "
        "The native results meet the Whittaker budget against the high-precision replay. "
        "Without edge weights both native and the control refuse nine singular rows. Secondaries: pybaselines 1.2.1 `airpls` (equivalent on the "
        "paper-rule option, within 1e-10 on smooth spectra) and the authors' R airPLS 3.0.0. "
        "Set `preset='authors_r'` for weights exp(j max(d⁻)/s) at both endpoints. "
        "For order two set `endpoint_mode=adaptive_endpoints` "
        "explicitly. Map `max_iter=itermax-1` and match the smoothing penalty. Six cells match "
        "at order 1 and lam 10 or order 2 and lam 1. A separate tall order-2 case at lam 10 "
        "exceeds the budget by a factor of 2.97. The [numerical stopping study](../parity/airpls_stopping.md) "
        "documents the pybaselines stopping divergence.",
        "https://doi.org/10.1039/B922045C; https://github.com/zmzhang/airPLS; "
        + _REPO
        + "cpp/src/core/preprocessing/baselines/airpls.c",
    ),
    "pp_area": _entry(
        "Area normalization",
        "No single canonical paper: total-area normalization is a direct normalization "
        "rule. The exact sum, absolute-sum, and trapezoidal definitions are specified by "
        "the implementation source.",
        "Each spectrum $x_i$ is divided by a scalar area $a_i$: the signed sum, the sum "
        "of absolute values, or the unit-spacing trapezoidal integral. The implementation "
        "uses $a_i=1$ when $|a_i|<10^{-10}$ to avoid division by a near-zero area.",
        "Comparing spectra on a common integrated-intensity scale when total signal varies "
        "but relative band shape is meaningful.",
        "Signed sums can cancel and all modes couple every wavelength to one scalar. "
        "Normalization removes absolute concentration or path-length information.",
        "`n4m.transform.scatter.AreaNormalization` uses "
        "`n4m_transform_area_normalization_*`; `area_normalization.c` implements all three "
        "row-wise denominators.",
        _REPO + "cpp/src/core/preprocessing/scatter/area_normalization.c",
    ),
    "pp_arpls": _entry(
        "Asymmetrically reweighted penalized least squares (arPLS)",
        "Baek, Park, Ahn & Choo (2015), *Baseline correction using asymmetrically reweighted "
        "penalized least squares smoothing*, The Analyst 140(1), 250–257, "
        "https://doi.org/10.1039/C4AN01061B.",
        "arPLS alternates a Whittaker smoothness solve $(W+\\lambda D^2{}^{T}D^2)z=Wy$ with a logistic "
        "update of the weights from the statistics of the negative residuals $d=y-z$: with $m$ and "
        "$s$ their mean and sample standard deviation, $w_i=1/(1+\\exp(2(d_i-(2s-m))/s))$. Positive "
        "peak residuals are progressively downweighted without a fixed asymmetry parameter. Iteration "
        "stops when the relative L2 change of the weights is below `tol`, when fewer than two "
        "residuals are negative, or after `max_iter + 1` solves.",
        "Automatic baseline removal for spectra with positive peaks and slowly varying backgrounds, "
        "especially when a fixed AsLS asymmetry is hard to choose.",
        "The negative-residual distribution must represent baseline noise. Very broad bands, negative "
        "peaks, or an ill-chosen smoothness penalty bias the estimate. For large $\\lambda$ the "
        "penalty system is ill-conditioned (condition number up to 2e8 for the Whittaker systems "
        "measured): against the primary reference lam 100 and 1000 are inside the budget, lam 7000 is "
        "at the budget limit and lam 1e5 reaches 6 to 35 budget units.",
        "`n4m.transform.baseline.ArPLS` calls `n4m_transform_arpls_*`; the iterative reweighting and "
        "penalized solver are in `preprocessing/baselines/arpls.c`. Primary reference: Python "
        "`pybaselines.Baseline.arpls` (pybaselines 1.2.1, D. Erb, established package; Baek et al. "
        "logistic weights and relative weight-change stop), `lam`, `max_iter` and `tol` mapped "
        "one-to-one; R baseline has no arPLS. At lam 7000, 50 iterations, tol 1e-3 the max abs "
        "difference is 1.3e-12, 1.6e-12 and 6.0e-12 on the three campaign scenarios (budget ratios "
        "0.47, 1.2 and 0.40, atol 1e-12 + rtol 1e-10; the smooth reflectance scenario sits 1.2 times "
        "the budget). Parity test: "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.",
        "https://doi.org/10.1039/C4AN01061B; https://pypi.org/project/pybaselines/; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/arpls.c",
    ),
    "pp_asls": _entry(
        "Asymmetric least-squares baseline correction (AsLS)",
        "Eilers & Boelens (2005), *Baseline correction with asymmetric least squares smoothing*, "
        "technical report, Leiden University Medical Centre (no DOI). It builds on the Whittaker "
        "smoother of Eilers (2003), *A Perfect Smoother*, Analytical Chemistry 75(14), 3631–3636, "
        "https://doi.org/10.1021/ac034173t.",
        "AsLS alternates minimization of $\\sum_j w_j(y_j-z_j)^2+\\lambda\\|D^2z\\|^2$ with $w_j=p$ for "
        "positive residuals and $w_j=1-p$ otherwise, starting from $w=1$. Each solve is a "
        "pentadiagonal system, and iteration stops when the relative L2 change of the weights is "
        "below `tol` or after `max_iter + 1` solves. The corrected spectrum is $y-z$, so narrow peaks "
        "are preserved while background curvature is suppressed.",
        "Baseline correction for Raman/NIR-like traces when the sign of analyte peaks is known and a "
        "controllable smoothness/asymmetry trade-off is wanted.",
        "Both $\\lambda$ and $p$ require tuning; broad peaks may enter the baseline and the binary "
        "residual weighting can converge slowly near ambiguous points. For large $\\lambda$ the "
        "penalty system is ill-conditioned (condition number up to 2e8 for the Whittaker systems "
        "measured), so independent double-precision solvers agree with each other only to about 1e-10 "
        "(see the primary reference below), not to the 1e-12 budget used for well-conditioned "
        "operations.",
        "`n4m.transform.baseline.AsLS` wraps `n4m_transform_asls_*`; the Whittaker system and weight "
        "updates live in `preprocessing/baselines/asls.c`. Primary reference: Python "
        "`pybaselines.Baseline.asls` (pybaselines 1.2.1, D. Erb, established package), with the same "
        "weights, second-difference penalty and relative weight-change stop; `lam`, `p`, `max_iter` "
        "and `tol` map one-to-one. Inside the budget (atol 1e-12 + rtol 1e-10) for lam up to 100 "
        "(worst ratio 0.38 on the three campaign scenarios); at the campaign setting lam 5e4 the max "
        "abs difference is 4.3e-10, 8.6e-11 and 1.6e-10 (ratios 54, 68 and 20). An exact-arithmetic "
        "replay (60 digits) of one row's weight trajectory puts the native 2.3e-10, pybaselines "
        "2.9e-10 and R `baseline::als` 1.3e-10 from the exact solution, so no independent "
        "double-precision solver meets the budget at that penalty. Secondary reference: R "
        "`baseline::baseline(method = 'als')` (baseline 1.3-7, K. H. Liland), `equivalent-on-domain` "
        "(lam up to 100). Parity tests: "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`, "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_whittaker_baselines_at_the_campaign_penalty_are_limited_by_conditioning` "
        "and "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_asls_matches_baseline_als_at_a_well_conditioned_penalty`.",
        "https://doi.org/10.1021/ac034173t; https://pypi.org/project/pybaselines/; "
        "https://CRAN.R-project.org/package=baseline; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/asls.c",
    ),
    "pp_baseline": _entry(
        "Training-set column mean centering",
        "No single canonical paper: this is the standard centering operation used by PCA, "
        "PLS, and linear models. The implementation source is the normative definition.",
        "Fit stores $\\mu_j=n^{-1}\\sum_i X_{ij}$ for every wavelength; transform returns "
        "$X_{ij}-\\mu_j$ and inverse transform adds the same training mean. It is feature "
        "centering across samples, not row-wise spectral baseline subtraction.",
        "Preparing calibration matrices for covariance-based models and reproducing the "
        "training coordinate system on validation or prediction data.",
        "It only removes a constant offset per feature and is stateful: fitting before a "
        "data split leaks validation information. It does not correct per-spectrum drift.",
        "`n4m.transform.scaling.BaselineCenter` uses "
        "`n4m_transform_baseline_center_*`; `scaling/baseline.c` stores and reuses the "
        "training column means.",
        _REPO + "cpp/src/core/preprocessing/scaling/baseline.c",
    ),
    "pp_beads": _entry(
        "Baseline estimation and denoising with sparsity (BEADS)",
        "Ning, Selesnick & Duval (2014), *Chromatogram baseline estimation and denoising "
        "using sparsity (BEADS)*, Chemometrics and Intelligent Laboratory Systems 139, "
        "156–167, https://doi.org/10.1016/j.chemolab.2014.09.014.",
        "BEADS decomposes a trace into a slowly varying baseline and a sparse signal by "
        "penalizing signal amplitude and first/second differences while constraining the "
        "baseline through a high-pass filter model. The native solver iterates this sparse "
        "penalized approximation with `lam_0`, `lam_1`, and `lam_2`.",
        "Spectra or chromatograms needing simultaneous smooth-background removal and sparse "
        "peak denoising.",
        "Its sparsity assumptions suit isolated peaks better than broad overlapping bands; "
        "three penalties and the convergence budget need tuning. The native solver applies "
        "banded QR to the stacked least-squares system. See the "
        "[BEADS solver sensitivity study](../parity/beads_solver_sensitivity.md) "
        "for the Octave comparison, independent controls and reproduction commands.",
        "`n4m.transform.baseline.BEADS` wraps `n4m_transform_beads_*`; the shipped solver is "
        "`cpp/src/core/preprocessing/baselines/beads.c`.",
        "https://doi.org/10.1016/j.chemolab.2014.09.014; "
        + _REPO
        + "cpp/src/core/preprocessing/baselines/beads.c",
    ),
    "pp_cow_align": _entry(
        "Correlation optimized warping (COW)",
        "Nielsen, N.-P. V., Carstensen, J. M. & Smedsgaard, J. (1998), *Aligning of single and "
        "multiple wavelength chromatographic profiles for chemometric data analysis using "
        "correlation optimised warping*, Journal of Chromatography A 805(1–2), 17–35, "
        "https://doi.org/10.1016/S0021-9673(98)00021-1. Tomasi, G., van den Berg, F. & Andersson, "
        "C. (2004), *Correlation optimized warping and dynamic time warping as preprocessing "
        "methods for chromatographic data*, Journal of Chemometrics 18(5), 231–241, "
        "https://doi.org/10.1002/cem.859, describe the authors' MATLAB implementation (cow.m) "
        "that this method follows.",
        "With n channels and `interval_size` w, the reference is cut into N = ⌊(n − 1)/w⌋ "
        "segments of w intervals (w + 1 points) that share their boundary points; the remainder "
        "joins the last segment. The first and last boundaries are fixed, and boundary i may move "
        "within `max_shift`·min(i, N − i) channels of its reference position. A sample segment "
        "ending at a candidate boundary has L + k intervals, k = −`max_shift` … `max_shift`, "
        "where L is the reference segment length; it is linearly interpolated to L + 1 points and "
        "scored by its Pearson correlation with the reference segment (0 when undefined). A "
        "dynamic program maximises the summed correlation over the boundary path (the first "
        "maximum, i.e. the shortest candidate segment, wins a tie), and each warped sample "
        "segment is linearly interpolated back onto its reference segment.",
        "Correcting local axis displacement while preserving a common output grid, for example "
        "aligning chromatographic or spectral profiles before multivariate calibration.",
        "The slack is `max_shift` and the correlation power is 1; cow.m's band constraint, "
        "equal-segment option and per-segment lengths are not offered. As in cow.m, a segment of "
        "w + 1 points longer than the spectrum and a slack with w ≤ `max_shift` + 2 are refused "
        "(`max_shift` = 0 returns the input unchanged). Piecewise linear interpolation can smooth "
        "narrow peaks, and a poor reference can induce an incorrect path. Methods releases before "
        "1.7.0 used disjoint segments with independent ends and a global-shift fallback, and "
        "differ from this definition.",
        "`n4m.transform.alignment.CorrelationOptimizedWarping` and the generic role use "
        "`n4m_transform_cow_align_*`; the dynamic program is in `cpp/src/c_api/c_api_advanced.cpp`. "
        "Primary reference: the authors' cow.m (WarpingTB, 2007-08-21) under GNU Octave 10.3, "
        "Seg = w + 1, Slack = `max_shift`, Options [0 1 0 0 0]; agreement within 3e-15 (worst "
        "budget ratio 1.3e-4) on Gaussian-peak spectra of 50 to 200 channels (w 7 to 40, slack 1 "
        "to 8) and on unstructured rows. Secondary: the exhaustive enumeration of every admissible "
        "cow.m warping with NumPy interpolation and Pearson correlation (equivalent).",
        "https://doi.org/10.1016/S0021-9673(98)00021-1; https://doi.org/10.1002/cem.859; "
        "https://sid.erda.dk/share_redirect/B83t79Rsim/WarpingTB.zip; "
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_crop": _entry(
        "Wavelength-column cropping",
        "No canonical paper: cropping is an indexing operation, defined here by Python's "
        "half-open slice convention `[start, end)`.",
        "For every row the transform copies columns $j$ satisfying "
        "$\\mathrm{start}\\le j<\\mathrm{end}$. It changes feature count without interpolation "
        "or wavelength-aware lookup.",
        "Restricting a model to a known spectral region or removing detector edge bands.",
        "Indices are positions, not physical wavelengths; grids must already be consistent. "
        "Cropping can discard predictive bands and changes downstream feature alignment.",
        "`n4m.transform.resampling.CropTransformer` wraps `n4m_transform_crop_*`; the copy "
        "and bounds checks are in `preprocessing/resampling/crop.c`.",
        _REPO + "cpp/src/core/preprocessing/resampling/crop.c",
    ),
    "pp_derivate": _entry(
        "Order-$d$ finite-difference derivative",
        "No unique canonical paper: this is repeated forward finite differencing. For the "
        "spectroscopic rationale see Norris & Williams (1984), *Optimization of mathematical "
        "treatments of raw near-infrared signal*.",
        "The operator applies $d$ successive first differences along wavelength and divides "
        "by `delta` at each pass, reducing the output width by `order`. A first difference "
        "removes constant offsets; a second also suppresses linear trends.",
        "Emphasizing slopes or narrow bands when a reduced-width difference representation "
        "is acceptable.",
        "Differencing amplifies high-frequency noise, shortens the feature axis, and assumes "
        "uniform spacing represented by `delta`. It is distinct from the shape-preserving "
        "gradient operators.",
        "`n4m.transform.smoothing.Derivate` calls `n4m_transform_derivative_*`; repeated "
        "difference kernels are in `preprocessing/derivatives/derivate.c`.",
        _REPO + "cpp/src/core/preprocessing/derivatives/derivate.c",
    ),
    "pp_detrend": _entry(
        "Polynomial spectral detrending",
        "Barnes, Dhanoa & Lister (1989), *Standard Normal Variate Transformation and De-Trending of "
        "Near-Infrared Diffuse Reflectance Spectra*, Applied Spectroscopy 43(5), 772–777, "
        "https://doi.org/10.1366/0003702894202201.",
        "For each row, least squares fits a polynomial of degree `polyorder` against the channel "
        "position (0, 1, …, n−1) by Householder QR on the descending-power Vandermonde matrix and "
        "subtracts the fitted curve. Degree zero removes the row mean, degree one removes offset and "
        "slope, and higher degrees remove progressively curved backgrounds.",
        "Removing smooth per-spectrum baseline drift before calibration, often after or alongside "
        "scatter normalization.",
        "A high polynomial degree can remove broad chemical bands or oscillate near edges; channel "
        "positions are treated as equally spaced unless the data were resampled.",
        "`n4m.transform.baseline.Detrend` uses `n4m_transform_detrend_*`; the row-wise least-squares "
        "fit is implemented in `preprocessing/baselines/detrend.c`. Primary reference: "
        "`scipy.signal.detrend` (established package). Secondary reference: Python "
        "`pybaselines.Baseline.poly` (pybaselines 1.2.1, D. Erb, established package, `poly_order = "
        "polyorder`), `equivalent`: max abs difference 1.2e-14 (worst budget ratio 0.001, atol 1e-12 "
        "+ rtol 1e-10) for polynomial orders 0 to 3 on the three campaign scenarios. Parity test: "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.",
        "https://doi.org/10.1366/0003702894202201; https://pypi.org/project/pybaselines/; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/detrend.c",
    ),
    "pp_direct_standardization": _entry(
        "Direct standardization (DS)",
        "Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991), *Multivariate instrument "
        "standardization*, Analytical Chemistry 63(23), 2750–2756, "
        "https://doi.org/10.1021/ac00023a016.",
        "Using n paired source and target spectra, DS fits a global affine map "
        "$X_s F+\\mathbf{1}a\\approx X_t$. Without ridge, F is the minimum-norm least-squares "
        "solution $F=X_{s,c}^{+}X_{t,c}$ on column-centred rows, with "
        "$a=\\bar x_t-F^\\top\\bar x_s$; the pseudo-inverse keeps the singular values above "
        "max(n, p)·eps·‖X_s‖ (X_s before centring, whose rounding they would otherwise fit), "
        "so with n − 1 ≤ p "
        "channels the map is the minimum-norm one, as in the published DS. With "
        "`fit_intercept=false` the rows are not centred. With `ridge > 0` the normal equations "
        "are regularized, including the intercept coefficient.",
        "Transferring a calibration between instruments or measurement conditions when "
        "representative paired standards are available.",
        "It requires paired samples and assumes one global linear relation. With many "
        "wavelengths the map can overfit unless regularized; extrapolation beyond transfer "
        "standards is unsafe. Methods releases before 1.7.0 returned an arbitrary exact fit, "
        "not the minimum-norm map, when n − 1 ≤ p.",
        "`n4m.domain_adaptation.standardization.DirectStandardization` and the generic role wrap "
        "`n4m_domain_adaptation_direct_standardization_*`; the SVD-based fit is in "
        "`cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1021/ac00023a016;"
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_dtw_align": _entry(
        "Dynamic time warping spectral alignment",
        "Sakoe & Chiba (1978), *Dynamic programming algorithm optimization for spoken word "
        "recognition*, IEEE Transactions on Acoustics, Speech, and Signal Processing 26(1), "
        "43–49, https://doi.org/10.1109/TASSP.1978.1163055.",
        "With reference $r$ and a row $x$ of the same length, the cumulative cost is "
        "$D(i,j)=|r_i-x_j|+\\min(D(i-1,j),D(i,j-1),D(i-1,j-1))$ over the full grid, with unit step "
        "weights and no band constraint (the `symmetric1` step pattern of the R dtw package). The "
        "warping path is traced back from the last cell, preferring the diagonal step on ties, then "
        "the reference step, then the row step. Each reference index receives the mean of the row "
        "values the path maps to it, so the output has the reference's length.",
        "Aligning spectra with nonlinear local wavelength shifts that cannot be represented by one "
        "global offset.",
        "Unconstrained DTW can align unrelated bands and is quadratic in spectrum length. "
        "Amplitude differences affect the path, and the result depends on the reference. The "
        "reference and the rows must have the same number of channels. Exact ties between "
        "equal-cost paths are resolved by the order above. The published comparison uses unique "
        "paths.",
        "`n4m.transform.alignment.DynamicTimeWarpingAlignment` wraps `n4m_transform_dtw_align_*`; "
        "the native path computation is in `cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1109/TASSP.1978.1163055; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_emsc": _entry(
        "Extended multiplicative scatter correction (EMSC)",
        "Martens, H. & Stark, E. (1991), *Extended multiplicative signal correction and spectral "
        "interference subtraction: new preprocessing methods for near infrared spectroscopy*, "
        "Journal of Pharmaceutical and Biomedical Analysis 9(8), 625–635, "
        "https://doi.org/10.1016/0731-7085(91)80188-F.",
        "Each spectrum x is regressed by least squares on the basis [r, 1, t, t², …, t^d], where r "
        "is the mean of the calibration rows, t is the channel index scaled to [-1, 1] and d is "
        "`degree`. With coefficients c, the corrected spectrum is (x − c₁ − Σ c_{k+1} t^k) / c₀: "
        "the constant and the polynomial terms are subtracted and the reference coefficient is "
        "divided out. The constant term is always part of the model, as in Martens and Stark.",
        "Correcting multiplicative scatter together with an additive offset and smooth baseline "
        "curvature while preserving the reference-shaped chemical contribution.",
        "The polynomial basis can absorb broad analyte variation, and this implementation "
        "does not accept constituent or interferent spectra or channel weights. Fit the reference "
        "on training data only. Fit and reference import reject designs whose smallest singular "
        "value is at most the largest times the channel count times binary64 epsilon. A dependent "
        "reference leaves the divisor unidentified. Transform refuses a reference coefficient "
        "of magnitude at most binary64 epsilon. Methods releases "
        "before 1.7.0 omitted the constant term and differ from this definition.",
        "`n4m.transform.scatter.EMSC` and the generic role use `n4m_transform_emsc_*`; the basis is "
        "factored once by Householder QR at fit time in `preprocessing/scatter/emsc.c`. Primary "
        "reference: R EMSC 0.9.4 (Liland), `EMSC::EMSC` with `EMSC::EMSC_model(calibration rows, "
        "degree)`, equivalent on the three campaign scenarios for degrees 1 to 5 (max abs "
        "difference 6.5e-11 within atol 1e-12 + rtol 1e-10). Secondary: the SciPy gelsd "
        "least-squares composition of the same basis (equivalent).",
        "https://doi.org/10.1016/0731-7085(91)80188-F; https://CRAN.R-project.org/package=EMSC; "
        + _REPO
        + "cpp/src/core/preprocessing/scatter/emsc.c",
    ),
    "pp_epo": _entry(
        "External parameter orthogonalization (EPO)",
        "Roger, Chauchard & Bellon-Maurel (2003), *EPO–PLS external parameter orthogonalisation of "
        "PLS application to temperature-independent measurement of sugar content of intact fruits*, "
        "Chemometrics and Intelligent Laboratory Systems 66(2), 191–204, "
        "https://doi.org/10.1016/S0169-7439(03)00051-0.",
        "EPO estimates the leading right singular vectors $P$ of a nuisance difference matrix $D$ and "
        "applies $(X-m)(I-PP^T)+m$. Here $m$ is the calibration mean when `scale` is enabled and zero "
        "otherwise. Groups mode forms $D$ by subtracting each sample's group mean from its repeated "
        "spectra. Regression mode estimates a single direction from the regression of X on a measured "
        "external parameter.",
        "Removing measured instrument, temperature, moisture, or batch variation before a calibration "
        "is fitted.",
        "The nuisance experiment must span unwanted variation without confounding analyte signal. "
        "Removing too many components deletes predictive information; EPO is stateful and must be fit "
        "within validation folds.",
        "The generic role accepts `differences='groups'` with group codes and optional `y`. "
        "Regression mode requires `y` and takes the measured values from `external_parameter` "
        "when supplied or a univariate `y` otherwise. The Python handle also accepts an explicit "
        "difference matrix. New rows use the fitted projection, including when a regression "
        "transform receives `external_parameter`. Paper-derived analytic witness: "
        "`bindings/python/tests/test_epo_roger.py`.",
        "https://doi.org/10.1016/S0169-7439(03)00051-0; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/epo.c",
    ),
    "pp_fck_static": _entry(
        "Static fractional convolutional-kernel bank",
        "No canonical paper uniquely defines this n4m operator. It is an implementation-specific "
        "bank of fractional convolutional kernels; its generated kernel equation and fixed "
        "$\\sigma=3$ are defined by `fck_kernel.h` and `fck_static.c`. The Grünwald-Letnikov weights "
        "are those of Lubich, C. (1986). Discretized fractional calculus. SIAM Journal on "
        "Mathematical Analysis 17(3), 704-719. [DOI](https://doi.org/10.1137/0517050). On NIR "
        "spectra: Schmitt, J. M. (1998). Fractional derivative analysis of diffuse reflectance "
        "spectra. Applied Spectroscopy 52(6), 840-846. "
        "[DOI](https://doi.org/10.1366/0003702981944580).",
        "At construction, one length-`kernel_size` kernel is generated for every Cartesian "
        "pair of fractional order `alpha` and scale. Each row is convolved with all kernels, "
        "and the bands are concatenated into "
        "`n_kernels * n_features` outputs. With `kernel=\"grunwald_letnikov\"`, the weight of the "
        "channel $k$ places before is $(-1)^k\\binom{\\alpha}{k}/h^\\alpha$, where $h$ is the step "
        "between two channels (`sigmas`): the fractional derivative of order $\\alpha$.",
        "Fixed multiscale, fractional-order feature expansion before a linear or sparse model.",
        "Output dimensionality grows multiplicatively with the kernel bank. Edge clamping and "
        "the fixed kernel parameterization may not suit every wavelength grid; it is not a "
        "learned convolutional model. The Grünwald-Letnikov kernels need equally spaced channels "
        "and raise the noise as a finite difference does.",
        "`n4m.transform.specialized.FCKStaticTransformer` calls "
        "`n4m_transform_fck_static_*`; kernel construction and convolution are in "
        "`preprocessing/specialized/fck_static.c`.",
        _REPO + "cpp/src/core/preprocessing/specialized/fck_static.c; "
        + _REPO
        + "cpp/src/core/common/fck_kernel.h; "
        + _REPO
        + "bindings/python/tests/test_grunwald_letnikov.py",
    ),
    "pp_first_derivative": _entry(
        "Shape-preserving first numerical derivative",
        "No unique paper defines `numpy.gradient`; the spectroscopic use of derivatives is "
        "discussed by Norris & Williams (1984), *Optimization of mathematical treatments of "
        "raw near-infrared signal*.",
        "The operator reproduces a first `numpy.gradient` pass along each row: centered "
        "differences inside and one-sided formulas of edge order one or two at boundaries, "
        "all divided by `delta`. Output shape equals input shape.",
        "Suppressing constant offsets and sharpening overlapping bands when retaining the "
        "original number of channels is useful.",
        "It amplifies noise and assumes uniform channel spacing. Boundary samples use "
        "different stencils, and `edge_order=2` needs enough wavelengths.",
        "`n4m.transform.smoothing.FirstDerivative` wraps "
        "`n4m_transform_first_derivative_*`; stencils are in "
        "`preprocessing/derivatives/first_derivative.c`.",
        _REPO + "cpp/src/core/preprocessing/derivatives/first_derivative.c; "
        "https://numpy.org/doc/stable/reference/generated/numpy.gradient.html",
    ),
    "pp_flex_pca": _entry(
        "Flexible principal component analysis",
        "Pearson (1901), *On Lines and Planes of Closest Fit to Systems of Points in Space*, "
        "Philosophical Magazine 2, 559–572, https://doi.org/10.1080/14786440109462720.",
        "After column centering, compact SVD gives $X_c=U\\Sigma V^T$ and scores "
        "$T=U_k\\Sigma_k$. `n_components` is interpreted either as an integer count or as a "
        "target cumulative explained-variance fraction.",
        "Unsupervised compression, visualization, noise reduction, or a fixed latent feature "
        "stage before regression.",
        "PCA maximizes variance rather than relevance to a response, is scale-sensitive, and "
        "requires fold-local fitting. A variance threshold may choose different dimensions "
        "across folds.",
        "`n4m.decomposition.FlexiblePCA` wraps `n4m_decomposition_flexible_pca_*`; centering, "
        "SVD, variance selection, and projection are in `flexible_pca.c`.",
        "https://doi.org/10.1080/14786440109462720; "
        + _REPO
        + "cpp/src/core/preprocessing/feature_selection/flexible_pca.c",
    ),
    "pp_flex_svd": _entry(
        "Flexible truncated singular-value decomposition",
        "Eckart & Young (1936), *The approximation of one matrix by another of lower rank*, "
        "Psychometrika 1, 211–218, https://doi.org/10.1007/BF02288367.",
        "Compact SVD factorizes the uncentered input as $X=U\\Sigma V^T$ and emits the first "
        "$k$ coordinates $XV_k$. A parameter at least one is truncated to an integer rank; a "
        "parameter in $(0,1)$ selects the smallest rank reaching that fraction of total "
        "column variance using the projected-component variance ratios. The default "
        "`sign_orientation=left` makes the largest-magnitude element of the left singular vector "
        "positive. `sign_orientation=right` uses the first largest-magnitude element of the "
        "right vector, the scikit-learn TruncatedSVD convention.",
        "Low-rank compression when retaining the mean direction is intentional and rank should "
        "be chosen directly or from a variance target.",
        "Uncentered SVD can devote its first direction to mean offset and is scale-sensitive. "
        "The fractional criterion is based on projected variance rather than simply squared "
        "singular-value energy, and fitting must remain inside validation folds.",
        "Use `n4m.roles.FlexibleSVD` in Python or `n4m_flexible_svd` in R to set "
        "`sign_orientation`. The factorization and transform are in `flexible_svd.c`.",
        "https://doi.org/10.1007/BF02288367; "
        + _REPO
        + "cpp/src/core/preprocessing/feature_selection/flexible_svd.c",
    ),
    "pp_frac_to_pct": _entry(
        "Fraction-to-percent signal conversion",
        "No canonical paper: percent is exactly the conventional unit conversion "
        "$x_{\\%}=100x$.",
        "Every matrix element is multiplied by 100; no statistics are learned and spectral "
        "shape is unchanged.",
        "Converting fractional reflectance or transmittance to percent units for interfaces "
        "or models that explicitly require that scale.",
        "This operation does not infer the signal type and will silently produce wrong units "
        "if the input is already a percent or absorbance value.",
        "`n4m.transform.signal_conversion.FractionToPercent` uses "
        "`n4m_transform_fraction_to_percent_*`; the element-wise kernel is in "
        "`signal_conversion/fraction_to_percent.c`. "
        "External-reference parity (project 1.5.2, parity/spectral_conversions): "
        "astropy.units percent conversion, identical.",
        _REPO
        + "cpp/src/core/preprocessing/signal_conversion/fraction_to_percent.c",
    ),
    "pp_from_absorbance": _entry(
        "Absorbance-to-reflectance/transmittance conversion",
        "Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen "
        "Flüssigkeiten*, Annalen der Physik 162, 78–88, "
        "https://doi.org/10.1002/andp.18521620505.",
        "The inverse base-10 absorbance relation is applied element-wise: $R=10^{-A}$ (or "
        "$T=10^{-A}$). With `is_percent`, the result is additionally multiplied by 100.",
        "Returning log-transformed spectra to fractional or percent reflectance/transmittance "
        "units.",
        "The formula cannot distinguish reflectance from transmittance and assumes base-10 "
        "absorbance. Large negative or positive values can overflow or underflow.",
        "`n4m.transform.signal_conversion.FromAbsorbance` wraps "
        "`n4m_transform_from_absorbance_*`; the power transform is in "
        "`signal_conversion/from_absorbance.c`. "
        "External-reference parity (project 1.5.2, parity/spectral_conversions): "
        "photobiology `A2T` within 2e-15 relative.",
        "https://doi.org/10.1002/andp.18521620505; "
        + _REPO
        + "cpp/src/core/preprocessing/signal_conversion/from_absorbance.c",
    ),
    "pp_gaussian": _entry(
        "Gaussian smoothing and derivative filtering",
        "No single canonical spectroscopic paper: this is discrete Gaussian convolution. "
        "The public reference behaviour is SciPy `gaussian_filter1d`: "
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html.",
        "A truncated discrete Gaussian of standard deviation `sigma` is convolved along each "
        "spectrum; positive `order` uses the corresponding derivative-of-Gaussian kernel. "
        "Boundary samples follow the selected extension mode and `cval`.",
        "Low-pass denoising, or smoothed derivative estimation, with a continuously tunable "
        "spectral scale.",
        "Smoothing broadens narrow bands and derivative orders amplify noise. `sigma` is in "
        "channel units, so unequal wavelength grids require resampling; boundary mode affects "
        "edge bands.",
        "`n4m.transform.smoothing.Gaussian` calls `n4m_transform_gaussian_*`; kernel generation "
        "and boundary handling are in `preprocessing/smoothing/gaussian.c`.",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html; "
        + _REPO
        + "cpp/src/core/preprocessing/smoothing/gaussian.c",
    ),
    "pp_haar": _entry(
        "Single-level Haar discrete wavelet transform",
        "Haar (1910), *Zur Theorie der orthogonalen Funktionensysteme*, Mathematische "
        "Annalen 69, 331–371, https://doi.org/10.1007/BF01456326.",
        "Adjacent sample pairs are projected onto the Haar scaling and wavelet filters, "
        "producing approximation $(x_{2j}+x_{2j+1})/\\sqrt2$ and detail "
        "$(x_{2j}-x_{2j+1})/\\sqrt2$ coefficients under the configured endpoint convention.",
        "Compact separation of coarse spectral shape and one-channel-scale detail.",
        "Haar is discontinuous and shift-sensitive; it can represent smooth bands less "
        "efficiently than longer wavelets. Odd-length boundary behaviour must be considered.",
        "`n4m.transform.wavelet.Haar` wraps `n4m_transform_haar_*`; the single-level native "
        "transform is in `preprocessing/wavelets/haar.c`.",
        "https://doi.org/10.1007/BF01456326; "
        + _REPO
        + "cpp/src/core/preprocessing/wavelets/haar.c",
    ),
    "pp_iasls": _entry(
        "Improved asymmetric least-squares baseline correction (IAsLS)",
        "He, Zhang, Liu, Huang, He, Xie, Wu & Du (2014), *Baseline correction for Raman spectra using "
        "an improved asymmetric least squares method*, Analytical Methods 6(12), 4402–4407, "
        "https://doi.org/10.1039/C4AY00068D.",
        "IAsLS minimizes $\\sum_i w_i^2(y_i-z_i)^2+\\lambda\\|D_2z\\|^2+\\lambda_1\\|D_1(y-z)\\|^2$, which "
        "adds a first-difference fidelity term controlled by `lam_1` to AsLS. The initial weights "
        "come from a polynomial fit of order `polyorder` ($w=p$ above it, $1-p$ below); each "
        "iteration solves $(\\mathrm{diag}(w^2)+\\lambda "
        "D_2^TD_2+\\lambda_1D_1^TD_1)z=w^2y+\\lambda_1D_1^TD_1y$, resets $w=p$ where $y>z$ and $1-p$ "
        "otherwise, and stops when the relative L2 change of the weights is below `tol` or after "
        "`max_iter + 1` solves. Only the second-difference order (`diff_order=2`) is implemented.",
        "Baseline correction when ordinary AsLS leaves peak-dependent distortion and a "
        "derivative-aware smoothness term is useful.",
        "The result is sensitive to two penalties, asymmetry, polynomial order, and stopping "
        "criteria. Published IAsLS variants differ, so this page describes the shipped kernel. For "
        "large $\\lambda$ the penalty system is ill-conditioned (condition number up to 2e8 for the "
        "Whittaker systems measured): against the primary reference even lam 100 is 5 to 27 budget "
        "units apart, and the difference is solver rounding, not a different algorithm (see below).",
        "`n4m.transform.baseline.IAsLS` uses `n4m_transform_iasls_*`; the polynomial initialization "
        "and weighted solve are in `preprocessing/baselines/iasls.c`. Primary reference: Python "
        "`pybaselines.Baseline.iasls` (pybaselines 1.2.1, D. Erb, established package; He et al. "
        "weights, `lam_1` first-difference term), with `lam`, `p`, `lam_1`, `max_iter` and `tol` "
        "mapped one-to-one; pybaselines fixes the initial polynomial order at 2, so a native "
        "`polyorder` other than 2 is not covered. R baseline has no IAsLS (`baseline::irls` is a "
        "different method). At lam 5000, p 0.02, lam_1 1e-4 the max abs difference is 2.4e-9, 2.3e-10 "
        "and 4.7e-9 on the three campaign scenarios (budget ratios 35, 160 and 290, atol 1e-12 + rtol "
        "1e-10); at lam 100 it is 7.3e-11, 1.2e-11 and 8.4e-11 (ratios 27, 5 and 5.4). An "
        "exact-arithmetic replay (60 digits) of the first row of pls-normal-tall-v1 (5 solves, "
        "condition number 2e8) places the native 1.7e-9 and pybaselines 4.1e-9 from the exact "
        "solution: both follow the same weight trajectory and differ by rounding, so no independent "
        "double-precision solver meets the budget here. Parity test: "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_whittaker_baselines_at_the_campaign_penalty_are_limited_by_conditioning`.",
        "https://doi.org/10.1039/C4AY00068D; https://pypi.org/project/pybaselines/; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/iasls.c",
    ),
    "pp_icoshift_align": _entry(
        "Interval correlation optimized shifting (icoshift)",
        "Savorani, F., Tomasi, G. & Engelsen, S. B. (2010), *icoshift: A versatile tool for the "
        "rapid alignment of 1D NMR spectra*, Journal of Magnetic Resonance 202(2), 190–202, "
        "https://doi.org/10.1016/j.jmr.2009.11.012.",
        "The axis is cut into consecutive intervals of `interval_size` channels, the remainder "
        "forming a shorter last interval. In each interval, every row x and the reference "
        "segment t are compared at the integer shifts k = −`max_shift` … `max_shift` by the "
        "zero-padded cross-product Σ_j x[j+k]·t[j] over the indices inside the interval (the "
        "FFT cross-correlation of the authors' code, whose division by the segment norms does "
        "not change the maximiser). The first maximum is kept (the most negative shift on a tie; "
        "an all-zero segment gives −`max_shift`), and the segment becomes y[j] = x[clamp(j+k)]: "
        "the content moves by k channels and the vacated edge repeats the last point. Intervals "
        "and rows are independent and the output keeps the input grid.",
        "Fast correction of piecewise-constant local channel shifts when peak order is stable.",
        "This implements the authors' fixed-interval mode with a user-defined integer maximum "
        "shift and previous-point filling; the automatic shift search, coshift pre-alignment, "
        "NaN filling and reference-window options of icoshift 3.0 are not offered. An interval "
        "of `max_shift` channels or fewer, the last one included, is refused, as in the authors' "
        "code. Independent intervals may create seams and weak intervals yield unstable "
        "correlations. Methods releases before 1.7.0 scored the mean-centred, edge-replicated "
        "window with the opposite shift sign and differ from this definition.",
        "`n4m.transform.alignment.IcoshiftAlignment` and the generic role use "
        "`n4m_transform_icoshift_align_*`; the interval search is in "
        "`cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1016/j.jmr.2009.11.012; "
        "https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip; "
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_imodpoly": _entry(
        "Improved modified-polynomial baseline correction (IModPoly)",
        'Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003'
        ". It improves the modified polynomial fit (see ModPoly: "
        'Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518'
        "; "
        'Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009'
        "). The record was checked against Crossref.",
        "The defaults follow Zhao et al. (Fig. 2, Eqs. 1–3). With $O_0$ the input spectrum, a polynomial $P_i$ of "
        "order `polyorder` is fitted to $O_{i-1}$, the residual is $R_i=O_{i-1}-P_i$ and "
        "$\\mathrm{DEV}_i=\\sqrt{\\sum(R_i-\\bar R_i)^2/n}$. In the first iteration only, the points with "
        "$O_0>P_1+\\mathrm{DEV}_1$ are removed from all following rounds of fitting (`mask_initial_peaks`; "
        "\"peak removal is limited to the first iteration only\"); $\\mathrm{DEV}_i$ is then taken over the "
        "retained points (`deviation_points = \"retained\"`). Each iteration reconstructs "
        "$O_i=\\min(O_{i-1},P_i+\\mathrm{DEV}_i)$ and the loop stops when "
        "$|\\mathrm{DEV}_i-\\mathrm{DEV}_{i-1}|/\\mathrm{DEV}_i<$ `tol`, 5 % in the paper (default 0.05), or "
        "after `max_iter` iterations. The output is $O_0$ minus the final polynomial evaluated on every position.",
        "Automatic subtraction of smooth fluorescence backgrounds under positive Raman-like bands, "
        "including noisy spectra.",
        "Polynomial order controls bias and edge behaviour; broad or negative peaks violate the clipping model. A "
        "peak removal that leaves fewer than `polyorder` + 1 points is refused. pybaselines `imodpoly` cites Zhao "
        "et al. but departs from the paper without saying so (`parity/discrepancy_register.json`): its default "
        "`tol` is 1e-3 instead of 5 %, and with `mask_initial_peaks` it takes DEV over every point, the removed "
        "peak points included, while it fits only the retained points. To compare with it the native adapts to "
        "these choices through `deviation_points = \"all\"` and `tol = 1e-3`. On the campaign scenarios the "
        "paper default differs from the pybaselines default by up to 0.010 on spectra "
        "(pls-reflectance-wide-v1) and 0.11 to 0.55 on the non-spectral scenarios. Its `use_original` and "
        "`num_std` options are not offered: their defaults are the paper's rules. Methods releases before 1.7.0 "
        "applied no peak removal and stopped at 1e-3 (the ABI 1.0 `n4m_transform_imodpoly_create`).",
        "`n4m.transform.baseline.IModPoly` and the generic role use `n4m_transform_imodpoly_create_v2` (ABI 2.29) "
        "with `mask_initial_peaks` and `deviation_points`; the peak removal, reconstruction and convergence rules "
        "are in `preprocessing/baselines/imodpoly.c`. Parity is measured only through the compatibility options. "
        "Primary reference: Python `pybaselines.Baseline.imodpoly` (pybaselines 1.2.1, D. Erb, established "
        "package; `num_std=1`) against `deviation_points = \"all\"`, `tol = 1e-3`, `mask_initial_peaks` true and "
        "false: order 2, 250 iterations on the three campaign scenarios, max abs difference 1.2e-14, inside the "
        "budget (atol 1e-12 + rtol 1e-10). R baseline has no IModPoly. The paper rule has no published "
        "implementation to compare with. Parity test: "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.",
        "https://doi.org/10.1366/000370207782597003; https://doi.org/10.1366/000370203322554518; "
        "https://doi.org/10.1016/j.chemolab.2005.08.009; https://pypi.org/project/pybaselines/; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/imodpoly.c",
    ),
    "pp_kbins_disc": _entry(
        "Per-feature integer k-bin discretization",
        "No single canonical paper: this is uniform or empirical-quantile scalar "
        "quantization. Scikit-learn documents the corresponding estimator at "
        "https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html.",
        "Fit computes `n_bins + 1` edges independently for every column, either equally "
        "spaced between its extrema or at empirical quantiles. Transform replaces each value "
        "by the integer bin index selected by those stored edges.",
        "Robust coarse encoding for threshold models or exploratory analyses where continuous "
        "amplitude resolution is unnecessary.",
        "Quantization discards within-bin information; quantile edges can collapse with ties "
        "and all edges are training-data dependent. It is rarely appropriate before models "
        "that exploit smooth spectral geometry. Fit refuses NaN and infinite values; "
        "transform refuses NaN.",
        "`n4m.transform.resampling.IntegerKBinsDiscretizer` calls "
        "`n4m_transform_kbins_discretizer_*`; fitting and integer encoding are in "
        "`resampling/kbins_discretizer.c`.",
        "https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html; "
        + _REPO
        + "cpp/src/core/preprocessing/resampling/kbins_discretizer.c",
    ),
    "pp_kubelka_munk": _entry(
        "Kubelka–Munk remission transform",
        "Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für "
        "Technische Physik 12, 593–601; English translation: "
        "https://doi.org/10.1002/col.5080010404.",
        "Fractional reflectance $R$ is converted element-wise to the infinite-layer remission "
        "function $F(R)=(1-R)^2/(2R)$. Percent input is divided by 100 first and the "
        "denominator is guarded by `epsilon`.",
        "Linearizing diffuse-reflectance measurements of optically thick scattering samples "
        "under the Kubelka–Munk assumptions.",
        "The two-flux, infinite-thickness, homogeneous-sample assumptions often fail. Values "
        "near zero explode, and specular reflection or finite thickness invalidates the "
        "physical interpretation.",
        "`n4m.transform.signal_conversion.KubelkaMunk` wraps "
        "`n4m_transform_kubelka_munk_*`; the guarded formula is in "
        "`signal_conversion/kubelka_munk.c`. "
        "External-reference parity (project 1.5.2, parity/spectral_conversions): "
        "mdatools `prep.ref2km` within 4e-14 absolute. The SSE2 (x86-64) path "
        "evaluates the equivalent 0.5/R - 1 + 0.5R, whose relative error grows as R "
        "approaches 1 (about 3e-12 near F = 1e-4; absolute error stays below 1e-14), "
        "while other targets such as WASM evaluate the literal form. The qualification "
        "also runs the stock `mdatools::prep.ref2km` in both modes (the R SDK on each "
        "scope's exact dataset, and a standalone stock R call next to the native probe). "
        "It has no `epsilon` form, so the declared epsilon is applied as the named "
        "physical-domain step `epsilon_clip` (reflectance clipped to "
        "$[\\epsilon,1-\\epsilon]$) before the unchanged stock call, the same adapter "
        "file in both modes, while the n4m role receives the raw input and the epsilon. "
        "The raw stock default on a scope whose epsilon clips stays a separate, "
        "failing external-behaviour variant.",
        "https://doi.org/10.1002/col.5080010404; "
        + _REPO
        + "cpp/src/core/preprocessing/signal_conversion/kubelka_munk.c",
    ),
    "preprocessing_signal_conversion_from_kubelka_munk": _entry(
        "Inverse Kubelka–Munk remission function",
        "Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für "
        "Technische Physik 12, 593–601; English translation: "
        "https://doi.org/10.1002/col.5080010404.",
        "The remission function $F=(1-R)^2/(2R)$ is inverted on $R\\in(0,1]$: $R$ is the "
        "smaller root of $R^2-2(1+F)R+1=0$, evaluated as $R=1/(1+F+\\sqrt{F(F+2)})$, which "
        "avoids the cancellation of $1+F-\\sqrt{F(F+2)}$ for large $F$. `is_percent` scales "
        "the output by 100.",
        "Returning Kubelka–Munk spectra to diffuse reflectance, for example before computing "
        "apparent absorbance log(1/R) for software that expects it.",
        "Only the infinite-layer two-flux model is inverted; its physical assumptions are "
        "those of the forward transform. Negative $F$ has no reflectance and gives NaN, NaN "
        "propagates and $F=+\\infty$ gives $R=0$. A forward transform that clamped $R$ to "
        "$[\\epsilon,1-\\epsilon]$ is not undone.",
        "The native `preprocessing.signal_conversion.from_kubelka_munk` transformer is exposed "
        "as FromKubelkaMunk through the generated Python and JS roles and as "
        "n4m_from_kubelka_munk in R, with width-only WTD1 state. The color-matching-ml "
        "profile clamps negative K/S to zero and evaluates the direct subtracted radical. "
        "The historical bracketing solve is a development check of the reciprocal formula.",
        "https://doi.org/10.1002/col.5080010404; "
        + _REPO
        + "cpp/src/core/preprocessing/signal_conversion/reference_conversions.cpp; "
        + _REPO
        + "parity/spectral_conversions/generate.py",
    ),
    "preprocessing_signal_conversion_reflectance_from_references": _entry(
        "Reflectance or transmittance from sample, white and dark spectra",
        "Milton, Schaepman, Anderson, Kneubühler & Fox (2009), *Progress in field "
        "spectroscopy*, Remote Sensing of Environment 113, S92–S109, "
        "https://doi.org/10.1016/j.rse.2007.08.001.",
        "Per band, $R=s\\,(X-D)/(W-D)$ with $X$ the sample signal, $W$ the white (or "
        "reference-panel radiance) spectrum, $D$ the optional dark spectrum and $s=100$ when "
        "`as_percent`. The same ratio gives transmittance against a blank reference. White "
        "and dark are parameters of the input width.",
        "Computing reflectance or transmittance from raw spectrometer counts when the file "
        "stores the sample, white and dark spectra (AvaSoft, OceanView, ASD, Spectral "
        "Evolution, SVC), for example before log(1/R) or Kubelka–Munk.",
        "The counts must share integration time, averaging and gain, or be normalized "
        "(radiance, normalized DN); the method does not rescale them. Bands whose $W-D$ is "
        "not a finite positive number give NaN; bands with a reference at noise level give "
        "meaningless ratios. No panel calibration, nonlinearity, stray-light or detector "
        "splice correction is applied (see SpliceCorrection).",
        "The native `preprocessing.signal_conversion.reflectance_from_references` transformer "
        "is exposed as ReflectanceFromReferences in Python and JS and as "
        "n4m_reflectance_from_references in R. The qualification tools can compare "
        "matched sample, white and dark inputs with independent R readers and vendor output.",
        "https://doi.org/10.1016/j.rse.2007.08.001; "
        + _REPO
        + "cpp/src/core/preprocessing/signal_conversion/reference_conversions.cpp; "
        + _REPO
        + "parity/spectral_conversions/vendor_check.py",
    ),
    "preprocessing_signal_conversion_component_mixture": _entry(
        "Spectra of mixtures from Voigt bands",
        "Al Azah, M. and Chandler-Wilde, S. N. (2021). Computation of the complex error function using modified "
        "trapezoidal rules. SIAM Journal on Numerical Analysis 59(5), 2346-2367. "
        "[DOI](https://doi.org/10.1137/20M1373037). The Voigt profile with the parameters of "
        "[SciPy](https://doi.org/10.1038/s41592-019-0686-2). Cross-check with the HITRAN tools: Kochanov, R. V. et al. "
        "(2016). Journal of Quantitative Spectroscopy and Radiative Transfer 177, 15-30. "
        "[DOI](https://doi.org/10.1016/j.jqsrt.2016.03.005).",
        "Multiply the concentrations of each sample by the spectra of the components. Each spectrum is a sum of "
        "Voigt bands with a given height or area.",
        "Spectra of known composition for teaching, tests and simulation.",
        "No interaction between components and no scattering. Results on simulated spectra do not show that a model works "
        "on measured ones.",
        "The kernel computes the component spectra when it is fitted. The state holds the bands and the axis, and the "
        "fit result gives the axis and the component spectra.",
        _REPO + "cpp/src/core/preprocessing/signal_conversion/component_mixture.cpp; "
        + _REPO + "parity/synthesis_reference.py; "
        + _REPO + "bindings/python/tests/test_synthesis_references.py",
    ),
    "preprocessing_signal_conversion_to_atr": _entry(
        "Attenuated total reflection absorbance",
        "Harrick, N. J. and du Pré, F. K. (1966). Effective thickness of bulk materials and of thin films for internal "
        "reflection spectroscopy. Applied Optics 5(11), 1739-1743. [DOI](https://doi.org/10.1364/AO.5.001739). Exact "
        "reflectance: Byrnes, S. J. (2016). Multilayer optical calculations. [arXiv](https://arxiv.org/abs/1603.02720).",
        "Multiply each channel by the effective thickness of the evanescent wave, proportional to the wavelength, over "
        "the path of the transmission spectrum.",
        "Comparison of transmission and ATR spectra of a thick sample in contact with the crystal.",
        "First order in the absorption, with one constant index for the sample. Strong bands distort real ATR spectra. "
        "Settings without total reflection are refused.",
        "The fit needs the axis in nm. The state holds the axis and the geometry.",
        _REPO + "cpp/src/core/preprocessing/signal_conversion/attenuated_total_reflection.cpp; "
        + _REPO + "parity/synthesis_reference.py; "
        + _REPO + "bindings/python/tests/test_synthesis_references.py",
    ),
    "preprocessing_signal_conversion_splice_correction": _entry(
        "Detector splice (jump) correction",
        "Hueni & Bialek (2017), *Cause, effect, and correction of field spectroradiometer "
        "interchannel radiometric steps*, IEEE Journal of Selected Topics in Applied Earth "
        "Observations and Remote Sensing 10(4), 1542–1551, "
        "https://doi.org/10.1109/JSTARS.2016.2625043.",
        "The axis is cut into detector segments at `splices` (the first band of each "
        "following detector). Segments are corrected outward from `reference_segment`: the "
        "mean level of the bands within `window` axis units of the splice on the corrected "
        "neighbour's side is matched by the segment's own mean level, by their ratio "
        "(multiplicative) or difference (additive); `window` 0 uses the two adjacent bands. "
        "With `taper`, the correction decreases linearly with wavelength from full at the "
        "splice to none at the far end of the segment.",
        "Removing interchannel steps of multi-detector field spectroradiometers (ASD, "
        "Spectral Evolution, SVC) after reflectance is computed from raw spectra.",
        "An empirical level match: it does not model the temperature-dependent detector "
        "response that causes the steps, and it trusts the reference detector. Vendor "
        "software may blend overlapping detectors differently (Spectral Evolution DARWin "
        "output differs by up to a few percent reflectance near the splices). A segment "
        "whose factor is not finite, and the segments beyond it, are NaN.",
        "The native `preprocessing.signal_conversion.splice_correction` transformer is "
        "exposed as SpliceCorrection in Python and JS and as n4m_splice_correction in R; "
        "its state is the source axis (project 1.5.2, ABI 2.24.0 unchanged). "
        "External-reference parity: identical to specdal `jump_correct` (additive, every "
        "reference segment) and within 4e-16 relative of spectrolab `match_sensors` "
        "(multiplicative, tapered).",
        "https://doi.org/10.1109/JSTARS.2016.2625043; "
        + _REPO
        + "cpp/src/core/preprocessing/signal_conversion/splice_correction.cpp; "
        + _REPO
        + "parity/spectral_conversions/generate.py",
    ),
    "pp_local_centering": _entry(
        "Source-to-target local centering",
        "No unique canonical paper: this is a mean-shift domain-adaptation rule, fully "
        "specified by the implementation.",
        "Fit computes feature means $\\mu_s$ and $\\mu_t$ from source and target calibration "
        "sets. A source row is transferred as $x-\\mu_s+\\mu_t$, matching first moments while "
        "leaving covariance and higher-order structure unchanged.",
        "Correcting simple additive instrument or batch shifts when source and target samples "
        "share aligned wavelength columns.",
        "Only mean shift is corrected. Target means estimated from few or nonrepresentative "
        "samples are noisy, and using evaluation target data during fit causes leakage.",
        "`n4m.transform.scatter.LocalCentering` calls `n4m_transform_local_centering_*`; the "
        "paired-domain state and affine shift are in `cpp/src/c_api/c_api_advanced.cpp`.",
        _REPO + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_localized_msc": _entry(
        "Localized moving-window multiplicative scatter correction",
        "No single paper canonically defines this implementation. It is a moving-window "
        "extension of Geladi, MacDougall & Martens (1985), "
        "https://doi.org/10.1366/0003702854248656.",
        "At each wavelength, a local window is regressed on the corresponding reference "
        "window to obtain an intercept and slope; the center value is corrected by those "
        "local coefficients. The fitted reference is either supplied or learned from the "
        "training mean.",
        "Correcting scatter whose offset or gain changes gradually across the wavelength axis.",
        "Local regressions become unstable in flat windows or with small windows; `eps` only "
        "guards degeneracy. Moving coefficients can distort broad bands and require a stable "
        "reference.",
        "`n4m.transform.scatter.LocalizedMSC` wraps `n4m_transform_localized_msc_*`; the local "
        "regressions are in `cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1366/0003702854248656; "
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_log": _entry(
        "Element-wise logarithmic transform",
        "No canonical paper: this is the mathematical logarithm with an implementation-defined "
        "offset policy.",
        "Transform evaluates $\\log_b(x+c)$, using the natural logarithm when `base=0`. With "
        "`auto_offset`, fit chooses an offset that moves the training minimum to at least "
        "`min_value`; the same offset is reused on later data.",
        "Compressing right-skewed positive intensities or expressing multiplicative changes on "
        "an additive scale.",
        "Nonpositive shifted values are invalid. A data-derived offset changes interpretation "
        "and must be fit without leakage; logs are not interchangeable with physical "
        "absorbance unless the correct sign and base are used.",
        "`n4m.transform.scaling.LogTransform` uses `n4m_transform_log_transform_*`; offset "
        "fitting and base conversion are in `preprocessing/scaling/log_transform.c`.",
        _REPO + "cpp/src/core/preprocessing/scaling/log_transform.c",
    ),
    "pp_lsnv": _entry(
        "Local standard normal variate (LSNV)",
        "No single canonical paper defines this sliding-window variant. It locally applies "
        "the SNV concept of Barnes, Dhanoa & Lister (1989), "
        "https://doi.org/10.1366/0003702894202201.",
        "For each wavelength, LSNV computes the mean and standard deviation in a centered "
        "window of the same spectrum and standardizes the center sample. The population "
        "variance is evaluated with centered differences. A constant window produces zero. "
        "Reflect, edge, or constant padding supplies the boundary values.",
        "Removing wavelength-dependent local offset and scale variation that one global SNV "
        "cannot represent.",
        "It can suppress broad chemical bands and amplify noise where local variance is small. "
        "Window width and padding materially affect the output, especially near edges.",
        "`n4m.transform.scatter.LSNV` calls `n4m_transform_local_snv_*`; rolling statistics "
        "and padding modes are implemented in `preprocessing/scatter/local_snv.c`.",
        "https://doi.org/10.1366/0003702894202201; "
        + _REPO
        + "cpp/src/core/preprocessing/scatter/local_snv.c",
    ),
    "pp_modpoly": _entry(
        "Modified-polynomial baseline correction (ModPoly)",
        'Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518'
        " (the default, `reference_spectrum = \"original\"`) and "
        'Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009'
        " (`reference_spectrum = \"previous\"`). The improved variant of "
        'Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003'
        " is IModPoly. The three records were checked against Crossref.",
        "A least-squares polynomial of order `polyorder` is fitted to the working spectrum, the working spectrum "
        "is clipped to the fit and fitted again. The defaults follow the papers. "
        "Lieber and Mahadevan-Jansen (`original`): fit points higher than the input spectrum are \"reassigned to "
        "the original intensity\", $s_k=\\min(p_k,y_0)$, and $p_{k+1}$ is fitted to $s_k$; the paper stops "
        "\"when there are no longer any data points in the fit curve that require reassignment\" and adds that "
        "\"the filtering process can also be halted if there is convergence in the number of data points affected "
        "by each iteration, as determined by a standard root test for convergence\" (p. 1364). With "
        "`stop_rule = \"paper\"` the native stops when no fit point lies above $y_0$ or when the number $c_k$ of "
        "such points equals $c_{k-1}$. This is an interpretation: the root test applied to the integer sequence "
        "$d_k=|c_k-c_{k-1}|$ passes, $d_k^{1/k}<1$, only when $d_k=0$; `tol` is not used. "
        "Gan, Ruan and Mo (`previous`, Step 3 and Eq. 6): $b_k$ is fitted to $y_{k-1}$, "
        "$y_k=\\min(y_{k-1},b_k)$, and the loop stops when "
        "$\\lVert b_k-b_{k-1}\\rVert/\\lVert b_{k-1}\\rVert<$ `tol` (0.001 in the paper) with $b_0=y_0$. "
        "Each loop is capped at `max_iter` clippings; the output is $y_0$ minus the last fit.",
        "Subtracting smooth fluorescence from spectra containing mostly positive, relatively narrow "
        "peaks.",
        "Broad peaks can be clipped into the baseline and high polynomial orders are unstable at edges. "
        "Negative bands violate the one-sided clipping assumption. The reference packages cite these papers but "
        "implement other stop rules; to compare with them the native adapts to their choices through "
        "compatibility options. Divergences, none announced by the packages (`parity/discrepancy_register.json`): "
        "R `baseline::modpolyfit` cites Lieber and Mahadevan-Jansen and clips like them, but stops when "
        "$\\sum_i|s_{k,i}-s_{k-1,i}|/|s_{k-1,i}|<$ `tol` or after `rep` iterations and returns the fit of the "
        "previous working spectrum (native `stop_rule = \"spectrum_change\"`); pybaselines `modpoly(use_original="
        "True)`, attributed to Lieber and Mahadevan-Jansen, stops on the relative change of the baseline from the "
        "first fit (native `stop_rule = \"baseline_change\"`); the pybaselines default, attributed to Gan et al., "
        "starts its test at the second fit where Gan et al. test the first fit against $b_0=y_0$; and the "
        "pybaselines notes describe Gan et al. as a slight modification of Lieber and Mahadevan-Jansen, whereas Gan "
        "et al. do not cite that paper and clip against the previous iterate. On the campaign scenarios the paper "
        "default differs from `modpolyfit` by up to 0.023 on spectra (pls-reflectance-wide-v1) and by about 2 on "
        "the non-spectral scenarios; the Gan rule equals the pybaselines default there. Methods releases before "
        "1.7.0 used the previous-spectrum clip with the pybaselines stop only (the ABI 1.0 "
        "`n4m_transform_modpoly_create`).",
        "`n4m.transform.baseline.ModPoly` and the generic role use `n4m_transform_modpoly_create_v2` "
        "(ABI 2.29) with `reference_spectrum` and `stop_rule`; clipping and polynomial fitting (Householder QR on "
        "positions mapped to $[-1,1]$) are in `preprocessing/baselines/modpoly.c`. Parity is measured only through "
        "the compatibility options. Primary reference: R `baseline::baseline(method = 'modpolyfit')` (baseline "
        "1.3-7, Liland & Mevik) against `reference_spectrum = \"original\"` with `stop_rule = "
        "\"spectrum_change\"`, `degree` = `polyorder` and `rep` = `max_iter`: three scenarios at order 2 (250 "
        "iterations), 4 and 5 (100 iterations) at tol 1e-3 and at a fixed 30 iterations, max abs difference "
        "5.5e-13, inside the budget (atol 1e-12 + rtol 1e-10). Secondaries: pybaselines 1.2.1 `Baseline.modpoly` "
        "with `use_original=True` against `original` with `stop_rule = \"baseline_change\"` (equivalent, max "
        "8.0e-13), and its default `use_original=False` against `previous` with `stop_rule = "
        "\"baseline_change\"` (equivalent for orders up to 5, max 7.9e-13; order 6 at tol 1e-6 reaches 1.9 times "
        "the budget through conditioning). The paper stop rules have no published implementation to compare with. "
        "Parity tests: "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_modpoly_original_rule_matches_baseline_modpolyfit` "
        "and `::test_baselines_match_pybaselines_within_the_budget`.",
        "https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; "
        "https://CRAN.R-project.org/package=baseline; https://pypi.org/project/pybaselines/; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/modpoly.c",
    ),
    "pp_msc": _entry(
        "Multiplicative scatter correction (MSC)",
        "Geladi, MacDougall & Martens (1985), *Linearization and Scatter-Correction for Near-Infrared "
        "Reflectance Spectra of Meat*, Applied Spectroscopy 39(3), 491–500, "
        "https://doi.org/10.1366/0003702854248656.",
        "Fit stores the training mean reference $r$. Each row is fit as $x_i=a_i+b_i r+e_i$ by "
        "ordinary least squares and corrected to $(x_i-a_i)/b_i$, removing row-wise additive and "
        "multiplicative scatter.",
        "Diffuse-reflectance calibration where particle size or path length mainly changes offset and "
        "scale.",
        "MSC assumes a linear relation to a representative reference and becomes unstable when the "
        "fitted slope is near zero; n4m refuses a row with a numerically zero slope. "
        "Training-reference estimation must stay within folds, and chemical variation correlated with "
        "scatter can be altered. The primary reference, R `prospectr::msc` (0.2.8) with "
        "`ref_spectrum` set to the calibration mean, has a documented precision limit: its compiled "
        "`get_msc_coeff` regresses each row on the reference and R then subtracts the offset and "
        "divides by the slope, so under a large calibration offset (+500 on a reference with standard "
        "deviation 0.19, condition number about 1.4e6) it differs from a centred two-pass "
        "least-squares solve and from a QR solve by 6.1e-8, where n4m differs by 2.3e-13 and 8.1e-11. "
        "That offset case is outside the agreement domain below, and the tolerance is not widened for "
        "it.",
        "`n4m.transform.scatter.MSC` uses `n4m_transform_msc_*`; reference fitting and row-wise OLS "
        "correction are in `preprocessing/scatter/msc.c`. Primary reference: R `prospectr::msc` "
        "(prospectr 0.2.8, A. Stevens and L. Ramirez-Lopez, established package) with the calibration "
        "mean as reference spectrum: max abs difference 6.5e-12 (worst budget ratio 0.047, atol 1e-12 "
        "+ rtol 1e-10) on the three campaign scenarios. Secondary references: R `pls::msc` (pls "
        "2.8-5, K. H. Liland, B.-H. Mevik and R. Wehrens), `equivalent` (7.8e-12, ratio 0.057); NumPy "
        "mean with SciPy `lstsq` (LAPACK `gelsd`, the former primary), `equivalent`. Parity tests: "
        "`benchmarks/cross_binding/tests/test_published_references_scatter.py::test_msc_matches_prospectr_msc`, "
        "`benchmarks/cross_binding/tests/test_published_references_scatter.py::test_msc_matches_pls_msc` "
        "and `bindings/python/tests/test_catalog_preprocessing_references.py`.",
        "https://doi.org/10.1366/0003702854248656; https://CRAN.R-project.org/package=prospectr; "
        "https://CRAN.R-project.org/package=pls; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/msc.c",
    ),
    "pp_normalize": _entry(
        "Column-wise normalization",
        "No canonical paper: the default is column L2 normalization; a non-default feature "
        "range selects column-wise min–max scaling. The source defines this mode switch.",
        "With the default range `(-1, 1)`, every column is divided by "
        "$\\sqrt{\\sum_i X_{ij}^2}$. If either range endpoint is changed, each column is instead "
        "mapped affinely from its observed minimum and maximum to the requested interval.",
        "Equalizing feature magnitudes before algorithms sensitive to Euclidean scale, or "
        "mapping every wavelength to a prescribed numeric range.",
        "The transformer role retains calibration statistics. The stateless ABI computes "
        "statistics per batch. A denominator below ten times binary64 machine epsilon "
        "becomes one. Zero columns stay zero in L2 mode. Constant columns map to the "
        "lower bound on calibration in range mode. The primary references are scikit-learn "
        "1.9.1 normalize(axis=0) and MinMaxScaler, respectively.",
        "`n4m.transform.scaling.Normalize` wraps `n4m_transform_normalize_*`; the exact "
        "default-mode branch is in `preprocessing/scaling/normalize.c`.",
        _REPO + "cpp/src/core/preprocessing/scaling/normalize.c",
    ),
    "pp_norris_williams": _entry(
        "Norris–Williams segment-gap derivative",
        "Norris & Williams (1984), *Optimization of mathematical treatments of raw "
        "near-infrared signal in the measurement of protein in hard red spring wheat*, "
        "Cereal Chemistry 61, 158–165 (bibliographic record: "
        "https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/61_158.pdf).",
        "Each row is first averaged in non-overlapping or sliding segments of length "
        "`segment`; first or second finite differences are then taken between segment means "
        "separated by `gap`, scaled by `delta`. Smoothing precedes differentiation.",
        "Traditional NIR pretreatment for attenuating noise while removing offsets or linear "
        "background and sharpening broad bands.",
        "Segment and gap are channel counts and assume a uniform grid. The output loses edge "
        "positions, large gaps blur narrow bands, and differentiation still amplifies residual "
        "noise.",
        "`n4m.transform.smoothing.NorrisWilliams` uses "
        "`n4m_transform_norris_williams_*`; segment averaging and gap derivatives are in "
        "`preprocessing/derivatives/norris_williams.c`.",
        _REPO + "cpp/src/core/preprocessing/derivatives/norris_williams.c; "
        "https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/61_158.pdf",
    ),
    "pp_osc": _entry(
        "Orthogonal signal correction (O-PLS orthogonal filter)",
        "Trygg & Wold (2002), *Orthogonal projections to latent structures (O-PLS)*, Journal of "
        "Chemometrics 16(3), 119–128, https://doi.org/10.1002/cem.695. The earlier orthogonal signal "
        "correction of Wold, Antti, Lindgren & Öhman (1998), *Orthogonal signal correction of "
        "near-infrared spectra*, Chemometrics and Intelligent Laboratory Systems 44(1–2), 175–185, "
        "https://doi.org/10.1016/S0169-7439(98)00109-9, is the historical method; it is not the "
        "algorithm implemented here.",
        "For a univariate response $y$, with $X$ and $y$ centred and scaled when `scale=True`, the "
        "predictive weight is $w=X^{T}y/\\lVert X^{T}y\\rVert$. Each orthogonal component takes the "
        "score $t=Xw$ and loading $p=X^{T}t/(t^{T}t)$, removes the part of $p$ along $w$ to give "
        "$w_\\perp=(p-(p^{T}w)w)/\\lVert\\cdot\\rVert$, then $t_\\perp=Xw_\\perp$, "
        "$p_\\perp=X^{T}t_\\perp/(t_\\perp^{T}t_\\perp)$, and deflates $X\\leftarrow X-t_\\perp "
        "p_\\perp^{T}$. The weights and loadings of the retained components are stored; a new row is "
        "deflated by the same sequence ($t_\\perp=xw_\\perp$, $x\\leftarrow x-t_\\perp p_\\perp$) and "
        "returned on the input scale. At most $\\min(n_{features}-1,\\,n_{samples}-2)$ components are "
        "fitted, and fitting stops early when a direction vanishes.",
        "Supervised removal of structured spectral variation known to be unrelated to the calibration "
        "target.",
        "OSC uses the response and therefore must be fit inside every validation fold. If the "
        "calibration set is small or confounded, it can remove transferable analyte signal; "
        "component count needs validation. With `scale=True` the columns of $X$ and $y$ are "
        "centred and scaled by their sample standard deviation (a deviation below 1e-10 is "
        "replaced by 1) and the corrected spectra are returned on the input scale. With "
        "`scale=False` nothing is centred or scaled, so the filter acts on the raw, uncentred "
        "matrix; pyopls with `scale=False` still centres; the direct comparison supplies both "
        "implementations the same centered calibration. A centred $X$ of rank one has no "
        "orthogonal variation: the native returns $X$ unchanged, where pyopls normalises rounding "
        "noise. The response must be univariate, a response with no covariance with $X$ is "
        "refused, and the operator is not invertible.",
        "`n4m.transform.orthogonalization.OSC` wraps `n4m_transform_osc_*`; the O-PLS component "
        "extraction and deflation are in `preprocessing/orthogonalization/osc.c`.",
        "https://doi.org/10.1002/cem.695; https://doi.org/10.1016/S0169-7439(98)00109-9; "
        "https://github.com/BiRG/pyopls; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/osc.c",
    ),
    "pp_pct_to_frac": _entry(
        "Percent-to-fraction signal conversion",
        "No canonical paper: this is exactly the unit conversion $x=x_{\\%}/100$.",
        "Every element is divided by 100 without estimating statistics or changing spectral "
        "shape.",
        "Converting percent reflectance or transmittance to the fractional scale required by "
        "absorbance and Kubelka–Munk transforms.",
        "The operator does not detect current units; applying it to fractional or absorbance "
        "data silently creates an invalid scale.",
        "`n4m.transform.signal_conversion.PercentToFraction` calls "
        "`n4m_transform_percent_to_fraction_*`; the kernel is "
        "`signal_conversion/percent_to_fraction.c`. "
        "External-reference parity (project 1.5.2, parity/spectral_conversions): "
        "astropy.units percent conversion within 2e-16 relative.",
        _REPO
        + "cpp/src/core/preprocessing/signal_conversion/percent_to_fraction.c",
    ),
    "pp_piecewise_direct_standardization": _entry(
        "Piecewise direct standardization (PDS)",
        "Bouveresse & Massart (1996), *Improvement of the piecewise direct standardisation procedure "
        "for the transfer of NIR spectra for multivariate calibration*, Chemometrics and Intelligent "
        "Laboratory Systems 32(2), 201–213, https://doi.org/10.1016/0169-7439(95)00074-7. The direct "
        "standardization it extends is Wang, Veltkamp & Kowalski (1991), *Multivariate instrument "
        "standardization*, Analytical Chemistry 63(23), 2750–2756, "
        "https://doi.org/10.1021/ac00023a016; the piecewise variant applied to NIR spectrometers is "
        "described in Wang & Kowalski (1992), *Calibration Transfer and Measurement Stability of "
        "Near-Infrared Spectrometers*, Applied Spectroscopy 46(5), 764–771, "
        "https://doi.org/10.1366/0003702924124808.",
        "For target channel $j$, the paired target values are regressed by least squares, with an "
        "intercept (`fit_intercept`) and optional `ridge`, on the source channels of the window "
        "$[j-h,\\,j+h]$ with $h=\\lfloor \\mathrm{window\\_size}/2\\rfloor$, clipped at the spectrum ends. "
        "The local coefficients form a banded transfer map applied to new source spectra.",
        "Instrument transfer when wavelength-local response differences make one dense global DS map "
        "unnecessarily flexible.",
        "Requires aligned paired standards. Window width trades locality against conditioning; edge "
        "windows differ in size and local linear maps cannot correct nonlinear detector effects. With "
        "too few pairs for a window, or a window of lower rank, the regression has the minimum norm, "
        "as in direct standardization. An even `window_size` spans `window_size + 1` channels. The agreement with the published "
        "implementation below holds for odd `window_size` and windows of at most n_pairs − 1 "
        "channels.",
        "`n4m.domain_adaptation.standardization.PiecewiseDirectStandardization` uses "
        "`n4m_domain_adaptation_piecewise_direct_standardization_*`; window regressions are "
        "implemented in `cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1016/0169-7439(95)00074-7; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_piecewise_msc": _entry(
        "Piecewise multiplicative scatter correction",
        "No single paper canonically defines this fixed-window variant. It applies the MSC "
        "model of Geladi, MacDougall & Martens (1985), "
        "https://doi.org/10.1366/0003702854248656, independently by interval.",
        "The wavelength axis is partitioned into non-overlapping windows. Within each window "
        "and row, local intercept and slope are estimated against the corresponding reference "
        "segment, and every value in that window is corrected by $(x-a)/b$.",
        "Scatter correction when gain and offset differ between broad spectral regions.",
        "Independent windows can create discontinuities and short or flat segments make slopes "
        "unstable. The reference is training-dependent and the method can remove regional "
        "chemical amplitude differences.",
        "`n4m.transform.scatter.PiecewiseMSC` wraps `n4m_transform_piecewise_msc_*`; reference "
        "fitting and segment OLS are in `cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1366/0003702854248656; "
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_piecewise_snv": _entry(
        "Piecewise standard normal variate",
        "No single paper canonically defines this interval variant. It applies the SNV "
        "normalization of Barnes, Dhanoa & Lister (1989), "
        "https://doi.org/10.1366/0003702894202201, independently by interval.",
        "The axis is partitioned into non-overlapping windows of `window_size`. Within each "
        "window, each row is centered by its local mean and divided by its local standard "
        "deviation using `ddof`, with variance floored by `eps`.",
        "Removing region-dependent scatter while preserving separation between spectral "
        "regions better than a single global SNV statistic.",
        "Window boundaries can cause jumps, and low-variance or narrow intervals amplify "
        "noise. Local normalization may erase broad analyte differences between regions.",
        "`n4m.transform.scatter.PiecewiseSNV` calls `n4m_transform_piecewise_snv_*`; the exact "
        "interval and variance rules are in `cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1366/0003702894202201; "
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_range_disc": _entry(
        "Fixed-edge range discretization",
        "No canonical paper: this is scalar quantization against user-supplied ordered edges, "
        "equivalent in concept to `numpy.digitize`: "
        "https://numpy.org/doc/stable/reference/generated/numpy.digitize.html.",
        "Every value is replaced by the integer index of the interval delimited by the stored "
        "monotonic numeric edges. Unlike k-bin discretization, no distribution statistics are "
        "learned from $X$.",
        "Applying domain-defined concentration or intensity bands consistently across datasets.",
        "Discretization loses continuous information and results depend on edge inclusion "
        "semantics. The same edges are applied to all columns and may be unsuitable for "
        "wavelengths with different scales.",
        "`n4m.transform.resampling.RangeDiscretizer` wraps "
        "`n4m_transform_range_discretizer_*`; edge validation and bin lookup are in "
        "`resampling/range_discretizer.c`.",
        "https://numpy.org/doc/stable/reference/generated/numpy.digitize.html; "
        + _REPO
        + "cpp/src/core/preprocessing/resampling/range_discretizer.c",
    ),
    "pp_resample": _entry(
        "Fixed-length normalized-axis resampling",
        "No unique canonical paper: this is piecewise-linear interpolation on normalized "
        "sample positions, matching SciPy `interp1d(kind='linear')`: "
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html.",
        "For an input of width $p$ and requested width $q$, source and destination coordinates "
        "are `linspace(0,1,p)` and `linspace(0,1,q)`. Each row is linearly interpolated; equal "
        "width is an exact copy and `-1` is identity.",
        "Making variable-width or differently sampled spectra a common feature length when "
        "physical wavelength coordinates are unavailable.",
        "Normalized positions assume matching endpoints and uniform semantic coverage. The "
        "operator ignores actual wavelengths and linear interpolation can smooth narrow bands.",
        "`n4m.transform.resampling.ResampleTransformer` uses "
        "`n4m_transform_resample_transformer_*`; the linspace and interpolation arithmetic are "
        "in `resampling/resample_transformer.c`.",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html; "
        + _REPO
        + "cpp/src/core/preprocessing/resampling/resample_transformer.c",
    ),
    "preprocessing_resampling_axis_unit_conversion": _entry(
        "Spectral axis conversion between wavelength and wavenumber",
        "IUPAC (2007), *Quantities, Units and Symbols in Physical Chemistry* (Green Book), "
        "3rd ed., section 2.7: wavenumber $\\tilde\\nu=1/\\lambda$ in vacuum; "
        "spectral densities transform with $|d\\lambda/d\\tilde\\nu|$; "
        "https://doi.org/10.1039/9781847557889.",
        "Axis values are converted between nm, µm and cm⁻¹ with the exact constants "
        "$\\tilde\\nu[\\mathrm{cm^{-1}}]=10^7/\\lambda[\\mathrm{nm}]=10^4/\\lambda[\\mu m]$ "
        "and $\\lambda[\\mathrm{nm}]=1000\\,\\lambda[\\mu m]$; columns are permuted so "
        "the converted axis is strictly ascending. Values are unchanged unless "
        "`spectral_density`, which multiplies a density per source unit by the Jacobian "
        "$|dx_{source}/dx_{target}|$ (for nm to cm⁻¹, $\\lambda^2/10^7$).",
        "Opening FT-NIR spectra recorded in cm⁻¹ in software that expects nm (or the "
        "reverse) before resampling to the target grid.",
        "Wavelengths are taken as vacuum wavelengths: no air-to-vacuum correction is applied "
        "(about 0.03 %, 0.7 nm at 2500 nm). Absorbance, reflectance, transmittance and "
        "counts are per point and must not use `spectral_density`; radiance and irradiance "
        "per unit wavelength must. The converted grid is no longer evenly spaced. Axis "
        "values must be finite, positive and distinct.",
        "The native `preprocessing.resampling.axis_unit_conversion` transformer is exposed as "
        "AxisUnitConversion in Python and JS and as n4m_axis_unit_conversion in R; its state is "
        "the source axis and the converted axis is the fit result entry `axis` (project 1.5.2, "
        "ABI 2.24.0 unchanged).",
        "https://doi.org/10.1039/9781847557889; "
        + _REPO
        + "cpp/src/core/preprocessing/resampling/axis_unit_conversion.cpp; "
        + _REPO
        + "parity/spectral_conversions/generate.py",
    ),
    "pp_resampler": _entry(
        "Wavelength-grid resampler",
        "No single canonical paper: the supported linear, nearest, and not-a-knot cubic "
        "interpolants follow SciPy interpolation semantics documented at "
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html.",
        "Fit stores a strictly increasing or strictly decreasing source wavelength grid, optional crop indices, and "
        "target bracketing. Transform evaluates each row on configured target wavelengths by "
        "linear, nearest, or not-a-knot cubic interpolation, with explicit fill/extrapolation "
        "rules.",
        "Harmonizing spectra acquired on different physical wavelength grids before transfer "
        "or modeling.",
        "Both grids must be ordered and represent the same physical coordinate. Extrapolation "
        "is poorly constrained; cubic interpolation can overshoot and resampling introduces "
        "correlated errors.",
        "`n4m.transform.resampling.Resampler` wraps `n4m_transform_resampler_*`; cached "
        "brackets and all three interpolation paths are in `resampling/resampler.c`. "
        "External-reference parity (project 1.5.2, parity/spectral_conversions): "
        "scipy `interp1d` (linear, nearest) identical and `CubicSpline` (not-a-knot) "
        "within 3e-15 relative.",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html; "
        + _REPO
        + "cpp/src/core/preprocessing/resampling/resampler.c",
    ),
    "pp_rnv": _entry(
        "Robust normal variate (RNV)",
        "Guo, Wu & Massart (1999), *The robust normal variate transform for pattern "
        "recognition with near-infrared data*, Analytica Chimica Acta 382, 87–103, "
        "https://doi.org/10.1016/S0003-2670(98)00737-5.",
        "For each row, RNV subtracts its median and divides by `k` times its median absolute "
        "deviation, according to the enabled centering/scaling flags. The default "
        "$k=1.4826$ makes MAD consistent for Gaussian scale.",
        "Scatter normalization when isolated spikes or intense bands would destabilize the "
        "mean and standard deviation used by SNV.",
        "MAD is zero for sufficiently flat or tied spectra, requiring guarded behaviour, and "
        "robust row scaling can still erase meaningful absolute intensity. It does not model "
        "wavelength-local scatter.",
        "`n4m.transform.scatter.RNV` uses `n4m_transform_robust_snv_*`; median/MAD selection "
        "and flags are implemented in `preprocessing/scatter/robust_snv.c`.",
        "https://doi.org/10.1016/S0003-2670(98)00737-5; "
        + _REPO
        + "cpp/src/core/preprocessing/scatter/robust_snv.c",
    ),
    "pp_robust_direct_standardization": _entry(
        "Trimmed robust direct standardization",
        "No single canonical paper defines this implementation. It robustifies direct "
        "standardization from Wang et al. (1991), https://doi.org/10.1021/ac00023a016, by "
        "iterative residual trimming.",
        "A global affine DS map is fit on paired spectra. After each fit, row residual norms "
        "are computed and only rows at or below `trim_quantile` are retained for the next fit, "
        "up to `max_iter`; optional ridge regularization remains active.",
        "Instrument transfer with a small proportion of mismatched or corrupted paired "
        "standards.",
        "Hard trimming can discard legitimate domain extremes and the method is not a formal "
        "high-breakdown estimator. It still assumes one global linear map and enough retained "
        "pairs to identify it. With fewer pairs than `n_features + 1`, or spectra of lower rank, "
        "it returns the minimum-norm map of `DirectStandardization` and cannot trim a pair.",
        "`n4m.domain_adaptation.standardization.RobustDirectStandardization` calls "
        "`n4m_domain_adaptation_robust_direct_standardization_*`; trimming is implemented in "
        "`cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1021/ac00023a016; "
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_rolling_ball": _entry(
        "Rolling-ball morphological baseline correction",
        "Kneen, M. A. and Annegarn, H. J. (1996), *Algorithm for fitting XRF, SEM and PIXE X-ray spectra "
        "backgrounds*, Nuclear Instruments and Methods in Physics Research Section B 109–110, "
        "209–213, https://doi.org/10.1016/0168-583X(95)00908-6.\n\n"
        "Liland, K. H., Almøy, T. and Mevik, B.-H. (2010), *Optimal Choice of Baseline Correction "
        "for Multivariate Calibration of Spectra*, Applied Spectroscopy 64(9), 1007–1016, "
        "https://doi.org/10.1366/000370210792434350.",
        "A lower morphological envelope is estimated with a structuring radius `half_window`: a "
        "minimum filter followed by a maximum filter on centred windows clipped at the array ends. "
        "When `smooth_half_window` is positive the envelope is smoothed by a centred moving average "
        "over the available window (0 disables smoothing), and the result is subtracted from the "
        "spectrum.",
        "Removing slowly varying positive backgrounds without fitting a global polynomial.",
        "The native fixed-width variant works in floating point "
        "with separately configurable morphology and smoothing radii. In the 1996 Pascal "
        "FitBack listing, SetWidth derives the half-width from channel energy and a detector "
        "peak-width model. FitBack uses that width for all three passes, restricts all "
        "windows to channels inside the spectrum, divides the smoothing sum by the number "
        "of available channels and rounds the background to integer counts. "
        "Select `preset='kneen_1996'` for variable radii across all three passes. "
        "The energy formula uses one-based channels and clips negative radii to zero. "
        "`channel_half_widths` accepts one nonnegative radius per channel. "
        "Use `radius_rule=per_channel` without the preset to return the floating-point correction.",
        "Primary R `baseline::baseline.rollingBall` 1.3-7 uses distinct running-window "
        "rules. With `preset=liland_2010` all 12 CLI and 10 strict in-n4a comparisons match. "
        "The default differs by up to 2.30 and 2.45, respectively. Secondary "
        "pybaselines 1.2.1 agrees with `edge_mode='linear_extrapolate'` over all channels "
        "in 13 CLI and 10 strict in-n4a cases (max absolute 2.67e-15 at atol 1e-12 + rtol 1e-10). "
        "The published Pascal listing is a pending CLI secondary. Its in-n4a cell is "
        "not applicable. See the discrepancy register and "
        "`benchmarks/cross_binding/model_references/rolling_ball.py`.",
        "https://doi.org/10.1016/0168-583X(95)00908-6; https://pypi.org/project/pybaselines/; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c",
    ),
    "pp_saps": _entry(
        "Score-augmented projection standardization (SAPS)",
        "No canonical publication defines this exact n4m transform. It is an internal "
        "score-augmented linear standardization inspired by projection-based calibration "
        "transfer; the source is the normative specification.",
        "Fit approximates leading source covariance eigenvectors by power iteration, computes "
        "centered source scores, appends `score_weight` times those scores to the original "
        "features, and fits a multi-output affine/ridge map to paired target spectra. Transform "
        "recomputes scores using the stored source mean and loadings before applying that map.",
        "Paired-instrument transfer where a direct linear map benefits from explicit source "
        "latent coordinates.",
        "Power iteration is fixed at 30 steps per deflated component and is not a full robust "
        "PCA solver. It requires paired equal-shape data; component count, score weight, and "
        "ridge penalty can overfit.",
        "`n4m.domain_adaptation.standardization.ScoreAugmentedProjectionStandardization` uses "
        "`n4m_transform_saps_*`; the exact augmentation and OLS/ridge fit are in "
        "`cpp/src/c_api/c_api_advanced.cpp`.",
        _REPO + "cpp/src/c_api/c_api_advanced.cpp#L356-L496",
    ),
    "pp_savgol": _entry(
        "Savitzky–Golay smoothing and differentiation",
        "Savitzky & Golay (1964), *Smoothing and Differentiation of Data by Simplified Least "
        "Squares Procedures*, Analytical Chemistry 36, 1627–1639, "
        "https://doi.org/10.1021/ac60214a047.",
        "In every positive odd or even window, a polynomial of degree `polyorder` is fit by "
        "least squares. Coefficients use the center `(window_length - 1) / 2`, which is "
        "half-integer for even windows. All modes use SciPy's convolution alignment with "
        "integer offset `window_length // 2`. The `interp` mode fills the first and last "
        "`window_length // 2` outputs by polynomial edge fits; derivatives are scaled by "
        "`delta`.",
        "Denoising while preserving polynomial peak shape, or estimating smoothed first and "
        "second derivatives.",
        "Require `window_length >= 1`, `0 <= polyorder < window_length`, and `deriv >= 0`. "
        "Spacing must be nonzero for `deriv > 0`; `delta=0` is accepted when `deriv=0` "
        "because smoothing does not use spacing. Nonempty signals require at least "
        "`window_length` columns in every mode. A flat spectrum comes back exactly, with derivatives of 0. Derivatives amplify noise, large windows "
        "merge narrow bands, and edge modes produce different boundary values. Prefer an odd window: with an even "
        "one, as in SciPy, each value away from the edges is read half a band further on (0.5 too high on a slope of 1 per band).",
        "`n4m.transform.smoothing.SavitzkyGolay` wraps "
        "`n4m_transform_savitzky_golay_*`; coefficient generation and modes are in "
        "`preprocessing/derivatives/savitzky_golay.c`.",
        "https://doi.org/10.1021/ac60214a047; "
        + _REPO
        + "cpp/src/core/preprocessing/derivatives/savitzky_golay.c",
    ),
    "pp_second_derivative": _entry(
        "Shape-preserving second numerical derivative",
        "No unique paper defines two `numpy.gradient` passes; the spectroscopic derivative "
        "rationale follows Norris & Williams (1984), while the numerical reference is "
        "https://numpy.org/doc/stable/reference/generated/numpy.gradient.html.",
        "The implementation applies the shape-preserving first-gradient stencil twice along "
        "each row, using `delta` and the requested boundary `edge_order` at both passes. It "
        "approximates $d^2x/d\\lambda^2$ without dropping edge columns.",
        "Suppressing constant and linear backgrounds and resolving overlapping absorption "
        "bands.",
        "Second differentiation strongly amplifies high-frequency noise and assumes a uniform "
        "grid. Boundary estimates compound one-sided errors and smoothing is usually needed.",
        "`n4m.transform.smoothing.SecondDerivative` calls "
        "`n4m_transform_second_derivative_*`; both gradient passes are in "
        "`preprocessing/derivatives/second_derivative.c`.",
        "https://numpy.org/doc/stable/reference/generated/numpy.gradient.html; "
        + _REPO
        + "cpp/src/core/preprocessing/derivatives/second_derivative.c",
    ),
    "pp_simple_scale": _entry(
        "Column-wise min–max scaling to [0, 1]",
        "No canonical paper: this is the affine min–max transform "
        "$(x_j-\\min x_j)/(\\max x_j-\\min x_j)$.",
        "For each column, the operation computes its minimum and maximum over the supplied "
        "rows and scales their differences from the minimum by the reciprocal range. "
        "Ranges below ten times binary64 machine epsilon use a unit denominator, as in "
        "scikit-learn 1.9.1 MinMaxScaler.",
        "Putting wavelength variables on a common bounded numeric scale before distance- or "
        "regularization-sensitive procedures.",
        "Extrema are sensitive to outliers. The stateless C ABI recomputes "
        "them for every input and maps constant columns to zero. The generic estimator and "
        "the Python classes retain the calibration extrema. On a constant "
        "calibration column they subtract the calibration minimum from held-out values. "
        "Held-out values can fall outside [0, 1].",
        "`n4m.transform.scaling.SimpleScale` uses `n4m_transform_simple_scale_*`; column extrema "
        "and affine scaling are in `preprocessing/scaling/simple_scale.c`.",
        _REPO + "cpp/src/core/preprocessing/scaling/simple_scale.c",
    ),
    "pp_slope_bias": _entry(
        "Slope-and-bias prediction correction",
        "No single canonical paper defines this two-parameter post-calibration operation. It "
        "is ordinary least-squares bias/slope correction, with source code as the exact "
        "specification.",
        "Given paired source predictions $x$ and target values $y$, fit estimates "
        "$y=ax+b$ by closed-form OLS. Transform returns $ax+b$ for new source predictions; it "
        "acts on a one-dimensional prediction vector, not on spectra.",
        "Correcting a stable linear bias and gain error after moving a calibration between "
        "instruments or populations.",
        "A constant source prediction makes the slope unidentified. The correction cannot fix "
        "nonlinear, heteroscedastic, or wavelength-specific transfer errors and needs paired "
        "target values.",
        "`n4m.domain_adaptation.standardization.SlopeBiasCorrection` wraps "
        "`n4m_domain_adaptation_slope_bias_*`; the closed-form fit is in "
        "`cpp/src/c_api/c_api_advanced.cpp`.",
        _REPO + "cpp/src/c_api/c_api_advanced.cpp#L499-L523",
    ),
    "pp_snip": _entry(
        "Statistics-sensitive nonlinear iterative peak clipping (SNIP)",
        "Ryan, Clayton, Griffin, Sie & Cousens (1988), *SNIP, a statistics-sensitive background "
        "treatment for the quantitative analysis of PIXE spectra in geoscience applications*, Nuclear "
        "Instruments and Methods in Physics Research B 34(3), 396–402, "
        "https://doi.org/10.1016/0168-583X(88)90063-8.",
        "Starting from the spectrum extended by $m=$`max_half_window` linearly extrapolated points at "
        "both ends, for $w=1,\\dots,m$ every point is replaced by $\\min(b_i,(b_{i-w}+b_{i+w})/2)$ for "
        "the whole slice, so peaks narrower than the window are clipped downward. The baseline is the "
        "unpadded result and is subtracted from the original spectrum. No variance-stabilising "
        "transform is applied; the optional log-log-square transform of the data is a pre-step the "
        "caller applies.",
        "Background removal for spectra dominated by positive peaks with a characteristic maximum "
        "peak width.",
        "`max_half_window` sets which structures are treated as peaks; broad bands can be removed and "
        "boundaries rely on the linear extrapolation. Published SNIP variants differ in transform and "
        "window order; this is the second-order (`filter_order=2`) clipping on raw data.",
        "`n4m.transform.baseline.SNIP` uses `n4m_transform_snip_*`; the clipping schedule and edge "
        "extrapolation are in `preprocessing/baselines/snip.c`. Primary reference: Python "
        "`pybaselines.Baseline.snip` (pybaselines 1.2.1, D. Erb, established package; Ryan et al. "
        "clipping as adapted by Morháč et al. (1997, 2008, 2009) according to its documentation) with "
        "`filter_order=2`, `decreasing=False` and no smoothing, `max_half_window` mapped one-to-one; "
        "R baseline has no SNIP. Max abs difference at most 3.1e-15 for `max_half_window` 3 and 8 on "
        "the three campaign scenarios, inside the budget (atol 1e-12 + rtol 1e-10). Parity test: "
        "`benchmarks/cross_binding/tests/test_published_references_baselines.py::test_baselines_match_pybaselines_within_the_budget`.",
        "https://doi.org/10.1016/0168-583X(88)90063-8; https://pypi.org/project/pybaselines/; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/snip.c",
    ),
    "pp_snv": _entry(
        "Standard normal variate (SNV)",
        "Barnes, Dhanoa & Lister (1989), *Standard Normal Variate Transformation and De-Trending of "
        "Near-Infrared Diffuse Reflectance Spectra*, Applied Spectroscopy 43(5), 772–777, "
        "https://doi.org/10.1366/0003702894202201.",
        "Each spectrum is independently centered and scaled: $x'_i=(x_i-\\bar{x}_i)/s_i$, with "
        "optional centering, scaling, and configurable `ddof` (default 0, the population standard "
        "deviation). Row statistics make the transform stateless across samples.",
        "Reducing additive and multiplicative scatter caused by particle size or optical path "
        "variation in diffuse-reflectance spectra.",
        "Near-constant spectra have unstable scale, and SNV removes absolute row amplitude that may "
        "contain analyte information. It does not remove wavelength-dependent baselines. For nonempty "
        "input, scaling requires `0 <= ddof < n_features`; an invalid denominator is refused before "
        "output or bound writes, even for constant or non-finite rows. A valid constant row keeps the "
        "zero-standard-deviation fallback and returns an exact zero row, where R "
        "`prospectr::standardNormalVariate` returns NaN (0 / 0). With `with_std=False`, variance is "
        "unused and any nonnegative C-int `ddof` remains valid. With centering disabled but scaling "
        "enabled, SD is still computed about the row mean. prospectr has a single option set, centre "
        "and scale with the sample standard deviation (`ddof=1`). SciPy `stats.zscore(axis=1, ddof=0)` "
        "covers the default on nonconstant rows and returns NaN on constant rows. The NumPy "
        "control also covers center-only and scale-only modes.\n\n"
        "The SDK suite separates the constant-row test from the nonconstant spectra used to compare "
        "`prospectr`. Both use tall, wide, and square matrices with an isolated outlier. The release "
        "matrix derives the applicability of `prospectr` from the archived parameters and input rows. "
        "When a scenario uses options the R function cannot express, the matrix records the reason "
        "and the archive identity.",
        "`n4m.transform.scatter.SNV` wraps `n4m_transform_snv_*`; row mean/variance and flags are in "
        "`preprocessing/scatter/snv.c`. Primary reference: R `prospectr::standardNormalVariate` "
        "(prospectr 0.2.8, A. Stevens and L. Ramirez-Lopez, established package): max abs difference "
        "1.3e-15 on the three campaign scenarios (tall, wide and square matrices), inside the budget "
        "(atol 1e-12 + rtol 1e-10); domain `ddof=1`, centre and scale. Secondary SciPy 1.17.1 "
        "qualifies the default `ddof=0` on nonconstant spectra (max abs 8.9e-16 at two widths). "
        "See the discrepancy register for constant rows. Parity tests: "
        "`benchmarks/cross_binding/tests/test_published_references_scatter.py::test_snv_matches_prospectr_standard_normal_variate` "
        "and `bindings/python/tests/test_catalog_preprocessing_references.py`.",
        "https://doi.org/10.1366/0003702894202201; https://CRAN.R-project.org/package=prospectr; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/snv.c",
    ),
    "pp_to_absorbance": _entry(
        "Reflectance/transmittance-to-absorbance conversion",
        "Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen Flüssigkeiten*, "
        "Annalen der Physik 162(5), 78–88, https://doi.org/10.1002/andp.18521620505.",
        "Percent inputs are first divided by 100. The operator then computes "
        "$A=-\\log_{10}(\\max(v,\\epsilon))$ on the fraction $v$, flooring values below `epsilon` "
        "(negative values included) before the logarithm. `clip_negative` is kept for compatibility "
        "and does not change the result, because the floor applies in either setting.",
        "Converting reflectance or transmittance into a log scale closer to additive optical density "
        "before calibration.",
        "The transform assumes correct input units and positive signals. The floor hides invalid "
        "measurements: a zero or negative signal returns the finite absorbance of `epsilon`, not an "
        "error. Reflectance absorbance is an empirical pseudo-absorbance rather than a guaranteed "
        "Beer–Lambert quantity.",
        "`n4m.transform.signal_conversion.ToAbsorbance` uses `n4m_transform_to_absorbance_*`; "
        "unit handling and guards are in `signal_conversion/to_absorbance.c`.",
        "https://doi.org/10.1002/andp.18521620505; "
        "https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/to_absorbance.c",
    ),
    "pp_correlation_weighted_snv": _entry(
        "Correlation-weighted SNV",
        "Original Methods transformation inspired by Rabatel et al. (2020).",
        "Across-spectrum intensity correlation estimates fixed wavelength weights.",
        "Scatter correction using wavelength correlations with spectral mean intensity.",
        "Inspect calibration correlations for chemical or batch structure.",
        "The generic transformer retains the historical n4m_transform_vsn_* ABI.",
        "https://doi.org/10.1002/cem.3164; " + _REPO + "cpp/src/c_api/c_api_advanced.cpp",
    ),
    "pp_vsn": _entry(
        "Variable sorting for normalization (VSN)",
        "Rabatel, Marini, Walczak and Roger (2020), Journal of Chemometrics 34(2), e3164.",
        "Learn consensus frequencies from random pairs of calibration spectra.",
        "Reduce baseline and scatter variation while retaining spectral shape information.",
        "Polynomial reference compatibility depends on the conditioning of the correction.",
        "Fit and apply this method through the generic transformer role or VSN v2 C API.",
        "https://doi.org/10.1002/cem.3164; " + _REPO + "cpp/src/core/preprocessing/scatter/vsn.cpp",
    ),
    "pp_wavelet": _entry(
        "Single-level discrete wavelet coefficient transform",
        "Mallat (1989), *A theory for multiresolution signal decomposition: the wavelet "
        "representation*, IEEE TPAMI 11, 674–693, "
        "https://doi.org/10.1109/34.192463.",
        "A one-level analysis filter bank convolves each spectrum with the selected wavelet's "
        "low-pass and high-pass filters and downsamples by two. Approximation coefficients are "
        "concatenated with detail coefficients; the configured extension mode determines edge "
        "samples.",
        "Separating coarse spectral shape from fine-scale detail or supplying wavelet-domain "
        "features to a model.",
        "The coefficients are shift-sensitive and their length/order depend on wavelet family, "
        "boundary mode, and input width. They are not on the original wavelength grid.",
        "`n4m.transform.wavelet.Wavelet` wraps `n4m_transform_wavelet_*`; orchestration is in "
        "`preprocessing/wavelets/wavelet.c` and shared filters are in `wavelet_kernels.c`.",
        "https://doi.org/10.1109/34.192463; "
        + _REPO
        + "cpp/src/core/preprocessing/wavelets/wavelet.c; "
        + _REPO
        + "cpp/src/core/common/wavelet_kernels.c",
    ),
    "pp_wavelet_denoise": _entry(
        "Multilevel wavelet VisuShrink denoising",
        "Donoho & Johnstone (1994), *Ideal spatial adaptation by wavelet shrinkage*, "
        "Biometrika 81, 425–455, https://doi.org/10.1093/biomet/81.3.425.",
        "Each row is decomposed to the requested feasible level. Noise scale is estimated from "
        "the finest detail by MAD/0.6745 or population standard deviation; the universal "
        "threshold $\\sigma\\sqrt{2\\log p}$ is applied by hard or soft shrinkage to every detail "
        "band before inverse reconstruction.",
        "Removing approximately independent high-frequency noise while retaining multiscale "
        "spectral structure.",
        "Universal thresholding can oversmooth weak bands, assumes a noise model, and is "
        "shift-sensitive. Results depend on family, level, boundary mode, estimator, and "
        "hard/soft choice.",
        "`n4m.transform.wavelet.WaveletDenoise` calls `n4m_transform_wavelet_denoise_*`; the "
        "threshold and reconstruction pipeline is in `wavelet_denoise.c`.",
        "https://doi.org/10.1093/biomet/81.3.425; "
        + _REPO
        + "cpp/src/core/preprocessing/wavelets/wavelet_denoise.c",
    ),
    "pp_wavelet_features": _entry(
        "Multilevel wavelet summary features",
        "No single canonical paper defines this exact four-statistic descriptor. It uses the "
        "multiresolution analysis of Mallat (1989), https://doi.org/10.1109/34.192463, with "
        "implementation-specific summaries.",
        "After multilevel DWT, every approximation/detail band contributes four values: mean, "
        "population standard deviation, energy $\\sum c_i^2$, and either normalized-energy "
        "entropy or ten-bin histogram entropy. Output width is $4(L+1)$.",
        "Producing compact, fixed-size multiscale descriptors for classification or regression.",
        "Band summaries discard coefficient position and sign structure beyond the mean. "
        "Entropy definitions are implementation-specific and depend on family, mode, and "
        "feasible decomposition depth.",
        "`n4m.transform.wavelet.WaveletFeatures` uses "
        "`n4m_transform_wavelet_features_*`; all four summaries and entropy modes are in "
        "`preprocessing/wavelets/wavelet_features.c`.",
        "https://doi.org/10.1109/34.192463; "
        + _REPO
        + "cpp/src/core/preprocessing/wavelets/wavelet_features.c",
    ),
    "pp_wavelet_pca": _entry(
        "PCA of multilevel wavelet coefficients",
        "No unique paper defines this composite. It combines Mallat's DWT "
        "(https://doi.org/10.1109/34.192463) with Pearson PCA "
        "(https://doi.org/10.1080/14786440109462720).",
        "Each row's multilevel DWT coefficients are packed into one vector. Fit centers that "
        "coefficient matrix, performs compact SVD, and retains an integer component count or "
        "the smallest count reaching the requested explained-variance fraction; transform "
        "projects centered coefficients onto those loadings.",
        "Joint multiscale denoising and dimensionality reduction when raw wavelet coefficients "
        "are too numerous for the downstream model.",
        "Both DWT and PCA are scale/shift sensitive; interpretation mixes bands and fitting is "
        "training-dependent. A variance threshold can yield changing output dimension across "
        "folds.",
        "`n4m.transform.wavelet.WaveletPCA` wraps `n4m_transform_wavelet_pca_*`; packing, "
        "centering, SVD, selection, and projection are in `wavelet_pca.c`.",
        "https://doi.org/10.1109/34.192463; "
        "https://doi.org/10.1080/14786440109462720; "
        + _REPO
        + "cpp/src/core/preprocessing/wavelets/wavelet_pca.c",
    ),
    "pp_wavelet_svd": _entry(
        "Truncated SVD of multilevel wavelet coefficients",
        "No unique paper defines this composite. It combines Mallat's DWT "
        "(https://doi.org/10.1109/34.192463) with Eckart–Young low-rank approximation "
        "(https://doi.org/10.1007/BF02288367).",
        "Rows are mapped to packed multilevel DWT coefficients and compact SVD is fitted "
        "without the explicit centering used by WaveletPCA. The operator keeps an integer rank "
        "or the smallest rank reaching the requested singular-value energy fraction and emits "
        "right-singular-vector scores.",
        "Low-rank multiscale features when retaining the coefficient-matrix mean direction is "
        "intentional.",
        "Uncentered SVD can spend its first direction on mean offset. The learned basis is "
        "training-dependent, shift-sensitive through the DWT, and output rank may vary for a "
        "fraction threshold.",
        "`n4m.transform.wavelet.WaveletSVD` calls `n4m_transform_wavelet_svd_*`; coefficient "
        "packing and uncentered SVD are in `wavelet_svd.c`.",
        "https://doi.org/10.1109/34.192463; https://doi.org/10.1007/BF02288367; "
        + _REPO
        + "cpp/src/core/preprocessing/wavelets/wavelet_svd.c",
    ),
    "pp_weighted_snv": _entry(
        "Weighted standard normal variate",
        "No single canonical paper defines this exact weighted estimator. It generalizes the "
        "SNV transform of Barnes, Dhanoa & Lister (1989), "
        "https://doi.org/10.1366/0003702894202201.",
        "Fit validates and normalizes supplied nonnegative wavelength weights, or uses uniform "
        "weights. For every row it computes weighted mean and variance, applies the configured "
        "`ddof` correction, floors variance by `eps`, and standardizes all wavelengths with "
        "that weighted location and scale.",
        "Reducing scatter while making trusted or diagnostically useful wavelength regions "
        "dominate the normalization statistics.",
        "Weights require scientific justification and can bias the whole row statistic toward "
        "a small band. Negative/zero-total weights are invalid, and normalization can remove "
        "absolute amplitude information.",
        "`n4m.transform.scatter.WeightedSNV` uses `n4m_transform_weighted_snv_*`; normalized "
        "weights and weighted moments are in `cpp/src/c_api/c_api_advanced.cpp`.",
        "https://doi.org/10.1366/0003702894202201; "
        + _REPO
        + "cpp/src/c_api/c_api_advanced.cpp#L526-L635",
    ),
    "pp_xcorr_align": _entry(
        "Whole-spectrum cross-correlation alignment",
        "No single canonical paper defines this bounded implementation. It applies the "
        "standard discrete cross-correlation lag estimator; the source defines padding and "
        "tie behaviour.",
        "For each row, every integer lag in `[-max_shift,max_shift]` is evaluated by the "
        "centered dot product with the fitted reference. The best lag is applied to the whole "
        "spectrum using edge-replicated samples.",
        "Correcting one global channel offset per spectrum before comparison or calibration.",
        "It cannot model local stretching, and amplitude/shape changes can move the correlation "
        "maximum. Edge replication affects shifted ends; weak or periodic spectra can have "
        "ambiguous lags.",
        "`n4m.transform.alignment.CrossCorrelationAlignment` wraps "
        "`n4m_transform_xcorr_align_*`; reference fitting and lag search are in "
        "`cpp/src/c_api/c_api_advanced.cpp`.",
        _REPO + "cpp/src/c_api/c_api_advanced.cpp#L798-L900",
    ),
    "interval_generator": _entry(
        "Fixed and overlapping interval expansion",
        "No canonical paper: this is a deterministic interval-construction and column-copy "
        "operation; `interval_fit` is its normative definition.",
        "Fit creates half-open bands of width `interval_size` starting every `step` columns "
        "(`step=interval_size` by default), truncating the last band at the feature count. "
        "Transform concatenates every band, so overlapping columns are deliberately repeated.",
        "Building interval blocks for downstream interval selection or block-wise models, with "
        "optional overlap.",
        "It does not score or select intervals. Overlap increases output dimension and repeats "
        "features, while position indices assume an already aligned common wavelength grid.",
        "`n4m.feature_selection.interval.IntervalGenerator` and `interval_generator` use "
        "`n4m_feature_selection_interval_generator_*`; construction/copying are in "
        "`cpp/src/c_api/c_api_advanced.cpp`.",
        _REPO + "cpp/src/c_api/c_api_advanced.cpp#L1225-L1303",
    ),
    "aom_pop_ridge_global": _entry(
        "AOM Ridge global operator selector",
        "No canonical paper defines this n4m composition. It combines fold-local model "
        "selection over strict-linear preprocessing operators with classical Ridge regression "
        "(Hoerl & Kennard, 1970, https://doi.org/10.1080/00401706.1970.10488634).",
        "For every candidate single operator and positive Ridge alpha, training-fold data fit "
        "the preprocessing and Ridge model and validation RMSE scores the candidate. The best "
        "operator/alpha pair is refit on all calibration data and its linear map is folded back "
        "to input-space coefficients and intercept.",
        "Selecting one deployable linear preprocessing view and regularization strength without "
        "leaking validation folds.",
        "This Python composition excludes nonlinear and row-reference-dependent operators and "
        "is not a fused C ABI grinder. Selection uncertainty can be high when CV scores are "
        "close.",
        "The Python function `n4m.model_selection.aom_search.aom_ridge_global` delegates to the native "
        "`aom_chain_sweep_run` Ridge path and returns `NativeAOMRidgeGlobalRegressor`; there is "
        "no dedicated `ridge_global` C ABI symbol.",
        _REPO + "bindings/python/src/n4m/model_selection/aom_search.py; "
        + _REPO
        + "bindings/python/src/n4m/_impl/native_sweeps.py#L1399-L1455",
    ),
    "aom_pop_ridge_superblock": _entry(
        "AOM Ridge concatenated superblock",
        "No canonical paper defines this exact n4m composition. Ridge follows Hoerl & Kennard "
        "(1970), https://doi.org/10.1080/00401706.1970.10488634; block concatenation and "
        "folding are implementation-specific.",
        "Each strict-linear operator maps the same spectrum to a block; blocks are centered on "
        "training folds and optionally divided by their training RMS, then concatenated. Ridge "
        "alpha is selected fold-locally, the model is refit on all data, and block coefficients "
        "are algebraically folded into one input-space linear predictor.",
        "Combining complementary linear preprocessing views while retaining a compact linear "
        "deployment model.",
        "Correlated blocks duplicate information and can dominate without scaling. Only "
        "strict-linear operators can be folded; reference-dependent/nonlinear branches and a "
        "dedicated native superblock solver are absent.",
        "The Python function `n4m.compose.aom_superblock.aom_ridge_superblock` uses native "
        "`aom_preprocess` and Ridge primitives via `NativeAOMRidgeSuperblockRegressor`; no "
        "dedicated C ABI symbol exists.",
        _REPO + "bindings/python/src/n4m/compose/aom_superblock.py; "
        + _REPO
        + "bindings/python/src/n4m/_impl/native_sweeps.py#L3267-L3363",
    ),
    "aom_pop_ridge_mkl_superblock": _entry(
        "AOM Ridge MKL-light weighted superblock",
        "Kernel-target alignment originates with Cristianini et al. (2002), *On Kernel-Target "
        "Alignment*, NIPS 14, https://proceedings.neurips.cc/paper/2001/hash/1f71e393b3809197ed66df836fe833e5-Abstract.html; "
        "this linear nonnegative weighting scheme is n4m-specific.",
        "Within each training fold, centered operator blocks receive nonnegative weights from "
        "their kernel-target alignment (KTA), the weighted blocks are concatenated, and Ridge "
        "alpha is scored on held-out rows. Full-data KTA weights and Ridge are refit, then the "
        "linear predictor is folded back to original features.",
        "Downweighting uninformative preprocessing views while combining several strict-linear "
        "operator blocks.",
        "This is 'MKL-light', not general multiple-kernel learning: weights use target alignment "
        "rather than joint convex optimization. It excludes nonlinear kernels and requires all "
        "weight estimation inside folds.",
        "The Python function `n4m.compose.aom_superblock.aom_ridge_mkl_superblock` is implemented by "
        "`NativeAOMRidgeMKLSuperblockRegressor` using native preprocessing/Ridge calls; no "
        "dedicated C ABI symbol exists.",
        "https://proceedings.neurips.cc/paper/2001/hash/1f71e393b3809197ed66df836fe833e5-Abstract.html; "
        + _REPO
        + "bindings/python/src/n4m/_impl/native_sweeps.py#L3364-L3477",
    ),
    "aom_pop_ridge_active_superblock": _entry(
        "AOM Ridge active-set superblock",
        "No canonical publication defines this n4m active-superblock heuristic. It combines "
        "response-signature screening with Ridge regression; Ridge follows Hoerl & Kennard "
        "(1970), https://doi.org/10.1080/00401706.1970.10488634.",
        "Inside each alpha-CV training fold, native AOM preprocessing produces strict-linear "
        "operator blocks. Response signatures screen an active subset, only those blocks enter "
        "the Ridge superblock, and the active set is re-estimated on full calibration data "
        "before coefficients are folded to input space.",
        "Reducing a large redundant operator bank before fitting a deployable linear "
        "multi-view Ridge model.",
        "Screening is heuristic and can discard complementary weak blocks; it adds a selection "
        "layer whose stability should be checked across folds. Nonlinear/reference-dependent "
        "operators and a fused C ABI implementation are excluded.",
        "The Python function `n4m.compose.aom_superblock.aom_ridge_active_superblock` is implemented by "
        "`NativeAOMRidgeActiveSuperblockRegressor`; native `aom_preprocess` and Ridge kernels are "
        "called underneath, with no dedicated C ABI symbol.",
        "https://doi.org/10.1080/00401706.1970.10488634; "
        + _REPO
        + "bindings/python/src/n4m/_impl/native_sweeps.py#L3478-L3606",
    ),
    "diagnostics_pls_diagnostics": _entry(
        "PLS model diagnostics: Hotelling T², Q residuals, and DModX",
        "Hotelling (1931), *The Generalization of Student's Ratio*, The Annals of Mathematical "
        "Statistics 2(3), 360–378, https://doi.org/10.1214/aoms/1177732979 (the $T^2$ "
        "statistic); Jackson & Mudholkar (1979), *Control Procedures for Residuals Associated "
        "With Principal Component Analysis*, Technometrics 21(3), 341–349, "
        "https://doi.org/10.1080/00401706.1979.10489779 (the squared-residual statistic $Q$; "
        "its control limit is not computed here); Wold, Sjöström & Eriksson (2001), "
        "*PLS-regression: a basic tool of chemometrics*, Chemometrics and Intelligent "
        "Laboratory Systems 58(2), 109–130, https://doi.org/10.1016/S0169-7439(01)00155-1 (the "
        "PLS model whose scores and loadings are used). No publisher record was found to "
        "verify the DModX normalization against a named paper, so none is cited for it.\n\n"
        "Reference implementation: R `mdatools::pls` 0.15.0, Kucheryavskiy (2020), *mdatools – "
        "R package for chemometrics*, Chemometrics and Intelligent Laboratory Systems 198, "
        "103937, https://doi.org/10.1016/j.chemolab.2020.103937.",
        "The procedure fits a PLS regression on the supplied rows (`n_components`, default "
        "solver, stored scores) and evaluates the diagnostics on those rows. A row is brought "
        "to the model's $X$ space (the fitted SNV/Savitzky–Golay pipeline when the model owns "
        "one, then centering and scaling with the model's mean and scale) and projected with "
        "the model rotations $R$, $t=xR$. $T^2_i=\\sum_a t_{ia}^2/s_a^2$ runs over the latent "
        "directions the model kept, with $s_a^2$ the centered sample variance ($n-1$) of the "
        "scores of the reference rows; $Q_i=\\|x_i-Pt_i\\|^2$ is the squared residual after "
        "reconstruction with the loadings $P$; $\\mathrm{DModX}_i=\\sqrt{Q_i/(p-k)}/\\sigma$ with "
        "$p$ features and $k$ latent directions, where $\\sigma=1$ without reference rows and "
        "$\\sigma=\\sqrt{\\sum Q_{ref}/((p-k)(n_{ref}-k-1))}$ with them. When the reference "
        "residual norm does not exceed the numerical resolution, DModX is NaN and a degenerate "
        "flag is set; $Q$ stays available. One call returns the three vectors plus model "
        "dimensions.",
        "Diagnosing extrapolation, leverage, and spectral lack of fit for observations evaluated "
        "against one fitted PLS model.",
        "Statistics are model-relative and component-count dependent. $T^2$ needs a reference "
        "of at least two rows or stored training scores, and a nonzero score variance; DModX "
        "needs more features than latent directions and, with a reference, at least $k+2$ "
        "reference rows. The generic procedure uses the training rows as their own reference, "
        "so their $T^2$ and DModX are in-sample values. This is distinct from the standalone "
        "PCA utilities below.\n\n"
        "Primary: R `mdatools::pls` and `predict.pls` 0.15.0 with matched centering and scaling. "
        "Its Q is squared reconstruction distance. The adapter converts it to the Methods "
        "DModX convention using the reference rows. Five centered cells include independent "
        "held-out observations and agree to 1.07e-13 absolute. Stock mdatools uncentered T² "
        "uses fitted eigenvalues; native T² uses centered score variance. See the discrepancy "
        "register and `benchmarks/cross_binding/model_references/diagnostics.py`.",
        "The C ABI entry `n4m_metrics_pls_diagnostics_compute` (since ABI 1.0.0) takes a fitted "
        "model, the rows and optional reference rows and returns an `n4m_method_result_t` with "
        "`t2`, `q` and `dmodx` (one row of $n$ values), `n_components`, `n_latent_directions`, "
        "`n_features` and `dmodx_reference_degenerate`. The generic procedure "
        "`diagnostics.pls_diagnostics` (Python `n4m.roles.PLSDiagnostics`; `n_components` 2, "
        "`center_x`, `scale_x`, `center_y`, `scale_y` true by default; `y` required) fits the "
        "model with `n4m_model_fit` (default solver) and passes the training rows as both rows "
        "and reference. The public Python `n4m.metrics.diagnostics` module exposes no wrapper; "
        "formulas are in `cpp/src/core/pls_diagnostics.cpp`.",
        "https://doi.org/10.1214/aoms/1177732979; "
        "https://doi.org/10.1080/00401706.1979.10489779; "
        "https://doi.org/10.1016/S0169-7439(01)00155-1; "
        "https://doi.org/10.1016/j.chemolab.2020.103937; "
        + _REPO
        + "cpp/src/core/pls_diagnostics.cpp",
    ),
    "diagnostics_classification_metrics": _entry(
        "Classification metrics for hard labels, raw scores and probabilities",
        "Cohen (1960), A coefficient of agreement for nominal scales, "
        "https://doi.org/10.1177/001316446002000104. Gorodkin (2004), Comparing two "
        "K-category assignments by a K-category correlation coefficient, "
        "https://doi.org/10.1016/j.compbiolchem.2004.09.006.",
        "For hard labels, count observed, predicted and correct rows for each class in "
        "the union of both series. Micro precision, recall and F1 equal accuracy. "
        "Macro averages weight each label equally. Weighted averages use observed support, "
        "and balanced accuracy averages recall over observed labels only. Binary ROC AUC "
        "counts correctly ranked positive-negative pairs, with half credit for ties. "
        "Multiclass probability AUC averages one-vs-rest AUC weighted by observed support "
        "and omits unobserved classes. Log loss averages the negative natural logarithm "
        "of the true-class probability, clipped to binary64 epsilon and one minus epsilon.",
        'Use `prediction_kind="labels"` (the default) for aligned hard class codes, including '
        "sparse integers from 0 through $2^{53}-1$. Use `binary_scores` for one column of finite "
        "raw scores with observed labels 0 and 1. Class 1 is positive. Use `probabilities` "
        "for one column of class 1 probabilities or ordered columns for observed codes "
        "0 through K−1. For a two-column probability matrix the last column is positive.",
        "Zero denominators give zero for per-class ratios and multiclass Matthews correlation. "
        "Cohen's kappa is NaN when the two columns agree on a single label. Binary specificity "
        "uses the lower code as the negative class. It returns 0 if the union has exactly two "
        "classes and the lower code has no observed support, and NaN if the union has any "
        "other size. ROC AUC is NaN with only one observed class. Probabilities lie in [0, 1] "
        "and rows with multiple columns must sum to 1 within 3.45e-4. The caller chooses any "
        "threshold, argmax or tie policy for converting scores to hard labels.",
        "The generic procedure `diagnostics.classification_metrics` takes predictions as `X` "
        "and observed codes as `y`. The output is 17 named scalars in `labels` mode, "
        "`roc_auc` in `binary_scores` mode, and `roc_auc` and `log_loss` in "
        "`probabilities` mode. In Python, import `ClassificationMetrics` from `n4m.roles` "
        'and call `ClassificationMetrics(prediction_kind="probabilities").run(X, y)` '
        "for probability inputs. The C entry point is [`n4m_procedure_run`]("
        + _REPO + "cpp/include/n4m/estimator.h).",
        "https://doi.org/10.1177/001316446002000104; "
        "https://doi.org/10.1016/j.compbiolchem.2004.09.006; "
        + _REPO + "cpp/src/core/classification_metrics.cpp",
    ),
    "diagnostics_regression_metrics": _entry(
        "Regression and NIR prediction metrics",
        "Phil C. Williams and Douglas C. Sobering (1993), *Comparison of Commercial Near "
        "Infrared Transmittance and Reflectance Instruments for Analysis of Whole Grains and "
        "Seeds*, Journal of Near Infrared Spectroscopy 1(1), 25–32. https://doi.org/10.1255/jnirs.3. "
        "RPIQ is described by Bellon-Maurel et al. (2010), https://doi.org/10.1016/j.trac.2010.05.006.",
        "RMSE, MAE and bias average over all residuals. SEP is the sample standard deviation "
        "of residuals about their mean, and RPD divides the sample target SD by SEP. Both sample "
        "SDs use n − 1. RPIQ is the target IQR divided by RMSE, using linear quartiles. "
        "R² is 1 − SSE/SST, with 1 for a perfectly predicted constant target and 0 otherwise.",
        "Reporting predictive error, systematic bias, and normalized performance in calibration "
        "and validation. Cross-validation scores use the same definitions.",
        "Exact predictions give positive infinite RPD and RPIQ. A constant nonzero bias also "
        "gives infinite RPD for n ≥ 2 because SEP removes bias. Sample SEP is undefined "
        "for one observation. NRMSE divides by the signed target mean.",
        "Use `conventions='extended'` for `sd`, `sd_population`, `sep_population`, "
        "`rpd_population`, `rpd_rmse` (yardstick 1.5.0, chillR 0.77, valmetrics 1.0.0 and modelskill 0.1.1), `rpd_rmse_population` "
        "(rchemo 0.1.4), `rpd_sep_population` (mdatools 0.15.0), `rpiq_rmse` (yardstick "
        "and chillR), and `r2_correlation` (caret 6.0-94 and yardstick). The compatibility "
        "quotients retain IEEE zero-division semantics except the historical `rpd_population` "
        "output, which maps a zero SEP to positive infinity. Published package comparisons "
        "use finite, unweighted pairs and pass atol 1e-12 + rtol 1e-10. "
        "`conventions='descriptive'` returns the extended outputs and adds `mse`, `max_error`, "
        "`median_ae`, `mape`, `explained_variance`, `consistency`, `nmse`, `nmae`, `nrmse_range`, `pearson_r` "
        "and `spearman_r`. A correlation is NaN when either series is constant, which includes "
        "a single observation.",
        "https://doi.org/10.1255/jnirs.3; https://doi.org/10.1016/j.trac.2010.05.006; "
        + _REPO + "cpp/src/core/utilities/nirs_metrics.c",
    ),
    "diagnostics_preflight_pca": _entry(
        "Resolved spectral PCA",
        "Pearson (1901), On Lines and Planes of Closest Fit to Systems of Points in Space. https://doi.org/10.1080/14786440109462720.",
        "Diagonalize the covariance of the centered spectra and retain the leading scores and loadings. Report full spectral moments alongside the selected axes. For centered spectra $X$, the eigenvalues of $X^T X/(n-1)$ give sample variances. Their sum and sum of squares include the omitted directions.",
        "Inspect rank and cumulative spectral variance on calibration spectra before choosing a dimension.",
        "Nearly tied eigenvalues make individual axes unstable. Inspect the retained subspace and resolution flags before interpreting loadings.",
        "The generic procedure calls the same native kernel as the dedicated Preflight operation. Estimate the dominant directions of variation and identify components that cannot be resolved reliably.",
        _REPO + "cpp/src/c_api/c_api_preflight.cpp",
    ),
    "diagnostics_preflight_repeatability": _entry(
        "Spectral repeatability",
        "Shrout and Fleiss (1979), Intraclass correlations. https://doi.org/10.1037/0033-2909.86.2.420",
        "Pool within-group squared deviations using the residual degrees of freedom and report the intraclass correlation for balanced complete groups. For $r$ repeats and between and within mean squares $B,W$, the intraclass correlation is $(B-W)/(B+(r-1)W)$.",
        "Assess repeated acquisitions at each wavelength before averaging replicates.",
        "Incomplete or unbalanced groups can make the correlation unavailable. Inspect the per-band status and complete-group counts.",
        "The generic procedure calls the same native kernel as the dedicated Preflight operation. Measure within-sample scatter separately from variability between physical samples.",
        _REPO + "cpp/src/c_api/c_api_preflight.cpp",
    ),
    "diagnostics_preflight_snv": _entry(
        "Grouped standard normal variate",
        "Barnes, Dhanoa and Lister (1989), Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra. https://doi.org/10.1366/0003702894202201.",
        "Center each spectrum and divide by its population standard deviation before averaging within replicate groups. For a nonconstant spectrum $x$ of width $p$, use $z_j=(x_j-\\bar x)/\\sqrt{\\sum_i(x_i-\\bar x)^2/p}$.",
        "Compare spectral shapes across repeated scans with different baselines and amplitudes.",
        "Absolute intensity information is lost. Inspect near-constant rows and the reported error bounds before comparing groups.",
        "The generic procedure calls the same native kernel as the dedicated Preflight operation. Reduce additive and multiplicative scatter before comparing replicate spectra.",
        _REPO + "cpp/src/c_api/c_api_preflight.cpp",
    ),
    "diagnostics_preflight_noise_proxy": _entry(
        "Spectral noise proxy",
        "Savitzky and Golay (1964), Smoothing and Differentiation of Data by Simplified Least Squares Procedures. https://doi.org/10.1021/ac60214a047",
        "Subtract a local polynomial smooth and normalize the residual root mean square by the gain of the residual filter. With smoothing weights $w$ and center impulse $e$, the noise gain is $\\lVert e-w\\rVert_2$. Only complete windows contribute.",
        "Compare instrument noise on equally spaced spectral bands where the signal is locally smooth.",
        "Sharp spectral peaks also produce large residuals. Band counts distinguish missing estimates at the edges from low noise.",
        "The generic procedure calls the same native kernel as the dedicated Preflight operation. Estimate high-frequency residual variation at each usable wavelength.",
        _REPO + "cpp/src/c_api/c_api_preflight.cpp",
    ),
    "diagnostics_preflight_factor_association": _entry(
        "Factor association",
        "Good (2005), Permutation, Parametric, and Bootstrap Tests of Hypotheses. https://doi.org/10.1007/b138696.",
        "Compare between-level and total variation for a continuous response or compare observed and expected contingency counts for a categorical response. For a continuous target, $\\eta^2=SS_{between}/SS_{total}$. For a contingency table with $r$ rows and $c$ columns, $V=\\sqrt{\\chi^2/(n\\min(r-1,c-1))}$.",
        "Screen acquisition batches or instrument identifiers for possible confounding before splitting a calibration population.",
        "Unrestricted permutations require exchangeable units. Repeated scans of one physical specimen violate that assumption.",
        "The generic procedure calls the same native kernel as the dedicated Preflight operation. Quantify association between a categorical factor and the measured response.",
        _REPO + "cpp/src/c_api/c_api_preflight.cpp",
    ),
    "diagnostics_preflight_qualification": _entry(
        "Preflight dataset-qualification diagnostics",
        "This kernel bundle has no single canonical paper. The noise proxy smooths with the "
        "Savitzky–Golay filter (Savitzky & Golay, 1964, *Smoothing and Differentiation of Data "
        "by Simplified Least Squares Procedures*, https://doi.org/10.1021/ac60214a047). "
        "Repeatability reports the one-way random-effects ICC(1,1) (Shrout & Fleiss, 1979, "
        "*Intraclass correlations: uses in assessing rater reliability*, "
        "https://doi.org/10.1037/0033-2909.86.2.420). Factor association uses eta² with the "
        "one-way ANOVA F statistic, or Cramér's V with the Pearson chi-square statistic.",
        "Eight caller-buffer kernels. PCA returns centered scores, loadings and $k$ eigenvalues "
        "(ddof=1) plus the exact full-spectrum moments $\\sum\\lambda$ and $\\sum\\lambda^2$. "
        "Repeatability returns, per feature, the pooled within-group SD and, for balanced groups "
        "of $r$ repeats, $ICC(1,1)=(MS_B-MS_W)/(MS_B+(r-1)MS_W)$. The summary returns count, min, "
        "max, mean, sample SD and type-7 quartiles. Nearest neighbors are Euclidean and can exclude "
        "rows of the same group. Local contrast compares target disagreement among neighbors with "
        "the disagreement expected over all admissible rows. The noise proxy is the RMS of "
        "$x-\\mathrm{SG}(x)$ over interior features divided by the white-noise residual gain "
        "$g=\\sqrt{\\sum_k(\\delta_k-w_k)^2}$. Tolerance pairs list row pairs whose RMS feature "
        "difference is at most a tolerance. Factor association returns eta² and F, or Cramér's V "
        "and chi-square, with an optional seeded permutation p-value $(1+b)/(1+B)$.",
        "Qualifying a spectral dataset before modelling: spectral rank and dominance, replicate "
        "repeatability, local target structure, a smoothing-based noise level, near-duplicate rows, "
        "and association between metadata factors and the target.",
        "These are descriptive diagnostics, not model-validation scores. The noise proxy assumes "
        "equally spaced features and a locally polynomial signal; it is not an SNR. ICC is "
        "computed only for balanced complete groups and is NaN otherwise. The association test "
        "assumes exchangeable units and permutes targets as one unrestricted block. A PCA whose "
        "guaranteed work bound (QL iteration at its ceiling) exceeds 40 billion compensated "
        "product equivalents or whose live buffers exceed 1 GiB, and permutation tests above "
        "250 million operations, return `N4M_ERR_UNSUPPORTED`; "
        "neighbor and pair searches are exhaustive and quadratic in rows. The PCA limit is a "
        "working bound, not a browser performance qualification: the WebAssembly kernel alone "
        "(Methods 1.3.11, Node 24) took 0.51 s for 650 x 650, k = 10.",
        "The ABI-2 symbols `n4m_preflight_{pca_compute,repeatability_compute,summary_compute,"
        "nearest_neighbors,local_contrast,noise_proxy_compute,pairs_within_tolerance,"
        "factor_association}` in `n4m/metrics.h` are implemented in "
        "`cpp/src/c_api/c_api_preflight.cpp`. They reuse the Methods PCA helper, the "
        "Savitzky–Golay engine and the PCG64 generator, seeded like `numpy.random.default_rng`. "
        "The JS/WASM binding wraps them in `bindings/js/src/preflightDiagnostics.ts`. NumPy/SciPy "
        "reference values are pinned in `cpp/tests/test_preflight.cpp`.",
        "https://doi.org/10.1021/ac60214a047; "
        "https://doi.org/10.1037/0033-2909.86.2.420; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_preflight.cpp",
    ),
    "diagnostics_holm_adjust": _entry(
        "Holm step-down adjusted p-values",
        "Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian "
        "Journal of Statistics 6, 65–70, https://www.jstor.org/stable/4615733 (the step-down "
        "procedure and its family-wise error guarantee under arbitrary dependence; the paper has "
        "no DOI, so volume and pages were checked against the OpenAlex and zbMATH records; the "
        "JSTOR identifier comes from a secondary reference listing because the JSTOR page is "
        "not machine-readable).\n\n"
        "Reference implementations: R `stats::p.adjust(method = \"holm\")`, R Core Team (2024), "
        "*R: A Language and Environment for Statistical Computing*, R Foundation for "
        "Statistical Computing, Vienna, https://www.R-project.org/ (R 4.3.3); statsmodels "
        "0.15.0 `multipletests(method=\"holm\")`, Seabold & Perktold (2010), *Statsmodels: "
        "Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in "
        "Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011.",
        "For one family of $m$ p-values sorted ascending (stable sort) as "
        "$p_{(1)}\\le\\dots\\le p_{(m)}$, the adjusted value of the hypothesis of rank $i$ is "
        "$\\min(1,\\max_{j\\le i}(m-j+1)p_{(j)})$: the running maximum of the step-down "
        "multipliers, capped at one. Tied p-values receive the same adjusted value whatever "
        "their input order, as in R `p.adjust(method = \"holm\")`. The result is returned in the "
        "input order; hypothesis $i$ is rejected at family-wise level $\\alpha$ when its "
        "adjusted value is at most $\\alpha$.",
        "Controlling the family-wise error rate when several Preflight factor-association tests "
        "are reported together, without assuming independence between the tests.",
        "Holm controls the family-wise error rate, not the false discovery rate, and is "
        "conservative for many correlated tests. The caller defines the family. Inputs must lie "
        "in $[0,1]$ and $m\\ge 1$ (otherwise `N4M_ERR_INVALID_ARGUMENT`); nonzero p-values below "
        "$2^{-1022}$ (subnormal) are refused with `N4M_ERR_UNSUPPORTED`.\n\n"
        "Reference implementations and parity. Primary: R `stats::p.adjust(method = \"holm\")` "
        "(R 4.3.3, established package, deterministic). Six p-value vectors (ties, 0 and 1, "
        "tiny values, singleton, n up to 500) agree with the native result with maximum absolute "
        "and relative difference 0, inside the budget |native − reference| ≤ 1e-12 + 1e-10 "
        "|reference|. Secondaries: statsmodels 0.15.0 `multipletests(method=\"holm\")`, "
        "equivalent, maximum absolute difference 0 on the same six vectors; NumPy sort with a "
        "monotone cumulative adjustment, equivalent (campaign record, kept as an analytic "
        "control). No divergence or domain restriction is declared. Reproduce with `python -m "
        "benchmarks.cross_binding.model_references.run --library "
        "build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.holm_adjust`.",
        "The ABI-2 symbol `n4m_preflight_holm_adjust` (`n4m/metrics.h`, since ABI 2.19.0) takes "
        "one family of $m\\ge 1$ binary64 p-values and writes $m$ adjusted values; it has no "
        "parameters or defaults. It sorts a stable index permutation ascending and sweeps the "
        "ranks upward with a running maximum, in `cpp/src/c_api/c_api_preflight.cpp`. It is "
        "wrapped in Python as `n4m.metrics.diagnostics.holm_adjust`, in JS/WASM as "
        "`preflightHolmAdjust` and in the R binding. Hand-computed R `p.adjust` values are "
        "pinned in `cpp/tests/test_preflight.cpp`.",
        "https://www.jstor.org/stable/4615733; "
        "https://doi.org/10.25080/Majora-92bf1922-011; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_preflight.cpp",
    ),
    "diagnostics_correlation_test": _entry(
        "Pearson and Spearman correlation with a permutation test",
        "Pearson (1895), *Note on regression and inheritance in the case of two parents*, "
        "Proceedings of the Royal Society of London 58, 240–242, "
        "https://doi.org/10.1098/rspl.1895.0041; Spearman (1904), *The proof and measurement of "
        "association between two things*, American Journal of Psychology 15(1), 72–101, "
        "https://doi.org/10.2307/1412159; Phipson & Smyth (2010), *Permutation P-values Should "
        "Never Be Zero*, Statistical Applications in Genetics and Molecular Biology 9(1), "
        "https://doi.org/10.2202/1544-6115.1585.",
        "Pearson $r=\\sum_i(x_i-\\bar x)(y_i-\\bar y)/\\sqrt{\\sum_i(x_i-\\bar x)^2"
        "\\sum_i(y_i-\\bar y)^2}$. Spearman $\\rho$ is Pearson's $r$ on average ranks (tied "
        "values share the mean of their ranks). The two-sided Monte Carlo test permutes $y$ "
        "over all units with $B$ seeded draws and reports $(1+b)/(1+B)$, where $b$ counts "
        "permuted $|r|\\ge|r_{obs}|-\\sqrt{\\epsilon}$. The log10 bound "
        "$\\min(n!/\\prod m_x!,\\,n!/\\prod m_y!)$ limits the distinct outcomes.",
        "Testing a monotone or linear association between a continuous covariate (for example "
        "a measurement temperature) and a continuous target over exchangeable units, as in the "
        "Preflight metadata-target association protocol.",
        "The test assumes exchangeable units and permutes $y$ as one unrestricted block; "
        "restricted or residual permutations need another protocol. The p-value resolution is "
        "bounded by $1/(B+1)$ and by the number of distinct outcomes. A constant vector gives "
        "NaN and runs no permutation. Work above 250 million operations returns "
        "`N4M_ERR_UNSUPPORTED`. Correlation is not causation.",
        "The ABI-2 symbols `n4m_stats_correlation_test` and `n4m_stats_correlation_exact` "
        "(exhaustive enumeration of distinct arrangements: exact p-value and minimal attainable "
        "p-value) in `n4m/metrics.h` are implemented in `cpp/src/c_api/c_api_preflight.cpp` and "
        "wrapped in JS/WASM by `statsCorrelationTest` and `statsCorrelationExact`. Centering "
        "uses an exact power-of-two scaling and a shifted origin, so $r$ is translation "
        "invariant. "
        "Draws reuse the PCG64 engine seeded like `numpy.random.default_rng`. SciPy "
        "`pearsonr`/`spearmanr` coefficients and NumPy permutation counts are pinned in "
        "`cpp/tests/test_preflight.cpp`.",
        "https://doi.org/10.1098/rspl.1895.0041; "
        "https://doi.org/10.2307/1412159; "
        "https://doi.org/10.2202/1544-6115.1585; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_preflight.cpp",
    ),
    "diagnostics_factor_association_exact": _entry(
        "Exact permutation distribution of a factor-target association",
        "No single canonical paper; exhaustive permutation tests follow Fisher (1935), *The "
        "Design of Experiments*, Oliver & Boyd, and Good (2005), *Permutation, Parametric, and "
        "Bootstrap Tests of Hypotheses*, Springer, https://doi.org/10.1007/b138696.",
        "Under uniform permutation of the target over $n$ exchangeable units, each distinct "
        "arrangement of a multiset with multiplicities $m_k$ has probability $1/N$, "
        "$N=n!/\\prod_k m_k!$. The kernel enumerates the side (factor levels or target values) "
        "with the smaller $N$ and evaluates eta² or Cramér's V² on each arrangement. It returns "
        "$N$, the exact p-value $\\#\\{T\\ge T_{obs}-\\sqrt{\\epsilon}\\}/N$, the minimal "
        "attainable exact p-value $\\#\\{T\\ge T_{max}-\\sqrt{\\epsilon}\\}/N$ and $T_{max}$.",
        "Deciding whether a small permutation space can support a significance threshold after "
        "multiplicity correction: the minimal attainable p-value, not $1/N$, is the resolution "
        "of the test.",
        "Exhaustive enumeration is limited to $N\\le 10^7$ and to 250 million operations; larger "
        "spaces return `N4M_ERR_UNSUPPORTED`. Exchangeability of the units is assumed, as one "
        "unrestricted block.",
        "The ABI-2 symbol `n4m_stats_factor_association_exact` in `n4m/metrics.h` is "
        "implemented in `cpp/src/c_api/c_api_preflight.cpp` with the same input contract as "
        "`n4m_preflight_factor_association`, and wrapped in JS/WASM by "
        "`statsFactorAssociationExact`. Brute-force SciPy/NumPy reference fractions are pinned in "
        "`cpp/tests/test_preflight.cpp`.",
        "https://doi.org/10.1007/b138696; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_preflight.cpp",
    ),
    "diagnostics_bh_adjust": _entry(
        "Benjamini–Hochberg adjusted p-values",
        "Benjamini & Hochberg (1995), *Controlling the False Discovery Rate: A Practical and "
        "Powerful Approach to Multiple Testing*, Journal of the Royal Statistical Society "
        "Series B 57(1), 289–300, https://doi.org/10.1111/j.2517-6161.1995.tb02031.x (the "
        "step-up procedure and its guarantee for independent test statistics); Benjamini & "
        "Yekutieli (2001), *The control of the false discovery rate in multiple testing under "
        "dependency*, The Annals of Statistics 29(4), 1165–1188, "
        "https://doi.org/10.1214/aos/1013699998 (the same procedure keeps the guarantee under "
        "positive regression dependency; the harmonic-sum correction for arbitrary dependence "
        "of that paper is not implemented).\n\n"
        "Reference implementations: R `stats::p.adjust(method = \"BH\")`, R Core Team (2024), "
        "*R: A Language and Environment for Statistical Computing*, R Foundation for "
        "Statistical Computing, Vienna, https://www.R-project.org/ (R 4.3.3); statsmodels "
        "0.15.0 `multipletests(method=\"fdr_bh\")`, Seabold & Perktold (2010), *Statsmodels: "
        "Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in "
        "Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011.",
        "For one family of $m$ p-values sorted ascending (stable sort) as "
        "$p_{(1)}\\le\\dots\\le p_{(m)}$, the adjusted value of rank $i$ is "
        "$\\min(1,\\min_{j\\ge i} m\\,p_{(j)}/j)$. The suffix minimum runs from the largest "
        "rank down in binary64, so tied p-values receive the same adjusted value whatever their "
        "input order, the adjusted values are monotone in the rank and p = 0 stays 0. The result "
        "is returned in the input order; hypothesis $i$ is rejected at false discovery level $q$ "
        "when its adjusted value is at most $q$.",
        "Publishing an exploratory false-discovery-rate view of a hypothesis family next to a "
        "family-wise (Holm) decision rule.",
        "BH controls the false discovery rate under independence or positive regression "
        "dependence (PRDS) of the test statistics, not the family-wise error rate. The caller "
        "defines the family. Inputs must lie in $[0,1]$ and $m\\ge 1$ (otherwise "
        "`N4M_ERR_INVALID_ARGUMENT`); nonzero p-values below $2^{-1022}$ (subnormal) are refused "
        "with `N4M_ERR_UNSUPPORTED` rather than carried at reduced precision.\n\n"
        "Reference implementations and parity. Primary: R `stats::p.adjust(method = \"BH\")` "
        "(R 4.3.3, established package, deterministic). Six p-value vectors (ties, 0 and 1, "
        "tiny values, singleton, n up to 500) agree with the native result with maximum absolute "
        "and relative difference 0, inside the budget |native − reference| ≤ 1e-12 + 1e-10 "
        "|reference|. Secondaries: statsmodels 0.15.0 `multipletests(method=\"fdr_bh\")`, "
        "equivalent, maximum absolute difference 1.1e-16 on the same six vectors; NumPy sort "
        "with a monotone cumulative adjustment, equivalent (campaign record, kept as an analytic "
        "control). No divergence or domain restriction is declared. Reproduce with `python -m "
        "benchmarks.cross_binding.model_references.run --library "
        "build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.bh_adjust`.",
        "The ABI-2 symbol `n4m_stats_bh_adjust` (`n4m/metrics.h`, since ABI 2.20.0) takes one "
        "family of $m\\ge 1$ binary64 p-values and writes $m$ adjusted values; it has no "
        "parameters or defaults. It sorts a stable index permutation ascending and sweeps the "
        "ranks downward with a running minimum, in `cpp/src/c_api/c_api_preflight.cpp`. It is "
        "wrapped in Python as `n4m.metrics.diagnostics.bh_adjust`, in JS/WASM as `statsBhAdjust` "
        "and in the R binding. Hand-computed, statsmodels 0.15.0 and SciPy 1.15.3 "
        "`false_discovery_control` values are pinned in `cpp/tests/test_preflight.cpp`.",
        "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x; "
        "https://doi.org/10.1214/aos/1013699998; "
        "https://doi.org/10.25080/Majora-92bf1922-011; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_preflight.cpp",
    ),
    "diagnostics_energy_distance": _entry(
        "Energy distance between groups and K-sample energy test",
        "Székely & Rizzo (2004), *Testing for equal distributions in high dimension*, InterStat "
        "5; Rizzo & Székely (2016), *Energy distance*, WIREs Computational Statistics 8(1), "
        "27–38, https://doi.org/10.1002/wics.1375; Székely & Rizzo (2013), *Energy statistics: "
        "A class of statistics based on distances*, Journal of Statistical Planning and "
        "Inference 143(8), 1249–1272, https://doi.org/10.1016/j.jspi.2013.03.018.",
        "With $M_{ab}$ the mean Euclidean distance over all ordered row pairs of groups $a$ and "
        "$b$ (a V-statistic, so within a group the zero self-pairs count), the energy distance "
        "between the empirical distributions is $E_{ab}=2M_{ab}-M_{aa}-M_{bb}\\ge 0$. The "
        "K-sample statistic is $T=\\sum_{a<b}\\frac{n_an_b}{n_a+n_b}E_{ab}$, as R "
        "`energy::eqdist.etest`. The Monte Carlo test permutes the group labels and reports "
        "$(1+b)/(1+B)$ with $b$ the draws where $T_{perm}\\ge T-\\sqrt{\\epsilon}|T|$; draws "
        "within the rounding estimate of that threshold are counted as undecidable, and a "
        "conservative p-value counts them as ties.",
        "Comparing the distributions of spectra (or of other coordinates) across instruments, "
        "campaigns or partitions without a bandwidth or kernel to choose.",
        "Rows must be exchangeable under the null. Euclidean distances weight every column "
        "equally and are scale dependent. Supported domain: finite values, nonzero $|x|$ in "
        "$[2^{-256}, 2^{256}]$ and a spread of at most $2^{32}$; other inputs return "
        "`N4M_ERR_UNSUPPORTED`. Distances come from local pairwise differences; sums and the "
        "combination are double-double and each $E$ carries a conservative rounding estimate "
        "(not a certified bound). Budgets (20 million pairs, 50 million cells, 10 million group "
        "pairs, 2.5 billion operations) are checked before allocation.",
        "The ABI-2 symbol `n4m_stats_energy_distance` in `n4m/metrics.h` is implemented in "
        "`cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsEnergyDistance`. "
        "`parity/generators/domain_shift_v1.py` writes `parity/fixtures/domain_shift_v1.json` "
        "(SciPy `cdist`, exact rational energies and permutation statistics), checked by "
        "`cpp/tests/test_domain_shift.cpp`.",
        "https://doi.org/10.1002/wics.1375; https://doi.org/10.1016/j.jspi.2013.03.018; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "parity/fixtures/domain_shift_v1.json",
    ),
    "diagnostics_pca_monitor": _entry(
        "PCA monitoring with out-of-fold empirical control limits",
        "Jackson (1991), *A User's Guide to Principal Components*, Wiley, "
        "https://doi.org/10.1002/0471725331; Nomikos & MacGregor (1995), *Multivariate SPC "
        "charts for monitoring batch processes*, Technometrics 37(1), 41–59, "
        "https://doi.org/10.1080/00401706.1995.10485888.",
        "A PCA is fitted on the reference rows (each fit centred on its own mean), keeping the "
        "components above the eigenvalue resolution $16\\,m\\,\\epsilon\\,\\lambda_1$ in every "
        "fold and full fit. For a row, $T^2=\\sum_a t_a^2/\\lambda_a$ and $Q$ is the squared norm "
        "of the explicit residual. Reference rows are evaluated out of fold and the limits are "
        "type-7 $(1-\\alpha)$ quantiles. A monitored row is counted beyond a limit when it "
        "exceeds it by more than the tolerance $\\tau=16\\,m\\,\\epsilon\\,\\lambda_1/\\lambda_k$ "
        "(relative for $T^2$, times the largest squared row norm for $Q$), and as within "
        "tolerance otherwise near the limit.",
        "Measuring how much of a new domain (another instrument, campaign or a set of new "
        "samples) lies beyond the score and residual ranges of a reference domain, with limits "
        "that do not assume normal scores and are not computed on the rows used for the fit.",
        "The tolerance is a conservative estimate, not a proven bound; rows within it are "
        "numerically undetermined and never reported as decisions. Limits are empirical and "
        "coarse with few reference rows; a fraction beyond a limit is descriptive, not a "
        "probability of failure. Supported domain: finite values, nonzero $|x|$ in "
        "$[2^{-256}, 2^{256}]$, spread at most $2^{32}$ (`N4M_ERR_UNSUPPORTED` otherwise); "
        "workloads above 10 billion operations or 50 million cells are refused.",
        "The ABI-2 symbol `n4m_stats_pca_monitor` in `n4m/metrics.h` is implemented in "
        "`cpp/src/c_api/c_api_preflight.cpp` with the shared PCA helper and wrapped in JS/WASM "
        "by `statsPcaMonitor`. `parity/fixtures/domain_shift_v1.json` (exact rational inverse "
        "covariance and axis-aligned cases, NumPy `linalg.svd`) is checked by "
        "`cpp/tests/test_domain_shift.cpp`.",
        "https://doi.org/10.1002/0471725331; https://doi.org/10.1080/00401706.1995.10485888; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "parity/fixtures/domain_shift_v1.json",
    ),
    "diagnostics_adjusted_rand_index": _entry(
        "Adjusted Rand index between two partitions",
        "Hubert & Arabie (1985), *Comparing partitions*, Journal of Classification 2, 193–218, "
        "https://doi.org/10.1007/BF01908075.",
        "From the contingency table $n_{ij}$ of two labelings with row sums $a_i$ and column "
        "sums $b_j$, $ARI=(\\sum_{ij}\\binom{n_{ij}}{2}-E)/(\\tfrac12[\\sum_i\\binom{a_i}{2}"
        "+\\sum_j\\binom{b_j}{2}]-E)$, with $E=\\sum_i\\binom{a_i}{2}\\sum_j\\binom{b_j}{2}/"
        "\\binom{n}{2}$. It is computed from pair-confusion counts, as scikit-learn "
        "`adjusted_rand_score`.",
        "Measuring the agreement of two clusterings of the same rows, for example HDBSCAN "
        "partitions on subsamples when assessing cluster stability.",
        "Every label value, including -1, is an ordinary class: callers must filter noise first. "
        "The result is NaN for fewer than two rows or for identical trivial partitions (one class "
        "or all singletons). The generic role's `trivial_partition='perfect_match'` option uses "
        "the scikit-learn 1.9.1 convention of returning 1.0. All matched comparisons are exact. "
        "ARI can be negative. "
        "The R numeric interface accepts integer labels from −2⁵³ to 2⁵³. The binding agrees with "
        "C++ inside that range and rejects labels outside it before computing ARI. The C ABI "
        "accepts the full signed 64-bit range.",
        "The ABI-2 symbol `n4m_preflight_adjusted_rand_index` in `n4m/metrics.h` is implemented "
        "in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by "
        "`preflightAdjustedRandIndex`. scikit-learn 1.9.1 reference values are pinned in "
        "`cpp/tests/test_hdbscan.cpp`.",
        "https://doi.org/10.1007/BF01908075; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_hdbscan.cpp",
    ),
    "diagnostics_hdbscan": _entry(
        "HDBSCAN* density-based hierarchical clustering",
        "Campello, Moulavi & Sander (2013), *Density-Based Clustering Based on Hierarchical "
        "Density Estimates*, in Advances in Knowledge Discovery and Data Mining (PAKDD 2013), "
        "Lecture Notes in Computer Science 7819, 160–172, "
        "https://doi.org/10.1007/978-3-642-37456-2_14 (HDBSCAN*, mutual reachability and the "
        "cluster hierarchy); Campello, Moulavi, Zimek & Sander (2015), *Hierarchical Density "
        "Estimates for Data Clustering, Visualization, and Outlier Detection*, ACM Transactions "
        "on Knowledge Discovery from Data 10(1), 1–51, https://doi.org/10.1145/2733381 "
        "(cluster stability, optimal flat extraction by excess of mass, and the GLOSH outlier "
        "score); McInnes & Healy (2017), *Accelerated Hierarchical Density Based Clustering*, "
        "2017 IEEE International Conference on Data Mining Workshops (ICDMW), 33–42, "
        "https://doi.org/10.1109/ICDMW.2017.12 (the accelerated algorithm of the `hdbscan` "
        "package; the accelerated tree search is not ported, the native code runs Prim on the "
        "implicit mutual-reachability graph as scikit-learn does).\n\n"
        "Reference implementations: Python `hdbscan` 0.8.44, McInnes, Healy & Astels (2017), "
        "*hdbscan: Hierarchical density based clustering*, The Journal of Open Source Software "
        "2(11), 205, https://doi.org/10.21105/joss.00205; scikit-learn 1.9.1 "
        "`sklearn.cluster.HDBSCAN`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in "
        "Python*, Journal of Machine Learning Research 12, 2825–2830, "
        "https://jmlr.org/papers/v12/pedregosa11a.html.",
        "The core distance of a row is the Euclidean distance to its `min_samples`-th nearest "
        "row, counting the row itself. The mutual-reachability distance is "
        "$d_m(a,b)=\\max(\\mathrm{core}(a),\\mathrm{core}(b),d(a,b))$. A minimum spanning tree "
        "over $d_m$ (Prim on the implicit graph) gives a single-linkage hierarchy. It is "
        "condensed with `min_cluster_size`, with density $\\lambda=1/d$, and clusters are "
        "selected by excess of mass (EOM, a node is replaced by its children only when their "
        "summed stability is strictly larger) or as leaves. The result has labels (-1 for "
        "noise, clusters numbered by increasing condensed-tree node), membership strengths "
        "(scikit-learn `probabilities_`), GLOSH outlier scores in $[0,1]$, cluster persistence "
        "and the condensed tree (parent, size, label, birth and death $\\lambda$, stability).",
        "Exploratory detection of dense sample groups and outliers in spectral or score spaces, "
        "without fixing the number of clusters in advance.",
        "Results depend on `min_cluster_size`, `min_samples`, `selection_method` and "
        "`allow_single_cluster`, and on the metric, here Euclidean on the supplied features. "
        "Membership is a relative strength, not a probability. Cost is quadratic in rows, and "
        "workloads above 2.5e9 distance products are refused; finite inputs with nonzero "
        "|x| in [2^-256, 2^256] and spread at most 2^32 are required. Equal-weight MST edges "
        "keep Prim insertion order, which scikit-learn leaves unspecified, so designs with "
        "tied mutual-reachability weights have a hierarchy that depends on row order.\n\n"
        "The hdbscan generic path qualifies four campaign scenarios. Pure noise, the "
        "continuum and duplicate rows exercise hierarchies sensitive to MST edge order. "
        "The frozen stable-tree fixtures check native condensed-tree structure and ABI behavior.",
        "The ABI-2 symbol `n4m_cluster_hdbscan` (`n4m/metrics.h`, since ABI 2.19.0) is a C++ "
        "port of scikit-learn 1.9.1 `sklearn.cluster.HDBSCAN` (`alpha` 1, no "
        "`cluster_selection_epsilon` or `max_cluster_size`), with GLOSH scores and persistence "
        "from scikit-learn-contrib/hdbscan 0.8.44 (BSD-3-Clause), in "
        "`cpp/src/core/clustering/_vendored/hdbscan.cpp`. Parameters of the generic procedure "
        "`diagnostics.hdbscan` (role `n4m.roles.Hdbscan`): `min_cluster_size` (default 5, at "
        "least 2), `min_samples` (unset means `min_cluster_size`, the scikit-learn convention; "
        "between 1 and the row count), `selection_method` (`eom` default, `leaf`; `selection` "
        "in the Python function), `allow_single_cluster` (default false). "
        "`parity/generators/hdbscan_v1.py` writes the "
        "reference fixture `parity/fixtures/hdbscan_v1.json`, which `cpp/tests/test_hdbscan.cpp` "
        "checks. Python `n4m.metrics.diagnostics.hdbscan`, JS/WASM `clusterHdbscan`.",
        "https://doi.org/10.1007/978-3-642-37456-2_14; "
        "https://doi.org/10.1145/2733381; "
        "https://doi.org/10.1109/ICDMW.2017.12; "
        "https://doi.org/10.21105/joss.00205; "
        + _REPO
        + "cpp/src/core/clustering/_vendored/hdbscan.cpp; "
        + _REPO
        + "parity/fixtures/hdbscan_v1.json; "
        + _REPO
        + "docs/dev/hdbscan.md",
    ),
    "diagnostics_group_means": _entry(
        "Equal-weight per-group column means",
        "Arithmetic mean of replicate measurements, summed with the error-free TwoSum "
        "transformation of Møller (1965), *Quasi double-precision in floating point addition*, "
        "BIT 5, 37–50, https://doi.org/10.1007/BF01975722.",
        "For each group $g$ and column $j$ the kernel returns $\\bar x_{gj}=\\frac1{n_g}\\sum_{i:g(i)=g}x_{ij}$, "
        "with equal weight per row. The sum is a double-double (TwoSum) accumulation divided "
        "once by $n_g$ with a fused remainder: relative error of order $n\\varepsilon$ for same-sign "
        "values, absolute error of order $n\\varepsilon\\max|x|$ otherwise.",
        "Aggregating homogeneous technical repeats of one physical sample (same instrument and "
        "campaign) into one row before fitting or validation, so repeats never weigh as "
        "independent samples.",
        "Declared numerical domain: finite values and every nonzero $|x|$ in $[2^{-256}, 2^{256}]$ "
        "(a summary, so no spread limit); outside it the kernel returns "
        "`N4M_ERR_UNSUPPORTED`. Every group needs at least one row; nonfinite values are refused "
        "(no mask). The mean is not a robust location estimate and does not reconcile repeats "
        "from different contexts.",
        "The ABI-2 symbol `n4m_stats_group_means` in `n4m/metrics.h` is implemented in "
        "`cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsGroupMeans`. "
        "`cpp/tests/test_group_means.cpp` checks exact dyadic means, a $2^{52}$ offset, scale "
        "sweeps, both sides of the domain boundaries and refusals.",
        "https://doi.org/10.1007/BF01975722; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_group_means.cpp",
    ),
    "diagnostics_paired_bootstrap": _entry(
        "Interval of the difference between two models",
        "Efron, B. (1987). Better Bootstrap Confidence Intervals. Journal of the American Statistical "
        "Association 82(397), 171-185. [DOI](https://doi.org/10.1080/01621459.1987.10478410). For groups: "
        "Field, C. A. and Welsh, A. H. (2007). Bootstrapping clustered data. Journal of the Royal Statistical "
        "Society Series B 69(3), 369-390. [DOI](https://doi.org/10.1111/j.1467-9868.2007.00593.x).",
        "Draw the samples, or complete groups of samples, with replacement and with both models together. "
        "Compute the metric of each model on each resample. The interval comes from the distribution of the "
        "differences, first model minus second.",
        "Comparison of two models on one test set or on out-of-fold predictions, with repeated scans or "
        "samples of one origin kept together.",
        "The interval holds for the two fitted models, not for another training set. With 10 to 40 groups, "
        "an interval at 95 % contains the true difference 86 to 92 times in 100. Without the groups it does "
        "so 64 to 68 times in 100 when the samples of a group share an error.",
        "The defaults and the draws are those of `scipy.stats.bootstrap`, so the same seed gives the same "
        "resamples. A resample without a defined $R^2$ is left out and counted.",
        _REPO + "cpp/src/core/paired_bootstrap.cpp; " + _REPO + "parity/paired_bootstrap_reference.py; "
        + _REPO + "bindings/python/tests/test_paired_bootstrap.py",
    ),
    "diagnostics_regression_scores": _entry(
        "RMSE, MAE and R² from explicit residuals",
        "Standard regression scores, summed with the error-free TwoSum transformation of "
        "Møller (1965), *Quasi double-precision in floating point addition*, BIT 5, 37–50, "
        "https://doi.org/10.1007/BF01975722.",
        "With residuals $e_i=y_i-\\hat y_i$, $\\mathrm{RMSE}=\\sqrt{\\sum e_i^2/n}$, "
        "$\\mathrm{MAE}=\\sum|e_i|/n$ and $R^2=1-\\sum e_i^2/\\sum (y_i-\\bar y)^2$. The mean "
        "$\\bar y$ is a double-double value and every deviation is explicit; all sums are "
        "double-double, so no large nearly-equal accumulations are subtracted.",
        "Scoring out-of-fold predictions and reference predictors (for example a fold-train mean) "
        "on identical rows.",
        "Declared numerical domain: finite values, every nonzero $|x|$ in $[2^{-256}, 2^{256}]$ and "
        "a spread $\\max|x|/\\min_{x\\ne0}|x|\\le 2^{32}$ per vector; outside it the kernel "
        "returns `N4M_ERR_UNSUPPORTED`. RMSE and MAE have relative errors of order $n\\varepsilon$, "
        "$R^2$ an absolute error of order $n\\varepsilon(1+SSE/SST)$. $R^2$ is published as a "
        "significand times a power of two, so a ratio $SSE/SST\\ge 2^{999}$ (possible inside the "
        "domain) is reported scaled. For a constant response, the default gives 1 for exact "
        "predictions and 0 otherwise. The `ieee` option gives scikit-learn's `force_finite=False` "
        "convention including NaN for singleton scores. The `undefined` option preserves "
        "the historical constant-target NaN convention.",
        "The ABI-2 symbol `n4m_stats_regression_scores` in `n4m/metrics.h` is implemented in "
        "`cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsRegressionScores`. "
        "`cpp/tests/test_group_means.cpp` checks exact dyadic scores, scale sweeps, a $2^{52}$ "
        "offset, an exact one-ulp case and the domain boundaries.",
        "https://doi.org/10.1007/BF01975722; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "cpp/tests/test_group_means.cpp",
    ),
    "diagnostics_permanova": _entry(
        "PERMANOVA of one categorical term on Euclidean distances",
        "Anderson (2001), *A new method for non-parametric multivariate analysis of variance*, "
        "Austral Ecology 26, 32–46, https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x; "
        "McArdle & Anderson (2001), *Fitting multivariate models to community data: a comment "
        "on distance-based redundancy analysis*, Ecology 82, 290–297, "
        "https://doi.org/10.1890/0012-9658(2001)082[0290:FMMTCD]2.0.CO;2; Anderson & ter Braak "
        "(2003), *Permutation tests for multi-factorial analysis of variance*, Journal of "
        "Statistical Computation and Simulation 73, 85–113, https://doi.org/10.1080/00949650215733; "
        "Anderson (2001), *Permutation tests for univariate or multivariate analysis of variance "
        "and regression*, Canadian Journal of Fisheries and Aquatic Sciences 58, 626–639, "
        "https://doi.org/10.1139/f01-004.",
        "With Euclidean distances the PERMANOVA sums of squares are traces of projections of the "
        "centered coordinates. For a term given strata in the additive model strata + term, "
        "$SS_{term}=SS(strata+term)-SS(strata)$ is computed from the reduced normal equations "
        "$M_{ab}=\\delta_{ab}n_a-\\sum_s n_{as}n_{bs}/n_s$ after dropping one reference level per "
        "connected component of the level-stratum occupancy graph, whose count $c$ gives the "
        "identifiable df $=$ levels $-\\,c$ (0 when the term is aliased with the strata). "
        "pseudo-$F=(SS_{term}/df_{term})/(SS_{res}/df_{res})$. The Monte Carlo test permutes rows "
        "only inside their stratum, counts permuted $F\\ge F_{obs}-\\sqrt{\\epsilon}$ as vegan "
        "`anova.cca`, and reports $(1+b)/(1+B)$. A second symbol tests the term given the "
        "additive main effects of condition factors by Freedman–Lane permutation: the residuals "
        "$E$ of the reduced model are permuted, $\\hat Y_{red}+PE$ is refitted on both designs and "
        "the partial pseudo-F is compared in the same way.",
        "Exploratory variance partition of a multivariate structure (for example PCA scores of "
        "spectra) by categorical design factors such as instrument or campaign, with explicit "
        "detection of factors that cannot be separated from the others.",
        "The test assumes exchangeable rows inside each stratum: it tests the term together with "
        "any interaction with the strata, and a stratum where the term is constant contributes "
        "nothing. A significant result can reflect dispersion as well as location differences "
        "(see PERMDISP). The Freedman–Lane test is approximate (exchangeable reduced-model "
        "residuals) and tests the main effect given the other main effects only. Only the "
        "Euclidean metric on the supplied coordinates is offered. "
        "Inputs outside the supported numerical domain (nonzero $|x|$ in $[2^{-256},2^{256}]$, "
        "max/min nonzero $|x|$ at most $2^{32}$) return `N4M_ERR_UNSUPPORTED` before "
        "any computation. A pseudo-F is undefined only when its residual SS is exactly zero; "
        "otherwise it is published with a resolution ratio (a conservative first-order error "
        "estimate of the residual SS divided by it) and flagged numerically unresolved when "
        "that ratio is at least 1. "
        "Terms above 2048 levels and workloads above 250 million operations return "
        "`N4M_ERR_UNSUPPORTED`.",
        "The ABI-2 symbols `n4m_stats_permanova` and `n4m_stats_permanova_freedman_lane` in "
        "`n4m/metrics.h` are implemented in `cpp/src/c_api/c_api_preflight.cpp` and wrapped in "
        "JS/WASM by `statsPermanova` and `statsPermanovaFreedmanLane`. Draws "
        "reuse the PCG64 generator seeded like `numpy.random.default_rng`; the optional "
        "`draws` input replaces them with recorded permutations (one permutation of "
        "$0..n-1$ per draw; within strata, one record per stratum in ascending stratum code "
        "over the stratum's rows in ascending order). Primary reference: R vegan 2.7.3 "
        "`adonis2` (Euclidean), whose permutation matrix is recorded and replayed: 4 cells "
        "(unrestricted with 199 and 999 permutations, within-strata `by = 'margin'`, "
        "Freedman–Lane `by = 'margin'`) agree on the sums of squares, R², pseudo-F, df and "
        "p-value to 3.6e-13 absolute, inside atol 1e-12 + rtol 1e-10. Re-run: "
        "`python -m benchmarks.cross_binding.qualify_draws_published --library "
        "build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.permanova`. "
        "`parity/generators/permanova_v1.py` writes `parity/fixtures/permanova_v1.json` (NumPy "
        "least squares on full one-hot designs, scikit-bio `permanova`, NumPy permutation "
        "counts, a Freedman–Lane refit oracle), checked by `cpp/tests/test_permanova.cpp`.",
        "https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x; "
        "https://doi.org/10.1890/0012-9658(2001)082[0290:FMMTCD]2.0.CO;2; "
        "https://doi.org/10.1080/00949650215733; "
        "https://doi.org/10.1139/f01-004; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "parity/fixtures/permanova_v1.json",
    ),
    "diagnostics_permdisp": _entry(
        "PERMDISP test of multivariate dispersion",
        "Anderson (2006), *Distance-based tests for homogeneity of multivariate dispersions*, "
        "Biometrics 62, 245–253, https://doi.org/10.1111/j.1541-0420.2005.00440.x.",
        "Each row's Euclidean distance $z_i$ to its group centroid is computed, then a one-way "
        "ANOVA $F$ compares the groups' mean distances. As in vegan `betadisper(type = "
        "\"centroid\")` and `permutest`, the Monte Carlo test permutes the ANOVA residuals "
        "$z_i-\\bar z_{g(i)}$ over all rows, refits and counts permuted $F\\ge F_{obs}-\\sqrt{\\epsilon}$.",
        "Reporting whether groups differ in spread, alongside a PERMANOVA whose location test "
        "is sensitive to dispersion differences.",
        "The residual-permutation test is approximate. Dispersion differences neither validate "
        "nor invalidate exchangeability or a PERMANOVA result. Only centroids are offered (not "
        "the spatial median variant). "
        "Inputs outside the supported numerical domain (nonzero $|x|$ in $[2^{-256},2^{256}]$, "
        "max/min nonzero $|x|$ at most $2^{32}$) return `N4M_ERR_UNSUPPORTED` before "
        "any computation. A pseudo-F is undefined only when its residual SS is exactly zero; "
        "otherwise it is published with a resolution ratio (a conservative first-order error "
        "estimate of the residual SS divided by it) and flagged numerically unresolved when "
        "that ratio is at least 1. "
        "Workloads above 250 million operations return "
        "`N4M_ERR_UNSUPPORTED`.",
        "The ABI-2 symbol `n4m_stats_permdisp` in `n4m/metrics.h` is implemented in "
        "`cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `statsPermdisp`. "
        "The generic procedure can replay the residual permutations generated by vegan "
        "2.7.3. The two recorded designs agreed within 3.8e-14 absolute across their "
        "distances and ANOVA outputs.",
        "https://doi.org/10.1111/j.1541-0420.2005.00440.x; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "parity/fixtures/permanova_v1.json",
    ),
    "diagnostics_variance_components": _entry(
        "One-way random-effects variance components (REML) and their intervals",
        "Patterson & Thompson (1971), *Recovery of inter-block information when block sizes are "
        "unequal*, Biometrika 58(3), 545–554, https://doi.org/10.1093/biomet/58.3.545 (the "
        "restricted likelihood); Harville (1977), *Maximum Likelihood Approaches to Variance "
        "Component Estimation and to Related Problems*, Journal of the American Statistical "
        "Association 72(358), 320–338, https://doi.org/10.1080/01621459.1977.10480998 (the "
        "score equations); Searle (1971), *Linear Models*, Wiley, New York (ISBN 0471769509), "
        "to which the exact balanced ICC interval is attributed in the ABI header (the book has "
        "no DOI and the section was not verified).\n\n"
        "Reference implementations: R `lme4::lmer` 2.0.1, Bates, Mächler, Bolker & Walker "
        "(2015), *Fitting Linear Mixed-Effects Models Using lme4*, Journal of Statistical "
        "Software 67(1), https://doi.org/10.18637/jss.v067.i01; statsmodels 0.15.0 `MixedLM`, "
        "Seabold & Perktold (2010), *Statsmodels: Econometric and Statistical Modeling with "
        "Python*, Proceedings of the 9th Python in Science Conference, 92–96, "
        "https://doi.org/10.25080/Majora-92bf1922-011; SciPy `chi2.ppf` and `f.ppf`, Virtanen "
        "et al. (2020), *SciPy 1.0: fundamental algorithms for scientific computing in Python*, "
        "Nature Methods 17(3), 261–272, https://doi.org/10.1038/s41592-019-0686-2; R "
        "`stats::qchisq` and balanced one-way ANOVA, R Core Team (2024), *R: A Language and "
        "Environment for Statistical Computing*, https://www.R-project.org/ (R 4.3.3).",
        "For $x_{ij}=\\mu+u_i+e_{ij}$ with $u_i\\sim N(0,\\sigma_b^2)$ and "
        "$e_{ij}\\sim N(0,\\sigma_w^2)$, REML maximises the restricted likelihood. With "
        "$\\gamma=\\sigma_b^2/\\sigma_w^2$ and $a_i=\\gamma+1/r_i$, $\\sigma_w^2$ profiles "
        "out as $(SSW+Q(\\gamma))/(N-1)$, $Q$ the $1/a_i$-weighted sum of squares of the group "
        "means. The one-dimensional criterion is gridded on $\\gamma$ and its derivative bisected; "
        "$\\gamma=0$ is kept when the derivative there is non-negative. ICC(1) is "
        "$\\sigma_b^2/(\\sigma_b^2+\\sigma_w^2)$. Intervals: $\\sqrt{SSW/\\chi^2}$ on $N-g$ "
        "degrees of freedom for the within SD; for balanced groups, "
        "$F_L=F/F_{1-\\alpha/2}(g-1,N-g)$, $F_U=F\\,F_{1-\\alpha/2}(N-g,g-1)$ and "
        "$(F_*-1)/(F_*+r-1)$; otherwise percentiles of a cluster bootstrap.",
        "Repeatability of spectral bands from technical replicates when samples carry unequal "
        "numbers of acquisitions, including unreplicated samples.",
        "The model assumes normal, homoscedastic within-group errors and independent groups; the "
        "chi-square interval of the within SD needs only the first two. The balanced exact "
        "interval is not truncated to [0, 1]. Bootstrap percentiles are unreliable with few "
        "resampling units; replicates without within-group degrees of freedom are counted as "
        "invalid. Boundary estimates ($\\sigma_b^2=0$ or $\\sigma_w^2=0$) are flagged per feature. "
        "Measured percentile coverage at 95 % nominal is 0.86-0.94 for 20 to 60 groups "
        "(`parity/generators/variance_components_coverage.py`); the intervals are exploratory. "
        "With K distinct group sizes the score has the sign of a polynomial of degree at most "
        "4K-3, so balanced designs are unimodal; for unbalanced designs a likelihood maximum "
        "lying inside one grid cell (1/8 decade of gamma) can be missed. Supported domain: "
        "nonzero |x| in [2^-256, 2^256] with spread <= 2^32; outside it the call is refused.\n\n"
        "VCA qualifies the balanced interior REML estimates and residual SD intervals. "
        "The lme4 optimizer comparison qualifies the two declared fixtures within its recorded "
        "point-estimate warning, checked against the restricted likelihood and variance scores.",
        "The ABI-2 symbols `n4m_stats_variance_components_reml` and "
        "`n4m_stats_variance_components_intervals` (`n4m/metrics.h`, since ABI 2.20.0) are "
        "implemented in `cpp/src/c_api/c_api_variance_components.cpp` and "
        "`cpp/src/core/variance_components.cpp`, with chi-square and F quantiles in "
        "`cpp/src/core/common/distributions.cpp`. The generic procedure "
        "`diagnostics.variance_components` (Python `n4m.roles.VarianceComponents`) takes the "
        "group identifiers as input, an optional `valid_mask` and `within_sd_confidence` "
        "(default 0, meaning no interval); the Python function is "
        "`n4m.metrics.diagnostics.variance_components`. Bootstrap draws follow "
        "`numpy.random.default_rng(seed).integers`. `cpp/tests/test_variance_components.cpp` "
        "pins dense-REML, statsmodels 0.15.0 and SciPy 1.18.1 references. JS/WASM wraps them as "
        "`statsVarianceComponentsReml` and `statsVarianceComponentsIntervals`.",
        "https://doi.org/10.1093/biomet/58.3.545; "
        "https://doi.org/10.1080/01621459.1977.10480998; "
        "https://doi.org/10.18637/jss.v067.i01; "
        + _REPO
        + "cpp/src/core/variance_components.cpp; "
        + _REPO
        + "cpp/tests/test_variance_components.cpp",
    ),
    "diagnostics_cluster_jaccard_matrix": _entry(
        "Jaccard overlap between the clusters of two partitions",
        "Jaccard (1912), *The distribution of the flora in the alpine zone*, New Phytologist "
        "11(2), 37–50, https://doi.org/10.1111/j.1469-8137.1912.tb05611.x; Hennig (2007), "
        "*Cluster-wise assessment of cluster stability*, Computational Statistics & Data "
        "Analysis 52(1), 258–271, https://doi.org/10.1016/j.csda.2006.11.025.",
        "For two labelings of the same $n$ elements, unassigned (negative) labels belong to no "
        "cluster. The kernel counts $|A_i|$, $|B_j|$ and $|A_i\\cap B_j|$ and returns "
        "$J_{ij}=|A_i\\cap B_j|/(|A_i|+|B_j|-|A_i\\cap B_j|)$ for every cluster pair, NaN when "
        "both clusters are empty.",
        "Matching the clusters of a resampled or perturbed partition to a reference partition, "
        "for example to count how often each reference cluster reappears under subsampling.",
        "The Jaccard index ignores unassigned elements and cluster shape; the caller restricts "
        "both labelings to the elements they share. Matching and thresholds are the caller's "
        "protocol (see `n4m_linear_sum_assignment`). The matrix is limited to 100 million cells.",
        "The ABI-2 symbol `n4m_cluster_jaccard_matrix` in `n4m/metrics.h` is implemented in "
        "`cpp/src/c_api/c_api_preflight.cpp` and wrapped in JS/WASM by `clusterJaccardMatrix`. "
        "`parity/generators/cluster_matching_null_v1.py` writes scikit-learn 1.9.1 "
        "`contingency_matrix` references to `parity/fixtures/cluster_matching_null_v1.json`, "
        "which `cpp/tests/test_cluster_matching_null.cpp` checks exactly.",
        "https://doi.org/10.1111/j.1469-8137.1912.tb05611.x; "
        "https://doi.org/10.1016/j.csda.2006.11.025; "
        + _REPO
        + "cpp/src/c_api/c_api_preflight.cpp; "
        + _REPO
        + "parity/fixtures/cluster_matching_null_v1.json",
    ),
    "diagnostics_linear_sum_assignment": _entry(
        "Rectangular linear sum assignment",
        "Crouse (2016), *On implementing 2D rectangular assignment algorithms*, IEEE "
        "Transactions on Aerospace and Electronic Systems 52(4), 1679–1696, "
        "https://doi.org/10.1109/TAES.2016.140952; Kuhn (1955), *The Hungarian method for the "
        "assignment problem*, Naval Research Logistics Quarterly 2, 83–97, "
        "https://doi.org/10.1002/nav.3800020109.",
        "For a cost matrix $C$ with $r$ rows and $c$ columns, the kernel finds a one-to-one "
        "assignment of $\\min(r,c)$ row/column pairs that minimizes (or maximizes) "
        "$\\sum C_{i,\\sigma(i)}$, by successive shortest augmenting paths with dual "
        "variables. A $+\\infty$ cost forbids a pair.",
        "Matching clusters across partitions by maximum total Jaccard overlap, and other "
        "one-to-one assignment problems.",
        "Inside the declared numerical domain (nonzero |cost| in [2^-256, 2^256], spread at most "
        "2^32; other inputs are refused) duals and path costs are exact 192-bit fixed-point "
        "integers, so the result is an exact optimum even where SciPy's double arithmetic loses "
        "small differences next to large costs. Among optimal assignments, the returned one follows SciPy's tie order (columns scanned "
        "from last to first, unassigned columns first on equal reduced cost), so equal-cost "
        "solutions are reproducible but arbitrary. NaN and $-\\infty$ costs are invalid; a "
        "matrix without a feasible assignment returns `N4M_ERR_NUMERICAL_FAILURE`. Cost is "
        "$O(rc\\min(r,c))$ exact-arithmetic operations and is limited to 1e8.",
        "The ABI-2 symbol `n4m_linear_sum_assignment` in `n4m/metrics.h` is a port of SciPy "
        "1.18.1 `scipy.optimize.linear_sum_assignment` (BSD-3-Clause) in "
        "`cpp/src/core/optimization/_vendored/rectangular_lsap.cpp`, wrapped in JS/WASM by "
        "`linearSumAssignment`. `parity/fixtures/cluster_matching_null_v1.json` pins SciPy "
        "assignments on square, wide, tall, tied, forbidden and maximized matrices, checked "
        "exactly by `cpp/tests/test_cluster_matching_null.cpp`.",
        "https://doi.org/10.1109/TAES.2016.140952; "
        "https://doi.org/10.1002/nav.3800020109; "
        + _REPO
        + "cpp/src/core/optimization/_vendored/rectangular_lsap.cpp; "
        + _REPO
        + "parity/fixtures/cluster_matching_null_v1.json",
    ),
    "utilities_hotelling_t2": _entry(
        "Standalone PCA Hotelling T² statistic",
        "Hotelling (1931), *The Generalization of Student's Ratio*, Annals of Mathematical "
        "Statistics 2, 360–378, https://doi.org/10.1214/aoms/1177732979.",
        "The input matrix is column-centered with a corrected two-pass mean (constant columns "
        "centre to exact zeros) and decomposed by compact SVD. Only resolved directions enter, "
        "$\\sigma_j > 16\\max(n,p)\\,\\varepsilon\\,\\sigma_1$; with $r\\le k$ of them, "
        "$T_i^2=\\sum_{j=1}^r t_{ij}^2/\\lambda_j=(n-1)\\sum_{j=1}^r u_{ij}^2$, evaluated in the "
        "second, scale-invariant form. The upper control limit is "
        "$r(n-1)(n+1)/[n(n-r)]\\,F_{1-\\alpha}(r,n-r)$, solved directly in the UCL $G$: with "
        "$\\kappa=(n^2-1)/n$, $G/(\\kappa+G)$ follows a Beta$(r/2,(n-r)/2)$ law whose small tail "
        "(upper for $\\alpha\\le 0.5$, lower otherwise) is evaluated in logarithms from "
        "$G/\\kappa$ and inverted by bisection on the normal doubles; $r=0$ gives $T^2=0$ and "
        "UCL $0$.",
        "Flagging multivariate score-space extremes directly from a calibration matrix when no "
        "PLS model object is involved.",
        "The implementation requires `rows >= cols`, $k< n$, finite dense F64 data, and treats "
        "the same input as both PCA fit and scored set. The limit applies to a new row, so fewer "
        "than $\\alpha$ of the scored rows exceed it: 0.009 instead of 0.05 for 30 normal rows and "
        "three components. The finite-sample F limit assumes the "
        "classical approximately normal model. The measured relative error of the UCL is below "
        "$10^{-12}$ against mpmath references ($n$ up to $10^6$, $\\alpha$ from $10^{-300}$ to "
        "$1-2^{-53}$), not a proven bound and not uniform in the rank: columns 1–127 of $H_{128}$ "
        "with $k=127$ and $\\alpha=10^{-100}$ give $7.2\\times10^{-12}$. A UCL that is not a finite normal double (only for "
        "extreme $\\alpha$, e.g. $n=3$, $r=1$, $\\alpha<7.4\\times10^{-309}$) returns "
        "`N4M_ERR_NUMERICAL_FAILURE`.",
        "`n4m.outlier_detection.hotelling_t2` wraps the stateless ABI-2 symbol "
        "`n4m_outlier_detection_hotelling_t2`; SVD, statistic, and UCL are in "
        "`cpp/src/core/utilities/hotelling_t2.c`.",
        "https://doi.org/10.1214/aoms/1177732979; "
        + _REPO
        + "cpp/src/core/utilities/hotelling_t2.c",
    ),
    "utilities_q_residuals": _entry(
        "Standalone PCA Q residuals (squared prediction error)",
        "Jackson & Mudholkar (1979), *Control Procedures for Residuals Associated With "
        "Principal Component Analysis*, Technometrics 21, 341–349, "
        "https://doi.org/10.1080/00401706.1979.10489779.",
        "After column centering (the corrected two-pass mean shared with Hotelling T²) and "
        "compact SVD, the first $k$ components reconstruct each row. $Q_i=\\|x_i-\\hat "
        "x_i\\|_2^2$. The upper limit uses the Jackson–Mudholkar moment approximation from "
        "residual eigenvalue sums $\\theta_1,\\theta_2,\\theta_3$ and the upper standard-normal "
        "quantile $c_\\alpha$ at $\\alpha$, with the signed "
        "$h_0=1-2\\theta_1\\theta_3/(3\\theta_2^2)$: $\\theta_1[1+c_\\alpha h_0\\sqrt{2\\theta_2}/"
        "\\theta_1+\\theta_2h_0(h_0-1)/\\theta_1^2]^{1/h_0}$. For $h_0<0$, $(Q/\\theta_1)^{h_0}$ "
        "decreases with Q, so the upper quantile of Q is the lower quantile of the approximating "
        "normal (Nomikos & MacGregor 1995, appendix B); the limit is continuous through $h_0=0$. "
        "Everything runs at one power-of-two scale and is rescaled at the "
        "end, so the moments cannot overflow or underflow, and scaling X by $2^s$ scales Q and "
        "the UCL by exactly $4^s$.",
        "Detecting observations whose variation lies outside a retained PCA subspace, "
        "complementing score-space Hotelling T².",
        "The implementation requires `rows >= cols` and fits/scores the same matrix. When no "
        "residual direction is resolved ($k=p$, constant X, or numerical rank at most $k$), Q "
        "and the UCL are exactly 0, a documented state rather than a measurement; Q values at "
        "or below $(16\\max(n,p)\\,\\varepsilon\\,\\sigma_1)^2$ are rounding noise. Values that are "
        "not representable, or a non-positive Jackson–Mudholkar base, return "
        "`N4M_ERR_NUMERICAL_FAILURE`: the approximation then has no $\\alpha$-quantile. The base "
        "is always positive when $h_0c_\\alpha\\ge0$, and when $h_0<0$ with "
        "$\\alpha\\ge1-\\Phi(\\sqrt2)\\approx0.0786$; it can be non-positive for $h_0>0$ with "
        "$\\alpha>0.5$, or for $h_0<0$ with a smaller $\\alpha$ (uneven residual spectra, e.g. "
        "one residual eigenvalue 36.5 next to 159 equal to 1 at $\\alpha=0.01$). The "
        "normal-quantile approximation has a relative error of about $1.15\\times10^{-9}$. "
        "The Jackson–Mudholkar approximation "
        "can be poor for small samples, nonnormal residuals, or near-degenerate residual "
        "eigenvalues.",
        "`n4m.outlier_detection.q_residuals` wraps "
        "`n4m_outlier_detection_q_residuals`; reconstruction and the moment-based UCL are in "
        "`cpp/src/core/utilities/q_residuals.c`.",
        "https://doi.org/10.1080/00401706.1979.10489779; "
        + _REPO
        + "cpp/src/core/utilities/q_residuals.c",
    ),
    "utilities_signal_type_detector": _entry(
        "Heuristic spectral signal-type detector",
        "No canonical scientific paper defines these thresholds. This is an n4m compatibility "
        "heuristic, and `signal_type_detector.c` is the authoritative specification.",
        "NaN-skipping global min, max, mean, and standard deviation first detect centered, "
        "standardized, or derivative-like data and return `UNKNOWN`. Otherwise range/mean rules "
        "score absorbance, fractional/percent reflectance, and fractional/percent transmittance. "
        "Optional wavelength cues near 1450, 1940, and 2500 nm adjust scores; confidence is the "
        "best score divided by the score sum and is thresholded.",
        "Advisory detection of likely raw signal units before choosing absorbance or percentage "
        "conversion in an ingestion workflow.",
        "Reflectance and transmittance ranges overlap, so classification is inherently "
        "ambiguous. Water-band cues assume wavelengths in nm and representative NIR coverage. "
        "The enum contains additional types that this heuristic does not currently score.",
        "`n4m.transform.signal_conversion.signal_type_detector` wraps "
        "`n4m_transform_signal_type_detector`; all thresholds and the 256-byte reason string are "
        "defined in `cpp/src/core/utilities/signal_type_detector.c`.",
        _REPO + "cpp/src/core/utilities/signal_type_detector.c",
    ),
    "utilities_transfer_metrics": _entry(
        "Source–target representation transfer metrics",
        "Kornblith, Norouzi, Lee & Hinton (2019), *Similarity of Neural Network "
        "Representations Revisited*, PMLR 97, 3519–3529 "
        "([ICML proceedings](https://proceedings.mlr.press/v97/kornblith19a.html)). "
        "Venna & Kaski (2001), ICANN, LNCS 2130, 485–491 "
        "([DOI](https://doi.org/10.1007/3-540-44668-0_68)); Lee & Verleysen (2009), "
        "*Quality assessment of dimensionality reduction: Rank-based criteria*, "
        "Neurocomputing 72(7–9), 1431–1443 ([DOI](https://doi.org/10.1016/j.neucom.2008.12.017)).",
        "Declare equal, corresponding row order with `paired=true`. Linear CKA then "
        "compares the centered input representations. The separate-PCA covariance "
        "metric `covariance_similarity` also accepts unpaired domains. Trustworthiness "
        "compares the common-length prefix of the separately fitted PCA scores and "
        "requires `1 <= k_neighbors < min(n_source, n_target) / 2`.",
        "Comparing source and target representations around calibration transfer.",
        "Unpaired and constant representations yield NaN for CKA. Centroid and spread use a "
        "single PCA fitted on the stacked domains. A shared origin preserves mean shifts along "
        "the retained axes. Align features first. Unequal widths yield NaN for both distances. "
        "Spread subsampling depends on `seed`. Set `compute_trust=false` in the procedure to "
        "omit trustworthiness.",
        "ABI 2.29 adds `n4m_domain_adaptation_transfer_metrics_compute_v2` and "
        "`n4m_transfer_metrics_v2_t`. The legacy layout retains its covariance value "
        "in the historical field. R exposes the paired flag through "
        "its transfer metrics procedure constructor. The authors' notebook and scikit-learn 1.9.1 "
        "agree with native CKA and trustworthiness on the three "
        "ten-row audit matrices. NumPy SVD covers the separate isometric subspace profile.",
        _REPO + "cpp/src/core/utilities/transfer_metrics.c",
    ),
    "utilities_transfer_choice": _entry(
        "Choice of the preprocessing for a second instrument",
        "The score is a rule of n4m. For the practice of calibration transfer: Workman, J. J. (2018). A Review of "
        "Calibration Transfer Practices and Instrument Differences in Spectroscopy. Applied Spectroscopy 72(3), 340-365. "
        "[DOI](https://doi.org/10.1177/0003702817736064).",
        "Apply each candidate to the spectra of both instruments and score how much closer it brings them. Then join the "
        "best candidates in longer chains.",
        "Spectra of a second instrument without samples measured on both.",
        "Four of the nine measures make the score: centroid distance, covariance similarity, spread distance and the "
        "explained variance ratio of the first instrument. The five others are reported only. The score reads no target.",
        "The reference applies the candidates with NumPy, SciPy and PyWavelets, measures the two sets and searches the "
        "chains. It imports no n4m code.",
        _REPO + "cpp/src/core/utilities/transfer_choice.cpp; " + _REPO + "parity/transfer_choice_reference.py",
    ),
}
