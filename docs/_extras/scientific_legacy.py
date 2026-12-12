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
        "Predictions remain linear in X; component count and preprocessing must be validated without leaking validation samples.",
        _src("cpp/src/core/model.cpp"),
    ),
    "pcr": (
        "Baseline regression after unsupervised variance compression, especially when comparison with response-guided PLS is informative.",
        "High-variance PCs need not predict Y, so PCR can discard low-variance predictive directions.",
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
        "Exploratory group selection with predefined wavelength groups when post-fit coefficient shrinkage is acceptable.",
        "The penalty acts on predictive coefficient groups after the latent fit. Its units depend on input and target scaling. Tune it on validation data.\n\n"
        "Portable n4m C++ is the baseline in both execution modes. An adapted control applies group shrinkage to the coefficients of `pls::simpls.fit`. "
        "The separate `sgPLS::gPLS` 1.8.1 comparison uses standardized inputs and selects groups while fitting latent loadings. "
        "Its group count and n4m's post-fit penalty specify different estimators. The results table reports the resulting prediction differences. "
        "[Package reference](https://search.r-project.org/CRAN/refmans/sgPLS/html/sgPLS.html)",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "fused_sparse_pls": (
        "Exploratory smoothing of adjacent regression coefficients for ordered spectral variables.",
        "This is four fixed neighbour-averaging passes, not a fused-lasso/total-variation optimizer; l1_lambda uses post-SIMPLS group shrinkage.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "sparse_pls_da": (
        "Sparse multiclass discrimination with one-hot responses and an interpretable wavelength subset.",
        "The prediction surface emits an argmax class and one-hot output, not calibrated softmax probabilities.",
        _src("cpp/src/c_api/c_api_method_result.cpp"),
    ),
    "bagging_pls": (
        "Reducing variance by averaging PLS models fitted to bootstrap samples.",
        "Bootstrap averaging does not correct systematic bias, and training cost grows with the number of estimators.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "boosting_pls": (
        "Stagewise fitting of linear PLS base learners to residuals when shrinkage across rounds improves stability.",
        "The summed coefficient vectors still define a linear predictor; this implementation cannot recover general nonlinear X--Y relations.",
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
        "Exploring the continuum between covariance-driven PLS and inverse-covariance/OLS-like directions.",
        "The package archives record tau and the solver with each comparison. "
        "JICO defines gamma values of 0 for OLS and 0.5 for PLS, with large gamma values approaching PCR. "
        "A measured difference at equal numeric tau and gamma describes the two documented profiles.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "kernel_pls_rbf": (
        "Nonlinear calibration when similarity in a chosen kernel space is scientifically plausible.",
        "Prediction needs all training rows, costs O(n_train*n_new), and training stores an O(n_train^2) Gram matrix; kernel parameters require nested validation.",
        _src("cpp/src/core/kernel_pls.cpp"),
    ),
    "lw_pls": (
        "Local nonlinear calibration where each query is well represented by nearby calibration samples.",
        "Each query gets a separate weighted model. Distance scaling, bandwidth, and poor neighbourhood coverage can dominate predictions.\n\n"
        "The weighted-mode reference is `lwpls::lwpls_fit` 0.3.0 on R 4.3.3. The four single-response scenarios cover tall normal and wide Student-t designs with one and two components. "
        "The R fit uses every calibration row and Euclidean distances with `localization = max(1, n_neighbors / 2)`. Global scaling, robust weighting, and sparsity are disabled. "
        "Direct and nirs4all SDK runs use the same calibration and held-out rows. The query-local scikit-learn PLSRegression fit is an adapted control. "
        "The nearest-neighbor mode requires its own reference qualification. [Package reference](https://cran.r-project.org/web/packages/lwpls/refman/lwpls.html)",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "gpr_pls": (
        "Gaussian-process regression on a low-dimensional PLS representation when smooth nonlinear residual structure is expected.",
        "length_scale and noise_level are fixed inputs, amplitude is one, and no marginal-likelihood optimizer is run; seed is currently unused.",
        _src("cpp/src/core/gpr_pls.cpp"),
    ),
    "mb_pls": (
        "Joint calibration from explicitly defined predictor blocks such as instruments, spectral ranges, or sensor families.",
        "Block scaling determines influence; concatenation-compatible outputs should not be interpreted as proving block-specific causality.",
        _src("cpp/src/core/mb_pls.cpp"),
    ),
    "mir_pls": (
        "Experimental inverse-regression calibration in which a SIMPLS map from Y to X is algebraically inverted.",
        "This is an implementation-specific regularized pseudoinverse, not a standard mid-infrared preprocessing method or canonical MIR-PLS algorithm.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "so_pls": (
        "Sequential modelling of ordered data blocks after orthogonalizing each new block against previous block scores.",
        "Results depend on block order and component allocation; validation must repeat the complete sequential procedure.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "on_pls": (
        "Multi-block exploratory modelling that separates globally joint, locally joint, and unique variation.",
        "Component interpretation is sensitive to block scaling and rank choices; predictive claims require external validation.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "rosa": (
        "Response-oriented sequential extraction across blocks when each component should be assigned to a contributing block.",
        "Greedy block selection and block scaling can change the extraction order and the resulting interpretation.\n\n"
        "The stock R reference is `multiblock::rosa(canonical = TRUE)` 0.8.10. Direct and SDK qualification covers one and two components on tall normal and wide Student-t designs with a single response. "
        "The R recipe preserves the binary32 calibration targets of the paired SDK fit. The results table reports the relative RMSE of the held-out predictions.\n\n"
        "For multiple responses the R package subtracts `rep(colMeans(y), nrow(y))` from the column-major response matrix. "
        "This cycles through the means within each column. The NumPy analytical control centers each response by its own mean.",
        _src("cpp/src/core/extra_pls.cpp"),
    ),
    "n_pls": (
        "Regression of multiway arrays while preserving tensor modes instead of unfolding all variables into one matrix.",
        "Mode ranks and scaling must be chosen carefully; separable tensor components can underfit nonseparable structure.\n\n"
        "The qualification compares held-out predictions on the same tall Gaussian and wide Student-t fixtures "
        "with one or two components. Both modes use centering estimated from calibration rows and restore the target mean. "
        "TensorLy 0.9.0 fits PARAFAC factors without the response, then uses OLS to regress the target on those factors. "
        "Its standalone predictions differ from N-way Toolbox by a relative RMSE of 0.58–0.99 across the four fixtures. "
        "The supervised C++ implementation agrees with the authors' N-PLS reference on these fixtures.",
        _src("cpp/src/core/tensor_pls.cpp"),
    ),
    "o2pls": (
        "Two-block integration that separates joint predictive covariance from block-specific structured variation.",
        "Choose joint and orthogonal ranks within the resolved singular subspaces. The joint-SVD profile checks "
        "the requested dimensions and uses a relative singular-value cutoff of machine epsilon times the "
        "matrix dimension and largest singular value.\n\n"
        "Qualification compares held-out predictions on identical tall Gaussian and wide Student-t fixtures with "
        "one or two joint components. The NumPy full-basis calculation provides an analytical control. "
        "OmicsPLS forms its orthogonal residual by subtraction, which can lose precision near the predictive subspace. "
        "[OmicsPLS citation and source](https://cloud.r-project.org/web/packages/OmicsPLS/index.html).\n\n"
        "The R SDK controller passes the full calibration response matrix to `OmicsPLS::o2m`. Each archive records "
        "the R and SDK versions, the joint and orthogonal component counts, the ordered calibration and evaluation inputs, "
        "and the per-sample predictions. The standalone call and the R SDK produce identical predictions for the four "
        "configurations. The [R qualification driver](https://github.com/GBeurier/nirs4all-methods/blob/main/"
        "benchmarks/cross_binding/qualification_drivers/omicspls_reference.R) runs either path on the recorded "
        "calibration and evaluation arrays.",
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
        "Predictions are linear risk scores. Ties use the Breslow risk sets. When an event direction strictly orders every nontrivial risk set, the unpenalized likelihood has no finite optimum and the fit returns N4M_ERR_CONVERGENCE_FAILED.",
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
        "Process or instrument monitoring with paired score-leverage and X-residual alarms.",
        "Control limits are empirical reference quantiles, so small reference sets limit their resolution. In the archived rank-one cases, stock `mdatools::pls` and n4m agree on Q. "
        "On uncentered data, stock mdatools divides squared scores by its PLS score eigenvalue. The Methods protocol uses the centered sample variance. "
        "The scores agree under the same variance convention. Stock mdatools also uses moment-based limits, which can change the observations flagged. "
        "[Scientific qualification protocol](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/SCIENTIFIC_QUALIFICATION.md#portable-c-executed-in-an-nirs4all-pipeline)",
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
        "Retaining wavelengths repeatedly selected under subsampling to quantify selection reproducibility.",
        "Frequency thresholds do not by themselves provide error control unless the formal stability-selection assumptions and sampling design hold.",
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
 'boosting_pls': {'implementation': 'The implementation stores the accumulated coefficients and '
                                    'intercept. Use kernel or explicitly nonlinear features when '
                                    'nonlinear response structure is required.',
                  'paper': 'Friedman, J. H. (2001). *Greedy function approximation: a gradient '
                           'boosting machine*. Annals of Statistics 29(5), 1189–1232. — adapted '
                           'for PLS as a base learner. Verified primary link: '
                           '[https://doi.org/10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451).',
                  'principle': 'Each round fits a linear PLS model to the current residual and '
                               'adds its coefficient matrix, scaled by the learning rate, to the '
                               'ensemble coefficient matrix. Algebraically, a sum of these base '
                               'predictors is still one linear map from X to Y. Boosting can '
                               'regularize the stagewise fit but does not introduce nonlinear '
                               'features.'},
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
 'continuum_regression': {'implementation': 'The default eigensystem path applies the fractional covariance power. '
                                            'The explicit NIPALS solver rescales scores and has its own comparison profile.',
                          'paper': 'Stone, M. & Brooks, R. J. (1990). *Continuum regression: '
                                   'Cross-validated sequentially constructed prediction embracing '
                                   'ordinary least squares, partial least squares and principal '
                                   'components regression*. Journal of the Royal Statistical '
                                   'Society: Series B 52(2), 237--269. DOI '
                                   '[10.1111/j.2517-6161.1990.tb01786.x](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x).',
                          'principle': 'The first direction uses the fractional covariance power '
                                       '$(\\mathbf X^T\\mathbf X)^{-\\tau}\\mathbf X^T\\mathbf y$. '
                                       'Subsequent components use SIMPLS deflation. At $\\tau=0$ the direction is PLS-like. '
                                       'At $\\tau=1$ it is OLS-like on full-rank data.'},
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
 'group_sparse_pls': {'implementation': '`group_lambda` applies group-lasso proximal shrinkage '
                                        'to the returned SIMPLS predictive coefficients. This '
                                        'changes predictions but is not a latent-direction refit '
                                        'or a numerical implementation of sgPLS::gPLS.',
                      'paper': 'Liquet, B., de Micheaux, P. L., Hejblum, B. P. & Thiébaut, R. '
                               '(2016). *Group and sparse group partial least squares approaches '
                               'applied in genomics context*. Bioinformatics 32(1), 35–42. '
                               'Verified primary link: '
                               '[https://doi.org/10.1093/bioinformatics/btv535](https://doi.org/10.1093/bioinformatics/btv535).',
                      'principle': 'The routine fits ordinary SIMPLS, then applies the proximal '
                                   'map `B_g <- max(0, 1 - group_lambda / ||B_g||_F) B_g` '
                                   'to each group of predictive coefficient rows. Entire groups '
                                   'can be zeroed, but latent directions are not refitted.'},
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
 'lw_pls': {'implementation': '`n4m_estimators_lw_pls_fit` supports Gaussian-weighted regression and a nearest-neighbor regression mode.',
            'paper': 'Centner, V. & Massart, D. L. (1998). *Optimization in locally weighted '
                     'regression*. Analytical Chemistry 70(19), 4206--4211. DOI '
                     '[10.1021/ac980208r](https://doi.org/10.1021/ac980208r).'},
 'mb_pls': {'paper': 'Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of '
                     'multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics '
                     '12(5), 301–321. Verified primary link: '
                     '[https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S).',
            'principle': 'Westerhuis MB-PLS centres each predictor block on calibration rows and '
                         'divides it by the square root of its width. It concatenates the transformed '
                         'blocks and fits PLS regression jointly on all centred response columns.',
            'implementation': 'The generic `models.multiblock.mb_pls` role uses the defaults of '
                              'R `multiblock::mbpls` with kernel PLS2 and '
                              '`blockScale="sqrtnvar"`. Supply ordered block widths that sum to the '
                              'feature count. The fitted affine predictor preserves the training '
                              'transformation for held-out rows. The '
                              '[standardized SIMPLS profile](mb_pls_standardized_simpls.md) also '
                              'standardizes predictor columns before weighting each block.'},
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
 'n_pls': {'paper': 'Bro, R. (1996). *Multiway calibration. Multilinear PLS*. Journal of '
                    'Chemometrics 10(1), 47–61. Verified primary link: '
                    '[https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C).'},
 'o2pls': {'paper': 'Trygg, J. & Wold, S. (2003). *O2-PLS, a two-block (X–Y) latent variable '
                    'regression method with an integral OSC filter*. Journal of Chemometrics '
                    '17(1), 53–64. Verified primary link: '
                    '[https://doi.org/10.1002/cem.775](https://doi.org/10.1002/cem.775).'},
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
 'pcr': {'implementation': "The current PCR path uses the library's SVD/eigendecomposition "
                           'machinery and returns a linear coefficient matrix with training means '
                           'for prediction. The retained singular values must be nonzero.',
         'paper': 'Massy, W. F. (1965). *Principal components regression in exploratory '
                  'statistical research*. Journal of the American Statistical Association 60(309), '
                  '234--256. DOI '
                  '[10.1080/01621459.1965.10480787](https://doi.org/10.1080/01621459.1965.10480787).',
         'principle': 'PCR first computes a truncated singular-value decomposition of the centred '
                      'predictor matrix, $\\mathbf X=\\mathbf U\\boldsymbol\\Sigma\\mathbf '
                      'V^\\top$, and regresses Y on the first $k$ scores $\\mathbf T_k=\\mathbf '
                      'U_k\\boldsymbol\\Sigma_k$. The coefficient matrix is therefore $\\mathbf '
                      'B=\\mathbf V_k\\boldsymbol\\Sigma_k^{-1}\\mathbf U_k^\\top\\mathbf '
                      'Y=\\mathbf V_k\\boldsymbol\\Sigma_k^{-2}\\mathbf T_k^\\top\\mathbf Y$. '
                      'Components are ordered by predictor variance without using Y, which is the '
                      'defining contrast with PLS.'},
 'pls': {'paper': 'de Jong, S. (1993). *SIMPLS: an alternative approach to partial least squares '
                  'regression*. Chemometrics and Intelligent Laboratory Systems 18(3), 251--263. '
                  'DOI '
                  '[10.1016/0169-7439(93)85002-X](https://doi.org/10.1016/0169-7439(93)85002-X).'},
 'pls_cox': {'implementation': 'X is standardized with the population standard deviation, the '
                               'null-model deviance residuals are centred and regressed on it by '
                               'NIPALS PLS1, and the Breslow partial likelihood is maximized on the '
                               'scores by Newton-Raphson (at most `max_iter` steps, tolerance '
                               '`tol`). The estimator role takes Y = (time, event) and keeps '
                               'input-scale coefficients and the X mean. Strict parity uses R pls '
                               'and survival with Breslow ties. Qualification of the separated '
                               'test case uses a risk-set ordering certificate.',
             'paper': 'Bastien, P. (2008). *Deviance residuals based PLS regression for '
                      'censored data in high dimensional setting*. Chemometrics and Intelligent '
                      'Laboratory Systems 91(1), 78--86. DOI '
                      '[10.1016/j.chemolab.2007.09.009](https://doi.org/10.1016/j.chemolab.2007.09.009).',
             'principle': 'The deviance residuals $d_i$ of the null Cox model (Breslow cumulative '
                          'hazard $\\hat H_0$, martingale residual $m_i=\\delta_i-\\hat H_0(t_i)$) '
                          'summarize the censored response. PLS components $\\mathbf T=\\mathbf X_s'
                          '\\mathbf W(\\mathbf P^\\top\\mathbf W)^{-1}$ are extracted from the '
                          'standardized predictors against $d$, and a Cox model '
                          '$\\lambda(t\\mid\\mathbf t)=\\lambda_0(t)\\exp(\\mathbf t^\\top'
                          '\\boldsymbol\\beta)$ is fitted on the scores. The risk score of a new '
                          'row is its linear predictor.',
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
 'pls_monitoring': {'implementation': 'No parametric F approximation for T-squared and no '
                                      'Jackson--Mudholkar Q approximation is evaluated in this '
                                      'path. Reference-set size and representativeness directly '
                                      'determine the empirical limits.',
                    'paper': 'Kourti, T. & MacGregor, J. F. (1996). *Multivariate SPC methods for '
                             'process and product monitoring and control*. Journal of Quality '
                             'Technology 28(4), 409–428. Verified primary link: '
                             '[https://doi.org/10.1080/00224065.1996.11979699](https://doi.org/10.1080/00224065.1996.11979699).',
                    'principle': 'The routine computes T-squared and Q statistics for the '
                                 'reference observations, sorts each empirical distribution, and '
                                 'chooses its $(1-\\alpha)$ sample quantile as the corresponding '
                                 'control limit. New observations are flagged when either '
                                 'statistic exceeds that stored limit.'},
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
 'randomization_select': {'implementation': 'The selector applies the unadjusted per-variable '
                                            'cutoff `p <= alpha`. False-discovery-rate control '
                                            'such as Benjamini--Hochberg is scientifically '
                                            'advisable for many simultaneous tests but is not '
                                            'implemented here.',
                          'paper': 'Westad, F. & Martens, H. (2000). *Variable selection in near '
                                   'infrared spectroscopy based on significance testing in partial '
                                   'least squares regression*. JNIRS 8(2), 117–124. Verified '
                                   'primary link: '
                                   '[https://doi.org/10.1255/jnirs.271](https://doi.org/10.1255/jnirs.271).',
                          'principle': 'For each variable, response permutations form a null '
                                       'distribution of its association score. The Monte Carlo '
                                       'p-value includes the usual finite-permutation correction, '
                                       'and the implementation retains variables whose p-value is '
                                       'less than or equal to alpha.'},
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
 'rosa': {'paper': 'Liland, K. H., Næs, T. & Indahl, U. G. (2016). *ROSA---a fast extension of '
                   'partial least squares regression for multiblock data analysis*. Journal of '
                   'Chemometrics 30(11), 651--662. DOI '
                   '[10.1002/cem.2824](https://doi.org/10.1002/cem.2824).'},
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
 'so_pls': {'paper': 'Næs, T., Tomic, O., Mevik, B.-H. & Martens, H. (2011). *Path modelling by '
                     'sequential PLS regression*. Journal of Chemometrics 25(1), 28–40. Verified '
                     'primary link: '
                     '[https://doi.org/10.1002/cem.1357](https://doi.org/10.1002/cem.1357).'},
 'spa_select': {'paper': 'Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., '
                         'Chame, H. C. & Visani, V. (2001). *The successive projections algorithm '
                         'for variable selection in spectroscopic multicomponent analysis*. '
                         'Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. Verified '
                         'primary link: '
                         '[https://doi.org/10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).'},
 'sparse_pls_da': {'implementation': 'The sparse fit uses an inner SIMPLS solver and the stock '
                                     '`spls` defaults of `eps = 1e-4` and `maxstep = 100`. The '
                                     'reference compares held-out decision scores with the same '
                                     'dummy coding, component count and sparsity. Prediction takes '
                                     'the argmax and returns one-hot labels.',
                   'paper': 'Lê Cao, K.-A., Rossouw, D., Robert-Granié, C. & Besse, P. (2008). *A '
                            'sparse PLS for variable selection when integrating omics data*. '
                            'Statistical Applications in Genetics and Molecular Biology 7(1). '
                            'Verified primary link: '
                            '[https://doi.org/10.2202/1544-6115.1390](https://doi.org/10.2202/1544-6115.1390).',
                   'principle': 'Class labels are encoded as one-hot response columns and a sparse '
                                'PLS regression model produces one score per class. Prediction '
                                'selects the largest score and writes a one-hot class vector. This '
                                'supplies a discriminant rule but does not normalize the scores '
                                'into probabilities.'},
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
 'stability_select': {'implementation': '`cpp/src/core/stability_selection.cpp` computes sample '
                                        'mean and sample standard deviation of each fitted '
                                        'coefficient over `plan.folds`, takes the maximum '
                                        'target-specific ratio, then stable-sorts it. It is not a '
                                        'bootstrap stability-selection implementation.',
                      'limitations': 'This routine returns exactly `top_k` features and supplies '
                                     'no selection frequency or error-control threshold. '
                                     'Correlated wavelengths can exchange signal across folds, '
                                     'inflating coefficient variation and changing the rank; the '
                                     'validation plan must be nested inside model assessment.',
                      'paper': 'Cai, W., Li, Y. & Shao, X. (2008). *A variable selection method '
                               'based on uninformative variable elimination for multivariate '
                               'calibration of near-infrared spectra*. Chemometrics and '
                               'Intelligent Laboratory Systems 90(2), 188–194. Verified primary '
                               'link: '
                               '[https://doi.org/10.1016/j.chemolab.2007.10.001](https://doi.org/10.1016/j.chemolab.2007.10.001).',
                      'principle': 'For every supplied validation fold, the routine fits the '
                                   "configured model on that fold's training rows and stores its "
                                   'coefficients. For each feature and target it calculates '
                                   '$|\\bar b|/s_b$; the feature score is the largest of those '
                                   'ratios across targets, and the `top_k` largest scores are '
                                   'returned. The supplied folds, rather than bootstrap resampling '
                                   'or a frequency threshold, define the repeats.',
                      'use_cases': 'Ranking a fixed number of wavelengths by coefficient '
                                   'signal-to-fold-variation when a validation plan is already '
                                   'available.'},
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
        "The portable n4m C++ implementation defines the comparison basis for the fractional covariance profile. "
        "The in-repository NumPy calculation is an analytical control. "
        "The stock R `JICO::continuum` call is an external comparison with its own parameterization."
    ),
    "n_pls": (
        "`npls` and `npred` from the authors’ [N-way Toolbox 3.5](https://ucphchemometrics.com/nway/), "
        "executed in GNU Octave 10.3.0, provide the independent qualification reference in both execution modes. "
        "The NumPy calculation listed under registry parity references serves as an analytical control."
    ),
    "o2pls": (
        "`OmicsPLS::o2m` (OmicsPLS 2.1.0, R 4.3.3) is the independent qualification reference for the joint-SVD "
        "prediction profile in both execution modes. The NumPy calculation listed under registry parity references "
        "serves as an analytical control."
    ),
    "pls_monitoring": (
        "Qualification measures stock R `mdatools::pls` and the adapted Methods control-limit profile."
    ),
    "sparse_pls_da": (
        "With its default head, R `spls::splsda` fits an LDA classifier on sparse PLS scores. "
        "n4m selects the class with the largest fitted dummy-response score. "
        "[R spls manual](https://cran.r-project.org/web/packages/spls/refman/spls.html#splsda)"
    ),
}

# Compatibility name for the integration branch while the generator migrates
# from overlays to uniform seven-field content modules.
SCIENTIFIC_OVERLAY = SCIENTIFIC_CONTENT
