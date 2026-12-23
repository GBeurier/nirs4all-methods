function mdl = fit(algo, X, y, varargin)
% n4m.fit  Unified factory for tier-2 PLS regressors.
%
% Supported algorithms (alphabetical):
%   "bagging_pls"    → BaggingPlsRegression
%   "boosting_pls"   → BoostingPlsRegression
%   "continuum_regression" → ContinuumRegression
%   "cppls"          → CpplsRegression
%   "di_pls"         → DiPlsRegression            (needs XTarget)
%   "ecr"            → EcrRegression
%   "kernel_pls"     → KernelPlsRegression (in-sample only)
%   "mb_pls"         → MbPlsRegression           (needs BlockSizes)
%   "mir_pls"        → MirRegression
%   "missing_aware_nipals" → MissingAwareNipalsRegression
%   "n_pls"          → NPlsRegression            (needs ModeJ, ModeK)
%   "o2pls"          → O2plsRegression
%   "opls"           → OplsRegression
%   "pcr"            → PcrRegression
%   "pls" | "pls_simpls" → Regression (SIMPLS)
%   "pls_glm"        → GlmRegression             (Family: gaussian/poisson)
%   "recursive_pls"  → RecursivePlsRegression
%   "ridge_pls"      → RidgePlsRegression
%   "robust_pls"     → RobustPlsRegression
%   "sparse_simpls"  → SparsePlsRegression
%   "weighted_pls"   → WeightedPlsRegression     (needs Weights)
%
% Every other name of n4m_method_fit_mex gives a GenericMethodResult; its
% settings go in Params.
%
% predict(mdl, X) predicts the rows of X, in their order, for the classes
% above. kernel_pls accepts only its training rows (n4m:nopredict).
% recursive_pls has no prediction (NaN) for the first WindowSize training rows
% and uses the model of the last window for new rows.
%
% For a GenericMethodResult, predict and transform return the training output
% (property Output) for the training rows. New rows are predicted by the native
% role of the method for:
%   aom_pls, pop_pls, random_subspace_pls, gpr_pls, lw_pls, rosa, so_pls,
%   fused_sparse_pls, group_sparse_pls, pls_lda, pls_logistic, pls_qda,
%   sparse_pls_da, pls_cox, and ds, pds (transferred rows).
% With PredictionKey "transformed", aom_preprocess transforms new rows. on_pls
% has no predictions: transform(mdl, X) gives the scores of the rows of X.
% With PredictionKey "t2" or "q", pls_diagnostic_* gives the statistics of new
% rows; "dmodx" exists for the training rows only. pls_monitoring gives the
% statistics or alarms of the rows of X, whatever X_monitor was.
% Selectors, approximate_press and one_se_rule return Output for any X: it
% describes the training data, not the rows of X.
%
% Common Name-Value parameters:
%   NumComponents      (default 2)
%   Lambda             (sparse_simpls, sparse_pls_da, ridge_pls)
%   Gamma              (CPPLS gamma; kernel_pls gamma)
%   Alpha              (ECR alpha; pls_monitoring alpha, 0.05 if not given)
%   DiLambda           (DI-PLS penalty)
%   ContinuumAlpha     (Stone-Brooks continuum parameter)
%   HuberK / MaxIrlsIter (robust_pls)
%   WindowSize         (recursive_pls)
%   ModeJ / ModeK      (n_pls)
%   NEstimators / LearningRate / Seed / FeaturesPerSubspace
%                       (bagging: NEstimators, Seed; boosting: NEstimators,
%                       LearningRate; random_subspace: all but LearningRate)
%   KernelType / Coef0 / Degree (kernel_pls)
%   NPredictive / NXOrthogonal / NYOrthogonal (o2pls)
%   Family             (pls_glm: "gaussian" | "poisson")
%   Weights            (weighted_pls; numeric vector)
%   XTarget            (di_pls, ds, pds; numeric matrix)
%   BlockSizes         (mb_pls, rosa, so_pls, on_pls; integer vector summing
%                       to size(X, 2))
%   ScaleY             (mb_pls; default false. true divides every response by
%                       its sample standard deviation for the fit)
%   Params             struct passed to GenericMethodResult fallback; the
%                      classes above do not read it
% An option that the algorithm does not have changes nothing.
%   PredictionKey      MethodResult field returned by generic predict(),
%                      for example "decision_scores" (pls_lda, pls_logistic)
if isstring(algo), algo = char(algo); end

opts = struct( ...
    "NumComponents",       2, ...
    "Lambda",              0.05, ...
    "Gamma",               0.5, ...
    "Alpha",               0.5, ...
    "DiLambda",            1.0, ...
    "ContinuumAlpha",      0.5, ...
    "HuberK",              1.345, ...
    "MaxIrlsIter",         20, ...
    "WindowSize",          50, ...
    "ModeJ",               0, ...
    "ModeK",               0, ...
    "NEstimators",         50, ...
    "LearningRate",        0.1, ...
    "FeaturesPerSubspace", 10, ...
    "Seed",                0, ...
    "KernelType",          1, ...
    "Coef0",               1.0, ...
    "Degree",              3, ...
    "NPredictive",         2, ...
    "NXOrthogonal",        1, ...
    "NYOrthogonal",        1, ...
    "Weights",             [], ...
    "XTarget",             [], ...
    "BlockSizes",          [], ...
    "ScaleY",              false, ...
    "Params",              struct(), ...
    "PredictionKey",       "predictions", ...
    "Family",              "gaussian");

if mod(numel(varargin), 2) ~= 0
    error("n4m:nargin", "Name-value arguments must come in pairs");
end
for i = 1:2:numel(varargin)
    name = varargin{i};
    if isstring(name) && isscalar(name), name = char(name); end
    if ~ischar(name)
        error("n4m:nargin", "Parameter names must be char or string scalars");
    end
    value = varargin{i + 1};
    switch lower(name)
    case "numcomponents"
        opts.NumComponents = value;
    case "lambda"
        opts.Lambda = value;
    case "gamma"
        opts.Gamma = value;
    case "alpha"
        opts.Alpha = value;
    case "dilambda"
        opts.DiLambda = value;
    case "continuumalpha"
        opts.ContinuumAlpha = value;
    case "huberk"
        opts.HuberK = value;
    case "maxirlsiter"
        opts.MaxIrlsIter = value;
    case "windowsize"
        opts.WindowSize = value;
    case "modej"
        opts.ModeJ = value;
    case "modek"
        opts.ModeK = value;
    case "nestimators"
        opts.NEstimators = value;
    case "learningrate"
        opts.LearningRate = value;
    case "featurespersubspace"
        opts.FeaturesPerSubspace = value;
    case "seed"
        opts.Seed = value;
    case "kerneltype"
        opts.KernelType = value;
    case "coef0"
        opts.Coef0 = value;
    case "degree"
        opts.Degree = value;
    case "npredictive"
        opts.NPredictive = value;
    case "nxorthogonal"
        opts.NXOrthogonal = value;
    case "nyorthogonal"
        opts.NYOrthogonal = value;
    case "weights"
        opts.Weights = value;
    case "xtarget"
        opts.XTarget = value;
    case "blocksizes"
        opts.BlockSizes = value;
    case "scaley"
        opts.ScaleY = value;
    case "params"
        opts.Params = value;
    case "predictionkey"
        opts.PredictionKey = value;
    case "family"
        opts.Family = value;
    otherwise
        error("n4m:unknownParameter", "Unknown parameter: %s", name);
    end
end

if isstring(opts.PredictionKey), opts.PredictionKey = char(opts.PredictionKey); end
if isstring(opts.Family), opts.Family = char(opts.Family); end
if ~any(strcmpi(char(opts.Family), {"gaussian", "poisson"}))
    error("n4m:nargin", "Family must be 'gaussian' or 'poisson'");
end

k = opts.NumComponents;
algo_l = lower(algo);
generic_algo = algo_l;
generic_params = opts.Params;
prediction_key = char(opts.PredictionKey);

if strcmp(algo_l, "kernel_pls_rbf")
    algo_l = "kernel_pls";
    generic_algo = "kernel_pls";
    if ~isfield(generic_params, "kernel_type")
        generic_params.kernel_type = int32(1);
    end
elseif strcmp(algo_l, "approximate_press")
    generic_algo = "approximate_press_compute";
    if isfield(generic_params, "max_components")
        k = double(generic_params.max_components);
    end
elseif strcmp(algo_l, "one_se_rule")
    generic_algo = "one_se_rule_compute";
    if isfield(generic_params, "max_components")
        k = double(generic_params.max_components);
    end
elseif any(strcmp(algo_l, {"pls_diagnostic_t2", "pls_diagnostic_q", "pls_diagnostic_dmodx"}))
    generic_algo = "pls_diagnostics_compute";
elseif strcmp(algo_l, "pls_monitoring")
    generic_algo = "pls_monitoring_run";
elseif strcmp(algo_l, "variable_select_vip")
    generic_algo = "variable_select_rank";
    generic_params.method = int32(0);
elseif strcmp(algo_l, "variable_select_coef")
    generic_algo = "variable_select_rank";
    generic_params.method = int32(1);
elseif strcmp(algo_l, "variable_select_sr")
    generic_algo = "variable_select_rank";
    generic_params.method = int32(2);
end

switch algo_l
case {"pls", "pls_simpls", "simpls"}
    mdl = n4m.Regression(X, y, k);
case "pcr"
    mdl = n4m.PcrRegression(X, y, k);
case {"opls", "opls_nipals"}
    mdl = n4m.OplsRegression(X, y, k);
case "sparse_simpls"
    mdl = n4m.SparsePlsRegression(X, y, k, opts.Lambda);
case "cppls"
    mdl = n4m.CpplsRegression(X, y, k, opts.Gamma);
case "ecr"
    mdl = n4m.EcrRegression(X, y, k, opts.Alpha);
case "di_pls"
    if isempty(opts.XTarget)
        error("n4m:nargin", "di_pls requires XTarget");
    end
    mdl = n4m.DiPlsRegression(X, y, k, ...
        opts.XTarget, opts.DiLambda);
case "weighted_pls"
    if isempty(opts.Weights)
        error("n4m:nargin", "weighted_pls requires Weights");
    end
    mdl = n4m.WeightedPlsRegression(X, y, k, opts.Weights);
case "robust_pls"
    mdl = n4m.RobustPlsRegression(X, y, k, ...
        opts.HuberK, opts.MaxIrlsIter);
case "ridge_pls"
    mdl = n4m.RidgePlsRegression(X, y, k, opts.Lambda);
case "continuum_regression"
    mdl = n4m.ContinuumRegression(X, y, k, opts.ContinuumAlpha);
case "recursive_pls"
    mdl = n4m.RecursivePlsRegression(X, y, k, opts.WindowSize);
case "n_pls"
    if opts.ModeJ <= 0 || opts.ModeK <= 0
        error("n4m:nargin", "n_pls requires ModeJ and ModeK > 0");
    end
    mdl = n4m.NPlsRegression(X, y, k, opts.ModeJ, opts.ModeK);
case "kernel_pls"
    mdl = n4m.KernelPlsRegression(X, y, k, ...
        opts.KernelType, opts.Gamma, opts.Coef0, opts.Degree);
case "o2pls"
    mdl = n4m.O2plsRegression(X, y, opts.NPredictive, ...
        opts.NXOrthogonal, opts.NYOrthogonal);
case "mb_pls"
    if isempty(opts.BlockSizes)
        error("n4m:nargin", "mb_pls requires BlockSizes");
    end
    mdl = n4m.MbPlsRegression(X, y, k, opts.BlockSizes, opts.ScaleY);
case "pls_glm"
    mdl = n4m.GlmRegression(X, y, k, opts.Family);
case "mir_pls"
    mdl = n4m.MirRegression(X, y, k);
case "missing_aware_nipals"
    mdl = n4m.MissingAwareNipalsRegression(X, y, k);
case "bagging_pls"
    mdl = n4m.BaggingPlsRegression(X, y, k, ...
        opts.NEstimators, opts.Seed);
case "boosting_pls"
    mdl = n4m.BoostingPlsRegression(X, y, k, ...
        opts.NEstimators, opts.LearningRate);
otherwise
    % Options that these methods read under another name in Params.
    % A field of Params wins. An option that is not given is not passed.
    switch algo_l
    case "random_subspace_pls"
        passed = {'NEstimators', 'n_estimators'; 'FeaturesPerSubspace', 'features_per_subspace'; 'Seed', 'seed'};
    case "sparse_pls_da"
        passed = {'Lambda', 'sparsity_lambda'};
    case {"rosa", "so_pls", "on_pls"}
        passed = {'BlockSizes', 'block_sizes'};
    case {"ds", "pds"}
        passed = {'XTarget', 'X_target'};
    case "pls_monitoring"
        passed = {'Alpha', 'alpha'};
    otherwise
        passed = cell(0, 2);
    end
    given = cellfun(@(name) lower(char(name)), varargin(1:2:end), "UniformOutput", false);
    for i = 1:size(passed, 1)
        if any(strcmp(given, lower(passed{i, 1}))) && ~isfield(generic_params, passed{i, 2})
            generic_params.(passed{i, 2}) = double(opts.(passed{i, 1}));
        end
    end
    mdl = n4m.GenericMethodResult(generic_algo, X, y, k, ...
                                      generic_params, prediction_key);
end
end
